// A path layer's coverage of one pixel in 32-bit floating point, from the layer's own outline (its
// edges, as the core's `scanline` reads them): the nonzero area inside each of the 16 cells of the
// pixel's 4 x 4 grid and in the pixel (`scanline::cover`, `scanline::cell_areas`), and the winding
// at each order point (`scanline::mask`), near the core's, not on it. The exact arm reads a pixel
// in 32 bits only to know that no edge can reach into it (`classify`), and where the 64-bit port
// (`cells.wgsl`) meets one of its bounds; the approximate arm reads the winding only.
//
// The pixel's row is cut into bands at every quarter row (the cells' rows), at every end of an
// edge inside it, and at every crossing of two edges that reach into the pixel's column. Within a
// band no two of those cross, so walking them in their order at its middle, from the winding of
// every edge wholly left of the column, the boundary where the winding becomes or stops being
// nonzero is known, and each such edge adds the area right of it in each cell's column (the mean
// of a clamped linear function over the band). Edges wholly left of the column add only their
// winding, in any order; edges wholly right of it add nothing to it.

// The most edges reaching into one pixel's column within its row: a shader keeps them to sort.
const MOST_EDGES: u32 = 128u;
// Areas within this of 0 or 1 are taken as 0 or 1 (the core's `SNAP`, for 32-bit sums).
const SNAP32: f32 = 1e-5;
// A band thinner than this adds less than a tenth of SNAP32 to any cell.
const CROSSING_STEP: f32 = 1e-7;

var<private> reach: array<u32, MOST_EDGES>;
var<private> band_order: array<u32, MOST_EDGES>;
var<private> band_x: array<f32, MOST_EDGES>;

struct Edge {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    dir: i32,
}

struct Covered {
    cells: array<f32, 16>,
    area: f32,
    mask: u32,
    // More edges than MOST_EDGES reach into the pixel: their count; 0 otherwise.
    over: u32,
    // The bands' budget ran out before the row was covered: the budget; 0 otherwise. No area is
    // returned then.
    bands: u32,
}

// An edge row: x0, y0, x1, y1 in the layer's coordinates (its box's corner at 0), dir.
fn edge_at(e: u32, origin: vec2<f32>) -> Edge {
    return Edge(f32_at(e) - origin.x, f32_at(e + 1u) - origin.y, f32_at(e + 2u) - origin.x,
        f32_at(e + 3u) - origin.y, i32_at(e + 4u));
}

fn x_at(e: Edge, y: f32) -> f32 {
    if (y <= e.y0) {
        return e.x0;
    }
    if (y >= e.y1) {
        return e.x1;
    }
    return e.x0 + (y - e.y0) * (e.x1 - e.x0) / (e.y1 - e.y0);
}

// The mean over a band of clamp(u, 0, 1), u linear from `p` at its top to `q` at its bottom.
fn clamped_mean(p: f32, q: f32) -> f32 {
    if (p <= 0.0 && q <= 0.0) {
        return 0.0;
    }
    if (p >= 1.0 && q >= 1.0) {
        return 1.0;
    }
    if (p >= 0.0 && p <= 1.0 && q >= 0.0 && q <= 1.0) {
        return 0.5 * (p + q);
    }
    let d = q - p;
    if (abs(d) < 1e-3) {
        return clamp(0.5 * (p + q), 0.0, 1.0);
    }
    return (integral(q) - integral(p)) / d;
}

// The integral of clamp(t, 0, 1) from 0 to `t`.
fn integral(t: f32) -> f32 {
    if (t <= 0.0) {
        return 0.0;
    }
    if (t >= 1.0) {
        return t - 0.5;
    }
    return 0.5 * t * t;
}

fn snapped(a: f32) -> f32 {
    if (a > 1.0 - SNAP32) {
        return 1.0;
    }
    if (a < SNAP32) {
        return 0.0;
    }
    return a;
}

// The edges a layer's rasterizer reads at tile row `band` (`path::Layer::candidates`): its first
// band and count in the layer's header, each band's first entry and count in its band list.
fn band_of(h: u32, y: u32) -> vec2<u32> {
    let band0 = chunk[h + 6u];
    let bands = chunk[h + 7u];
    let b = y / 64u;
    if (b < band0 || b - band0 >= bands) {
        return vec2<u32>(0u, 0u);
    }
    let at = chunk[h + 8u] + 2u * (b - band0);
    return vec2<u32>(chunk[h + 10u] + chunk[at], chunk[at + 1u]);
}

fn candidate(h: u32, list: u32) -> u32 {
    return chunk[h + 9u] + EDGE_WORDS * chunk[list];
}

// What a pixel's 32-bit reading of its layer's edges settles. `certain`: no edge can reach into
// the pixel, nor end inside its row, for any rounding of the edge's 32-bit coordinates (each
// edge's margin bounds the rounding of its coordinates, twice, and of its x in the row); the
// pixel's area is then whole where `winding`, the edges certainly left of it across the row, is
// not 0, and empty where it is. `rows`: the edges the core's tile row may read (its `cover`'s
// active edges, up to `reach`, its `hi` past the pixel's corner), counted where they may; `pairs`:
// the pairs of them whose x ranges across the row overlap within their margins (those whose order
// may differ between the top and the bottom of one of the row's intervals: what may cut a band).
struct Class {
    certain: bool,
    winding: i32,
    rows: u32,
    pairs: u32,
}

// The most row edges whose ranges are kept to count `pairs`; past it every pair counts.
const RANGES: u32 = 32u;
var<private> range_lo: array<f32, RANGES>;
var<private> range_hi: array<f32, RANGES>;

fn classify(h: u32, band: vec2<u32>, origin: vec2<f32>, reach: f32) -> Class {
    var out = Class(true, 0, 0u, 0u);
    for (var i = 0u; i < band.y; i++) {
        let at = candidate(h, band.x + i);
        let e = edge_at(at, origin);
        let layer = max(max(abs(f32_at(at)), abs(f32_at(at + 1u))), max(abs(f32_at(at + 2u)), abs(f32_at(at + 3u))));
        let here = max(max(abs(e.x0), abs(e.y0)), max(abs(e.x1), abs(e.y1)));
        let slope = abs(e.x1 - e.x0) / max(e.y1 - e.y0, 1e-30);
        let m = 0x1p-20f * ((layer + here) * (1.0 + slope) + abs(e.x0) + abs(e.x1) + 1.0);
        if (e.y1 > -m && e.y0 < 1.0 + m && min(e.x0, e.x1) < reach + m) {
            if (out.rows < RANGES) {
                let xa = x_at(e, max(e.y0, 0.0));
                let xb = x_at(e, min(e.y1, 1.0));
                range_lo[out.rows] = min(xa, xb) - m;
                range_hi[out.rows] = max(xa, xb) + m;
            }
            out.rows += 1u;
        }
        if (e.y1 < -m || e.y0 > 1.0 + m || min(e.x0, e.x1) > 1.0 + m) {
            continue;
        }
        if (!(e.y0 < -m && e.y1 > 1.0 + m)) {
            out.certain = false;
            continue;
        }
        let xa = x_at(e, 0.0);
        let xb = x_at(e, 1.0);
        if (max(xa, xb) < -m) {
            out.winding += e.dir;
        } else if (!(min(xa, xb) > 1.0 + m)) {
            out.certain = false;
        }
    }
    if (out.rows > RANGES) {
        out.pairs = out.rows * (out.rows - 1u) / 2u;
        return out;
    }
    for (var i = 0u; i < out.rows; i++) {
        for (var j = 0u; j < i; j++) {
            if (!(range_hi[i] < range_lo[j] || range_hi[j] < range_lo[i])) {
                out.pairs += 1u;
            }
        }
    }
    return out;
}

// Whether an edge reaches the pixel's row and does not lie wholly right of its column.
fn in_row(e: Edge) -> bool {
    return e.y1 > 0.0 && e.y0 < 1.0 && min(e.x0, e.x1) < 1.0;
}

// The winding at each order point of the pixel (`scanline::mask`).
fn layer_mask(h: u32, band: vec2<u32>, origin: vec2<f32>) -> u32 {
    var winding: array<i32, 16>;
    for (var i = 0u; i < band.y; i++) {
        let e = edge_at(candidate(h, band.x + i), origin);
        if (!in_row(e)) {
            continue;
        }
        for (var s = 0u; s < 16u; s++) {
            let p = vec2<f32>(f32(SFX[s]), f32(SFY[s])) / 256.0;
            if (e.y0 <= p.y && p.y < e.y1 && x_at(e, p.y) < p.x) {
                winding[s] += e.dir;
            }
        }
    }
    var mask = 0u;
    for (var s = 0u; s < 16u; s++) {
        if (winding[s] != 0) {
            mask |= 1u << s;
        }
    }
    return mask;
}

// The layer's coverage of the pixel whose corner lies at `origin` (in the layer's coordinates).
fn cover(h: u32, y: u32, origin: vec2<f32>) -> Covered {
    var out: Covered;
    let band = band_of(h, y);
    out.mask = layer_mask(h, band, origin);
    // The edges reaching into the column within the row.
    var n = 0u;
    var over = 0u;
    var rows_in = 0u;
    for (var i = 0u; i < band.y; i++) {
        let at = candidate(h, band.x + i);
        let e = edge_at(at, origin);
        if (!in_row(e)) {
            continue;
        }
        rows_in += 1u;
        let xa = x_at(e, max(e.y0, 0.0));
        let xb = x_at(e, min(e.y1, 1.0));
        if (max(xa, xb) <= 0.0 || min(xa, xb) >= 1.0) {
            continue;
        }
        if (n == MOST_EDGES) {
            over += 1u;
            continue;
        }
        reach[n] = at;
        n += 1u;
    }
    if (over > 0u) {
        out.over = n + over;
        return out;
    }
    // A band ends at the next cut below its top: one of the three inner quarter rows, an end of
    // one of the row's edges (two each), or a crossing of two edges reaching into the column. A
    // crossing closer than CROSSING_STEP to the band's top is taken as at its top (the band it
    // would cut is thinner than any area the cells keep), so each pair cuts at most twice: once
    // at its crossing, once where rounding puts it again past the first cut. That bounds the
    // bands; a row that would take more is refused, never returned in part.
    let budget = 4u + 2u * rows_in + n * (n - 1u);
    var bands = 0u;
    var ya = 0.0;
    for (; bands < budget && ya < 1.0; bands++) {
        // The band's bottom: the next quarter row, end of an edge, or crossing below its top.
        var yb = min(1.0, (floor(ya * 4.0) + 1.0) * 0.25);
        for (var i = 0u; i < band.y; i++) {
            let e = edge_at(candidate(h, band.x + i), origin);
            if (!in_row(e)) {
                continue;
            }
            if (e.y0 > ya && e.y0 < yb) {
                yb = e.y0;
            }
            if (e.y1 > ya && e.y1 < yb) {
                yb = e.y1;
            }
        }
        for (var i = 0u; i < n; i++) {
            let a = edge_at(reach[i], origin);
            for (var j = 0u; j < i; j++) {
                let b = edge_at(reach[j], origin);
                let top = max(max(a.y0, b.y0), ya);
                let bottom = min(min(a.y1, b.y1), yb);
                if (bottom <= top) {
                    continue;
                }
                let d0 = x_at(a, top) - x_at(b, top);
                let d1 = x_at(a, bottom) - x_at(b, bottom);
                if ((d0 < 0.0 && d1 > 0.0) || (d0 > 0.0 && d1 < 0.0)) {
                    let yc = top + d0 / (d0 - d1) * (bottom - top);
                    if (yc > ya + CROSSING_STEP && yc < yb) {
                        yb = yc;
                    }
                }
            }
        }
        let mid = 0.5 * (ya + yb);
        let height = yb - ya;
        let row = min(u32(mid * 4.0), 3u);
        // The winding of the edges wholly left of the column, across the band.
        var w0 = 0;
        for (var i = 0u; i < band.y; i++) {
            let e = edge_at(candidate(h, band.x + i), origin);
            if (!in_row(e) || e.y0 > mid || e.y1 < mid) {
                continue;
            }
            let xa = x_at(e, max(e.y0, 0.0));
            let xb = x_at(e, min(e.y1, 1.0));
            if (max(xa, xb) <= 0.0) {
                w0 += e.dir;
            }
        }
        // The edges reaching into the column across the band, by their order at its middle.
        var m = 0u;
        for (var i = 0u; i < n; i++) {
            let e = edge_at(reach[i], origin);
            if (e.y0 > mid || e.y1 < mid) {
                continue;
            }
            let x = x_at(e, mid);
            var at = m;
            while (at > 0u && band_x[at - 1u] > x) {
                band_x[at] = band_x[at - 1u];
                band_order[at] = band_order[at - 1u];
                at -= 1u;
            }
            band_x[at] = x;
            band_order[at] = reach[i];
            m += 1u;
        }
        if (w0 != 0) {
            for (var c = 0u; c < 4u; c++) {
                out.cells[row * 4u + c] += 0.25 * height;
            }
        }
        var w = w0;
        for (var q = 0u; q < m; q++) {
            let e = edge_at(band_order[q], origin);
            let before = w;
            w += e.dir;
            var sign = 0.0;
            if (before == 0 && w != 0) {
                sign = 1.0;
            } else if (before != 0 && w == 0) {
                sign = -1.0;
            }
            if (sign == 0.0) {
                continue;
            }
            let xa = 4.0 * x_at(e, ya);
            let xb = 4.0 * x_at(e, yb);
            for (var c = 0u; c < 4u; c++) {
                let right = f32(c + 1u);
                out.cells[row * 4u + c] += sign * 0.25 * height * clamped_mean(right - xa, right - xb);
            }
        }
        ya = yb;
    }
    if (ya < 1.0) {
        out.bands = budget;
        return out;
    }
    var sum = 0.0;
    for (var s = 0u; s < 16u; s++) {
        out.cells[s] = snapped(out.cells[s] * 16.0);
        sum += out.cells[s];
    }
    out.area = snapped(sum / 16.0);
    return out;
}
