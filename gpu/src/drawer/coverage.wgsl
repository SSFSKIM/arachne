// A path layer's edges in 32-bit floating point (as the core's `scanline` reads them, near the
// core's numbers, not on them): what no edge can reach into (`classify`), for the exact arm, whose
// coverage is otherwise the core's own (`cells.wgsl`); and the winding at each order point
// (`scanline::mask`), the record's mask in both arms and the approximate arm's coverage.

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
//
// Every quantity stays finite, for WGSL may assume float arithmetic is: an edge with a coordinate
// of 2^20 or more (read from its encoding, before any arithmetic) is taken as reaching anywhere;
// otherwise coordinates and their sums lie below 2^22, an edge's slope is taken only where its run
// is at most 2^40 times its rise (so the margin stays below 2^43), and an edge flatter than that
// (a long one whose ends' y round together in 32 bits) is read by its ends' hull, which holds it
// whatever its slope, its margin that of its coordinates alone.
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

// Whether a 32-bit float's encoding is finite with magnitude below 2^20.
fn below_2p20(w: u32) -> bool {
    return ((w >> 23u) & 0xffu) < 147u;
}

fn classify(h: u32, band: vec2<u32>, origin: vec2<f32>, reach: f32) -> Class {
    var out = Class(true, 0, 0u, 0u);
    for (var i = 0u; i < band.y; i++) {
        let at = candidate(h, band.x + i);
        if (!(below_2p20(chunk[at]) && below_2p20(chunk[at + 1u]) && below_2p20(chunk[at + 2u])
            && below_2p20(chunk[at + 3u]))) {
            if (out.rows < RANGES) {
                range_lo[out.rows] = -0x1p100f;
                range_hi[out.rows] = 0x1p100f;
            }
            out.rows += 1u;
            out.certain = false;
            continue;
        }
        let e = edge_at(at, origin);
        let layer = max(max(abs(f32_at(at)), abs(f32_at(at + 1u))), max(abs(f32_at(at + 2u)), abs(f32_at(at + 3u))));
        let here = max(max(abs(e.x0), abs(e.y0)), max(abs(e.x1), abs(e.y1)));
        let run = abs(e.x1 - e.x0);
        let rise = e.y1 - e.y0;
        // An edge whose rise is below the normal range (2^-126) is read by its hull too: WGSL
        // leaves a division by a subnormal unspecified (a device may flush it to 0). Past this
        // test every division by `rise` here, `x_at`'s included, is by a normal number.
        let flat = !(rise >= 0x1p-126f) || run > 0x1p40f * rise;
        var slope = 0.0;
        if (!flat) {
            slope = run / rise;
        }
        let m = 0x1p-20f * ((layer + here) * (1.0 + slope) + abs(e.x0) + abs(e.x1) + 1.0);
        if (e.y1 > -m && e.y0 < 1.0 + m && min(e.x0, e.x1) < reach + m) {
            if (out.rows < RANGES) {
                var xa = e.x0;
                var xb = e.x1;
                if (!flat) {
                    xa = x_at(e, max(e.y0, 0.0));
                    xb = x_at(e, min(e.y1, 1.0));
                }
                range_lo[out.rows] = min(xa, xb) - m;
                range_hi[out.rows] = max(xa, xb) + m;
            }
            out.rows += 1u;
        }
        if (e.y1 < -m || e.y0 > 1.0 + m || min(e.x0, e.x1) > 1.0 + m) {
            continue;
        }
        // A flat edge's rise is below 2^-18 here: it never spans the row.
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
            // An order point lies at y >= 8/256, where neighbouring 32-bit floats are at least
            // 2^-28 apart: an edge holding it (y0 <= p.y < y1) rises at least that, a normal
            // number, so `x_at` divides by none below the normal range.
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
