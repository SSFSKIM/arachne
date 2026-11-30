// A path layer's exact coverage of one pixel, as the core computes it, for the list pass of the
// exact arm: the 16 cells' areas (`scanline::cell_areas`, the core's `cover` over the pixel
// magnified four times, ported operation by operation in soft binary64, `f64.wgsl`), and what the
// core's own area of the pixel decides. That area is a sum along the core's tile row
// (`scanline::cover` over the tile, entries summed left to right from the tile's left side), which
// no one pixel can replay; it is read as the mean of the cells' sums before their snap, which
// differs from it by at most both sums' rounding (`sum_rounding`), and each decision the core takes
// on it (listed or not, whole or not, its 8-bit coverage) is taken where that margin falls on one
// side, and left `UNSURE` otherwise.
//
// An edge row in a layer's chunk: x0, y0, x1, y1 as 32-bit floats in the layer's coordinates, its
// winding, then x0, y0, x1, y1 as the core's 64-bit floats, two words each (`upload.rs`).

const EDGE_WORDS: u32 = 13u;
// The most edges of a layer one pixel's magnified cover reads, the most crossings in one interval
// of one of its rows, and the most entries a row's cells sum: past any of them the cells are not
// computed and the record is `UNSURE`.
const CELL_EDGES: u32 = 24u;
const CELL_CROSSINGS: u32 = 32u;
const CELL_ENTRIES: u32 = 96u;

const C_ZERO: vec2<u32> = vec2<u32>(0u, 0u);
const C_HALF: vec2<u32> = vec2<u32>(0u, 0x3fe00000u);
const C_ONE: vec2<u32> = vec2<u32>(0u, 0x3ff00000u);
const C_1P5: vec2<u32> = vec2<u32>(0u, 0x3ff80000u);
const C_FOUR: vec2<u32> = vec2<u32>(0u, 0x40100000u);
const C_SIXTEENTH: vec2<u32> = vec2<u32>(0u, 0x3fb00000u);
// The magnified cover's `lo` and `hi` (`rect.x0 - 1`, `rect.x1 + 1` for the 4-cell rows).
const C_LO: vec2<u32> = vec2<u32>(0u, 0xbff00000u);
const C_HI: vec2<u32> = vec2<u32>(0u, 0x40140000u);
// `scanline::SNAP` (1e-9) and `1.0 - SNAP`.
const C_SNAP: vec2<u32> = vec2<u32>(0xe826d695u, 0x3e112e0bu);
const C_ONE_SNAP: vec2<u32> = vec2<u32>(0xff768fa1u, 0x3fefffffu);

var<private> lc_x0: array<vec2<u32>, CELL_EDGES>;
var<private> lc_y0: array<vec2<u32>, CELL_EDGES>;
var<private> lc_x1: array<vec2<u32>, CELL_EDGES>;
var<private> lc_y1: array<vec2<u32>, CELL_EDGES>;
var<private> lc_dir: array<i32, CELL_EDGES>;
var<private> lc_n: u32;
var<private> c_act: array<u32, CELL_EDGES>;
var<private> c_act_n: u32;
var<private> c_cuts: array<vec2<u32>, 50>;
var<private> sp_i: array<u32, CELL_EDGES>;
var<private> sp_a: array<vec2<u32>, CELL_EDGES>;
var<private> sp_b: array<vec2<u32>, CELL_EDGES>;
var<private> c_order: array<u32, CELL_EDGES>;
var<private> mid_x: array<vec2<u32>, CELL_EDGES>;
var<private> c_crossings: array<vec2<u32>, CELL_CROSSINGS>;
var<private> en_key: array<i32, CELL_ENTRIES>;
var<private> en_val: array<vec2<u32>, CELL_ENTRIES>;
var<private> en_n: u32;
var<private> cell_fail: bool;
// The cells' 64-bit areas, by row then column (`cell_areas`'s `cells`), and each cell's sum
// before the snap (0 where no run of the row reaches it).
var<private> cells64: array<vec2<u32>, 16>;
var<private> raw64: array<vec2<u32>, 16>;

// Edge `at`'s 64-bit coordinate `k` (x0, y0, x1, y1).
fn e64(at: u32, k: u32) -> vec2<u32> {
    return vec2<u32>(chunk[at + 5u + 2u * k], chunk[at + 6u + 2u * k]);
}

// An integral value of magnitude below 2^31 as an i32 (`as i64` on the core's small ones).
fn d_small_int(a: vec2<u32>) -> i32 {
    if (d64_is_zero(a)) {
        return 0;
    }
    let e = i32(d64_exp(a)) - 1023;
    let top = (((a.y & 0xfffffu) | 0x100000u) << 11u) | (a.x >> 21u);
    let v = i32(top >> u32(31 - e));
    return select(v, -v, (a.y & D64_SIGN) != 0u);
}

// `Edge::x_at` of local edge `i`.
fn lc_x_at(i: u32, y: vec2<u32>) -> vec2<u32> {
    if (d_le(y, lc_y0[i])) {
        return lc_x0[i];
    }
    if (d_ge(y, lc_y1[i])) {
        return lc_x1[i];
    }
    let t = d_mul(d_sub(y, lc_y0[i]), d_sub(lc_x1[i], lc_x0[i]));
    return d_add(lc_x0[i], d_div(t, d_sub(lc_y1[i], lc_y0[i])));
}

fn c_push(key: i32, v: vec2<u32>) {
    // Entries right of the four cells are summed after them: they change none of the cells.
    if (key > 3) {
        return;
    }
    if (en_n == CELL_ENTRIES) {
        cell_fail = true;
        return;
    }
    en_key[en_n] = key;
    en_val[en_n] = v;
    en_n += 1u;
}

// `scanline::cell_row`.
fn c_cell_row(x: vec2<u32>, xnext: vec2<u32>, d: vec2<u32>) {
    var x0 = x;
    var x1 = xnext;
    if (!d_lt(x, xnext)) {
        x0 = xnext;
        x1 = x;
    }
    let x0floor = d_floor(x0);
    let x0i = d_small_int(x0floor);
    let x1ceil = d_ceil(x1);
    let x1i = d_small_int(x1ceil);
    if (x1i <= x0i + 1) {
        let xmf = d_sub(d_mul(C_HALF, d_add(x, xnext)), x0floor);
        c_push(x0i, d_sub(d, d_mul(d, xmf)));
        c_push(x0i + 1, d_mul(d, xmf));
        return;
    }
    let s = d_div(C_ONE, d_sub(x1, x0));
    let x0f = d_sub(x0, x0floor);
    let a0 = d_mul(d_mul(d_mul(C_HALF, s), d_sub(C_ONE, x0f)), d_sub(C_ONE, x0f));
    let x1f = d_add(d_sub(x1, x1ceil), C_ONE);
    let am = d_mul(d_mul(d_mul(C_HALF, s), x1f), x1f);
    c_push(x0i, d_mul(d, a0));
    if (x1i == x0i + 2) {
        c_push(x0i + 1, d_mul(d, d_sub(d_sub(C_ONE, a0), am)));
    } else {
        let a1 = d_mul(s, d_sub(C_1P5, x0f));
        c_push(x0i + 1, d_mul(d, d_sub(a1, a0)));
        for (var xi = x0i + 2; xi < x1i - 1; xi++) {
            c_push(xi, d_mul(d, s));
        }
        let a2 = d_add(a1, d_mul(d_from_i32(x1i - x0i - 3), s));
        c_push(x1i - 1, d_mul(d, d_sub(d_sub(C_ONE, a2), am)));
    }
    c_push(x1i, d_mul(d, am));
}

// `scanline::accumulate` with the magnified rows' `lo` and `hi`.
fn c_accumulate(xa: vec2<u32>, xb: vec2<u32>, d: vec2<u32>) {
    if (d_le(xa, C_LO) && d_le(xb, C_LO)) {
        c_push(-1, d);
        return;
    }
    if (d_ge(xa, C_HI) && d_ge(xb, C_HI)) {
        return;
    }
    var start = xa;
    var end = xb;
    var piece = d;
    if (!(d_ge(xa, C_LO) && d_ge(xb, C_LO) && d_le(xa, C_HI) && d_le(xb, C_HI))) {
        // Clipped by the fraction of the band each part spans.
        var t = array<vec2<u32>, 2>(C_ZERO, C_ONE);
        let ends = array<vec2<u32>, 2>(xa, xb);
        for (var k = 0u; k < 2u; k++) {
            var bound = C_ZERO;
            var clip = false;
            if (d_lt(ends[k], C_LO)) {
                bound = C_LO;
                clip = true;
            } else if (d_gt(ends[k], C_HI)) {
                bound = C_HI;
                clip = true;
            }
            if (clip) {
                t[k] = d_div(d_sub(bound, xa), d_sub(xb, xa));
            }
        }
        var left = C_ZERO;
        if (d_lt(xa, C_LO)) {
            left = t[0];
        } else if (d_lt(xb, C_LO)) {
            left = d_sub(C_ONE, t[1]);
        }
        if (d_gt(left, C_ZERO)) {
            c_push(-1, d_mul(d, left));
        }
        if (!d_gt(t[1], t[0])) {
            return;
        }
        var x = array<vec2<u32>, 2>(C_ZERO, C_ZERO);
        for (var k = 0u; k < 2u; k++) {
            x[k] = d_clamp(d_add(xa, d_mul(d_sub(xb, xa), t[k])), C_LO, C_HI);
        }
        start = x[0];
        end = x[1];
        piece = d_mul(d, d_sub(t[1], t[0]));
    }
    c_cell_row(start, end, piece);
}

// `scanline::interval` over `ya..yb` of the active edges.
fn c_interval(ya: vec2<u32>, yb: vec2<u32>) {
    var m = 0u;
    for (var k = 0u; k < c_act_n; k++) {
        let i = c_act[k];
        if (d_le(lc_y0[i], ya) && d_ge(lc_y1[i], yb)) {
            sp_i[m] = i;
            m += 1u;
        }
    }
    if (m == 0u) {
        return;
    }
    for (var k = 0u; k < 2u * m; k++) {
        let v = lc_x_at(sp_i[k / 2u], select(ya, yb, k % 2u == 1u));
        if (k % 2u == 0u) {
            sp_a[k / 2u] = v;
        } else {
            sp_b[k / 2u] = v;
        }
    }
    // Stable, by x at the top, then at the bottom (`total_cmp`).
    for (var k = 1u; k < m; k++) {
        var j = k;
        loop {
            if (j == 0u) {
                break;
            }
            let c = d_total_cmp(sp_a[j - 1u], sp_a[j]);
            if (!(c > 0 || (c == 0 && d_total_cmp(sp_b[j - 1u], sp_b[j]) > 0))) {
                break;
            }
            let i = sp_i[j];
            let a = sp_a[j];
            let b = sp_b[j];
            sp_i[j] = sp_i[j - 1u];
            sp_a[j] = sp_a[j - 1u];
            sp_b[j] = sp_b[j - 1u];
            sp_i[j - 1u] = i;
            sp_a[j - 1u] = a;
            sp_b[j - 1u] = b;
            j -= 1u;
        }
    }
    // Insertion-sorted by x at the bottom: every swap a pair that crosses inside.
    for (var k = 0u; k < m; k++) {
        c_order[k] = k;
    }
    var crossed = 0u;
    var grazing = false;
    for (var k = 1u; k < m; k++) {
        var j = k;
        loop {
            if (j == 0u || !d_gt(sp_b[c_order[j - 1u]], sp_b[c_order[j]])) {
                break;
            }
            let a = c_order[j - 1u];
            let b = c_order[j];
            let d0 = d_sub(sp_a[a], sp_a[b]);
            let d1 = d_sub(sp_b[a], sp_b[b]);
            let yc = d_add(ya, d_mul(d_div(d0, d_sub(d0, d1)), d_sub(yb, ya)));
            if (d_gt(yc, ya) && d_lt(yc, yb)) {
                if (crossed == CELL_CROSSINGS) {
                    cell_fail = true;
                    return;
                }
                c_crossings[crossed] = yc;
                crossed += 1u;
            } else {
                grazing = true;
            }
            c_order[j - 1u] = b;
            c_order[j] = a;
            j -= 1u;
        }
    }
    // One band in the order at the top where nothing crosses or grazes; else bands between the
    // crossings, each in the order at its middle.
    let single = crossed == 0u && !grazing;
    var c = 0u;
    if (!single) {
        for (var k = 1u; k < crossed; k++) {
            var j = k;
            while (j > 0u && d_total_cmp(c_crossings[j - 1u], c_crossings[j]) > 0) {
                let v = c_crossings[j];
                c_crossings[j] = c_crossings[j - 1u];
                c_crossings[j - 1u] = v;
                j -= 1u;
            }
        }
        for (var k = 0u; k < crossed; k++) {
            if (c == 0u || !d_eq(c_crossings[c - 1u], c_crossings[k])) {
                c_crossings[c] = c_crossings[k];
                c += 1u;
            }
        }
    }
    var ba = ya;
    for (var band = 0u; band <= c; band++) {
        var bb = yb;
        if (band < c) {
            bb = c_crossings[band];
        }
        for (var k = 0u; k < m; k++) {
            c_order[k] = sp_i[k];
        }
        if (!single) {
            let mid = d_mul(C_HALF, d_add(ba, bb));
            for (var k = 0u; k < m; k++) {
                mid_x[k] = lc_x_at(c_order[k], mid);
            }
            for (var k = 1u; k < m; k++) {
                var j = k;
                while (j > 0u && d_total_cmp(mid_x[j - 1u], mid_x[j]) > 0) {
                    let v = mid_x[j];
                    let i = c_order[j];
                    mid_x[j] = mid_x[j - 1u];
                    c_order[j] = c_order[j - 1u];
                    mid_x[j - 1u] = v;
                    c_order[j - 1u] = i;
                    j -= 1u;
                }
            }
        }
        var winding = 0;
        for (var k = 0u; k < m; k++) {
            let i = c_order[k];
            let before = winding;
            winding += lc_dir[i];
            if ((before == 0) == (winding == 0)) {
                continue;
            }
            var ends = array<vec2<u32>, 2>(C_ZERO, C_ZERO);
            for (var q = 0u; q < 2u; q++) {
                ends[q] = lc_x_at(i, select(ba, bb, q == 1u));
            }
            var d = d_sub(bb, ba);
            if (before != 0) {
                d = d_neg(d);
            }
            c_accumulate(ends[0], ends[1], d);
            if (cell_fail) {
                return;
            }
        }
        ba = bb;
    }
}

// `scanline::cell_areas` of the layer at header `h` (its candidates `band`) at pixel (x, y), into
// `cells64`; false where a bound above was met.
fn exact_cells(h: u32, band: vec2<u32>, x: u32, y: u32) -> bool {
    let ox = d_from_u32(x);
    let oy = d_from_u32(y);
    let right = d_from_u32(x + 1u);
    let below = d_from_u32(y + 1u);
    cell_fail = false;
    lc_n = 0u;
    for (var i = 0u; i < band.y; i++) {
        let at = candidate(h, band.x + i);
        let x0 = e64(at, 0u);
        let y0 = e64(at, 1u);
        let x1 = e64(at, 2u);
        let y1 = e64(at, 3u);
        if (!(d_lt(y0, below) && d_gt(y1, oy) && d_lt(d_min(x0, x1), right))) {
            continue;
        }
        if (lc_n == CELL_EDGES) {
            return false;
        }
        lc_x0[lc_n] = d_mul(d_sub(x0, ox), C_FOUR);
        lc_y0[lc_n] = d_mul(d_sub(y0, oy), C_FOUR);
        lc_x1[lc_n] = d_mul(d_sub(x1, ox), C_FOUR);
        lc_y1[lc_n] = d_mul(d_sub(y1, oy), C_FOUR);
        lc_dir[lc_n] = i32_at(at + 4u);
        lc_n += 1u;
    }
    for (var s = 0u; s < 16u; s++) {
        cells64[s] = C_ZERO;
        raw64[s] = C_ZERO;
    }
    for (var row = 0u; row < 4u; row++) {
        let top = d_from_u32(row);
        let bottom = d_from_u32(row + 1u);
        c_act_n = 0u;
        for (var i = 0u; i < lc_n; i++) {
            let reaches = d_lt(d_min(lc_x0[i], lc_x1[i]), C_HI);
            if (d_lt(lc_y0[i], bottom) && d_gt(lc_y1[i], top) && reaches) {
                c_act[c_act_n] = i;
                c_act_n += 1u;
            }
        }
        if (c_act_n == 0u) {
            continue;
        }
        var n = 2u;
        c_cuts[0] = top;
        c_cuts[1] = bottom;
        for (var k = 0u; k < 2u * c_act_n; k++) {
            let i = c_act[k / 2u];
            let v = select(lc_y0[i], lc_y1[i], k % 2u == 1u);
            if (d_gt(v, top) && d_lt(v, bottom)) {
                c_cuts[n] = v;
                n += 1u;
            }
        }
        for (var k = 1u; k < n; k++) {
            var j = k;
            while (j > 0u && d_total_cmp(c_cuts[j - 1u], c_cuts[j]) > 0) {
                let v = c_cuts[j];
                c_cuts[j] = c_cuts[j - 1u];
                c_cuts[j - 1u] = v;
                j -= 1u;
            }
        }
        var c = 0u;
        for (var k = 0u; k < n; k++) {
            if (c == 0u || !d_eq(c_cuts[c - 1u], c_cuts[k])) {
                c_cuts[c] = c_cuts[k];
                c += 1u;
            }
        }
        en_n = 0u;
        for (var k = 0u; k + 1u < c; k++) {
            c_interval(c_cuts[k], c_cuts[k + 1u]);
            if (cell_fail) {
                return false;
            }
        }
        // `scanline::emit_row` over the row's four cells: entries summed by cell, each cell's in
        // the order they were made.
        var sum = C_ZERO;
        for (var key = -1; key < 4; key++) {
            var any_here = false;
            var next = 4;
            for (var k = 0u; k < en_n; k++) {
                if (en_key[k] == key) {
                    sum = d_add(sum, en_val[k]);
                    any_here = true;
                } else if (en_key[k] > key) {
                    next = min(next, en_key[k]);
                }
            }
            if (!any_here) {
                continue;
            }
            let x0 = max(key, 0);
            let x1 = min(next, 4);
            if (x0 >= x1) {
                continue;
            }
            for (var col = x0; col < x1; col++) {
                raw64[row * 4u + u32(col)] = sum;
            }
            var area = sum;
            if (d_gt(sum, C_ONE_SNAP)) {
                area = C_ONE;
            } else if (d_lt(sum, C_SNAP)) {
                continue;
            }
            for (var col = x0; col < x1; col++) {
                cells64[row * 4u + u32(col)] = area;
            }
        }
    }
    return true;
}

// The rounding of the two sums that make the core's area of a pixel and the mean of its cells' sums
// before their snap: the core's along its tile row, `rows` edges of which `pairs` may cross, its
// entries at the `width` cells from its left side less one to the pixel, and the cells' own, four
// magnified rows of seven cells. A row of `e` edges is cut into at most 2e + 1 intervals, each into
// at most `pairs` + 1 bands (a band ends at a swap of two edges' order); each band's at most e
// boundary edges make at most two entries at any one cell, each at most its band's height (the
// heights sum to the row's, 1) and rounded within 16 units of the last place. So at most k = (2e +
// 1)(pairs + 1) e cells entries are summed, every running sum within 1 + 2e (the row's sum up to a
// cell is that cell's area, in [0, 1], before the cell's own entries), and the sum rounds within k
// (1 + 2e) + 16 e cells units. Each boundary's x is read where coordinates lie within 2^17 of the
// frame's corner (the guard band, 65536 pixels): rounded within 2^-35 of a pixel, across x or along
// y, it moves the area by at most 2^-35 a boundary edge. Doubled, in units of 2^-53.
fn sum_rounding(rows: u32, pairs: u32, width: u32) -> f32 {
    let e = f32(rows);
    let cells = e * f32(width + 30u);
    return 0x1p-52f * cells * ((2.0 * e + 1.0) * (f32(pairs) + 1.0) * (2.0 * e + 1.0) + 16.0)
        + e * 0x1p-33f;
}

// The core's 32-bit area of a listed pixel whose 64-bit sum is `a` (`emit_row`'s snap to 1 above
// 1 - SNAP, then `as f32`), as its bits.
fn core_area_bits(a: vec2<u32>) -> u32 {
    if (d_gt(a, C_ONE_SNAP)) {
        return 0x3f800000u;
    }
    return d_to_f32_rne(a);
}

// What the core decides on its area: listed (not below SNAP), whole (its f32 at least 1), and its
// 8-bit coverage; one word, so two readings compare whole.
fn area_reading(a: vec2<u32>) -> u32 {
    let bits = core_area_bits(a);
    let listed = !d_lt(a, C_SNAP);
    let whole = bits >= 0x3f800000u && bits < 0x80000000u;
    return select(0u, 0x200u, listed) | select(0u, 0x100u, whole) | coverage_byte(bits);
}

struct Decided {
    // The core lists the pixel at some area within the margin.
    listed: bool,
    // Every area within the margin reads alike.
    sure: bool,
    // The area's bits, as the core would store the cells' mean.
    bits: u32,
}

// The core's decisions on its area, from the mean of the cells' sums before their snap (the
// pixel's area but for the two sums' rounding) and that rounding.
fn decide_area(rounding: f32) -> Decided {
    var sum = C_ZERO;
    for (var s = 0u; s < 16u; s++) {
        sum = d_add(sum, raw64[s]);
    }
    let mean = d_mul(sum, C_SIXTEENTH);
    // The rounding as a binary64 and one more 2^-48, past the rounding of the mean and of
    // mean -/+ margin.
    let wide = d_add(d_from_f32(rounding), vec2<u32>(0u, 0x3cf00000u));
    let low = area_reading(d_sub(mean, wide));
    let high = area_reading(d_add(mean, wide));
    return Decided((high & 0x200u) != 0u, low == high, core_area_bits(mean));
}
