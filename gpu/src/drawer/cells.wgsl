// A path layer's exact coverage of one pixel, as the core computes it, for the list pass of the
// exact arm: the pixel's area (`scanline::cover` over the core's tile row, the run of the pixel
// summed left to right from the tile's left side) and its 16 cells' areas (`scanline::cell_areas`,
// `cover` over the pixel magnified four times), each replayed operation by operation in soft
// binary64 (`f64.wgsl`), in the core's order, so every decision the core takes on them (listed or
// not, whole or not, the 8-bit coverages) is the core's.
//
// The replay keeps the edges of the row it covers and the entries it sums only where they fit:
// - the edges active in the row (their y range and where they lie in the chunk) for the first
//   ACT_KEPT of them; the others are found again in the layer's candidates at each pass over the
//   row, in the candidates' order, which is the core's;
// - an interval's crossings are kept sorted while CROSS_KEPT of them fit; past that, each band's
//   bottom (the least crossing below its top) is found again from the edges' order at the
//   interval's top and bottom;
// - a row's entries are summed by key (a pixel or cell column, ascending), each key's in the
//   order made: the least key not yet summed is added as it is made, the next keys' entries are
//   held, HELD at most (the greatest key held gives way when they do not fit), and the row is
//   covered again from the first key not summed until every key is;
// - the edges spanning one interval are sorted, and kept for it: SPAN_MOST of them. That is
//   the replay's one bound; a pixel whose row has more is refused by name, with the count.
//
// An edge row in a layer's chunk: x0, y0, x1, y1 as 32-bit floats in the layer's coordinates, its
// winding, then x0, y0, x1, y1 as the core's 64-bit floats, two words each (`upload.rs`).

const EDGE_WORDS: u32 = 13u;
const ACT_KEPT: u32 = 64u;
const HELD: u32 = 48u;
const CROSS_KEPT: u32 = 32u;

// SPAN_MOST is what the list pass's memory leaves for spanning edges within WGSL's guaranteed
// 8,192 bytes (LISTS_BUDGET), its private memory and its deepest chain of calls' own variables
// together, from this layout:
// - fixed, at most LISTS_FIXED_BYTES: the active edges kept (ACT_KEPT at 20 bytes: 1,280), the
//   crossings kept (CROSS_KEPT at 8: 256), the held entries (HELD at 12: 576), the cells (128),
//   the classifier's ranges (`RANGES` at 8: 256), the order points' tables, the private scalars,
//   and the deepest chain of calls' own variables;
// - a reserve, LISTS_RESERVE (a sixteenth of the budget), which a later addition to the fixed
//   part spends before the bound moves;
// - per spanning edge, SPAN_BYTES: its coordinates (32) and winding (4), its x at the interval's
//   top and bottom and at the band's middle (24), and its places in the two orders (8).
// The drawer's unit test measures the layout as naga lays it out (`drawer::tests`).
const LISTS_BUDGET: u32 = 8192u;
const LISTS_FIXED_BYTES: u32 = 3328u;
const LISTS_RESERVE: u32 = 512u;
const SPAN_BYTES: u32 = 68u;
const SPAN_MOST: u32 = (LISTS_BUDGET - LISTS_FIXED_BYTES - LISTS_RESERVE) / SPAN_BYTES;

const C_ZERO: vec2<u32> = vec2<u32>(0u, 0u);
const C_HALF: vec2<u32> = vec2<u32>(0u, 0x3fe00000u);
const C_ONE: vec2<u32> = vec2<u32>(0u, 0x3ff00000u);
const C_1P5: vec2<u32> = vec2<u32>(0u, 0x3ff80000u);
const C_FOUR: vec2<u32> = vec2<u32>(0u, 0x40100000u);
// `scanline::SNAP` (1e-9) and `1.0 - SNAP`.
const C_SNAP: vec2<u32> = vec2<u32>(0xe826d695u, 0x3e112e0bu);
const C_ONE_SNAP: vec2<u32> = vec2<u32>(0xff768fa1u, 0x3fefffffu);

// The cover being replayed: the layer's header and candidates; magnified (the cells' rows of
// pixel (rp_ox, rp_oy), each edge `(v - o) * 4` as `cell_areas` makes it, among the edges its
// filter keeps) or not (the pixel's row of the tile); the row's `lo` and `hi`, `lo`'s key, and the
// greatest key summed (the last cell, or the pixel).
var<private> rp_h: u32;
var<private> rp_band: vec2<u32>;
var<private> rp_cells: bool;
var<private> rp_ox: vec2<u32>;
var<private> rp_oy: vec2<u32>;
var<private> rp_right: vec2<u32>;
var<private> rp_below: vec2<u32>;
var<private> rp_top: vec2<u32>;
var<private> rp_bottom: vec2<u32>;
var<private> rp_lo: vec2<u32>;
var<private> rp_hi: vec2<u32>;
var<private> rp_lo_key: i32;
var<private> rp_kmax: i32;
// The edges spanning the interval past SPAN_MOST, when the replay met it; 0 otherwise.
var<private> rp_over: u32;

// The row's active edges: their count, the first ACT_KEPT's y range and chunk row, and the
// candidate after the last one kept. `pr_*`: the edge a probe last found active; `act_cur`: the
// candidate the next one past ACT_KEPT is looked for from.
var<private> act_n: u32;
var<private> act_y0: array<vec2<u32>, ACT_KEPT>;
var<private> act_y1: array<vec2<u32>, ACT_KEPT>;
var<private> act_at: array<u32, ACT_KEPT>;
var<private> act_resume: u32;
var<private> act_cur: u32;
var<private> pr_y0: vec2<u32>;
var<private> pr_y1: vec2<u32>;
var<private> pr_at: u32;

// The interval's spanning edges, as `interval`'s `spanning`: each one's coordinates and winding,
// its x at the interval's top and bottom, at the band's middle; `sp_top`, their order at the top
// (stable), `sp_ord` at the band's middle.
var<private> sp_n: u32;
var<private> sp_x0: array<vec2<u32>, SPAN_MOST>;
var<private> sp_y0: array<vec2<u32>, SPAN_MOST>;
var<private> sp_x1: array<vec2<u32>, SPAN_MOST>;
var<private> sp_y1: array<vec2<u32>, SPAN_MOST>;
var<private> sp_dir: array<i32, SPAN_MOST>;
var<private> sp_a: array<vec2<u32>, SPAN_MOST>;
var<private> sp_b: array<vec2<u32>, SPAN_MOST>;
var<private> sp_m: array<vec2<u32>, SPAN_MOST>;
var<private> sp_top: array<u32, SPAN_MOST>;
var<private> sp_ord: array<u32, SPAN_MOST>;
var<private> cross_y: array<vec2<u32>, CROSS_KEPT>;

// The row's summing: keys below `w_first` are summed (`w_done`, the row's sum through them);
// `w_first` is summed as its entries are made (`w_run`, `w_seen`); keys between it and `w_cut`
// are held.
var<private> w_first: i32;
var<private> w_cut: i32;
var<private> w_done: vec2<u32>;
var<private> w_run: vec2<u32>;
var<private> w_seen: bool;
var<private> held_n: u32;
var<private> held_key: array<i32, HELD>;
var<private> held_val: array<vec2<u32>, HELD>;

// What the replay found: the cells' 64-bit areas, by row then column (`cell_areas`'s `cells`);
// the pixel's sum and whether a run covers it.
var<private> cells64: array<vec2<u32>, 16>;
var<private> area_sum: vec2<u32>;
var<private> area_run: bool;

// Edge `at`'s 64-bit coordinate `k` (x0, y0, x1, y1).
fn e64(at: u32, k: u32) -> vec2<u32> {
    return vec2<u32>(chunk[at + 5u + 2u * k], chunk[at + 6u + 2u * k]);
}

// Its coordinate as the cover reads it: magnified about the pixel's corner for the cells.
fn rp_coord(at: u32, k: u32) -> vec2<u32> {
    let v = e64(at, k);
    if (!rp_cells) {
        return v;
    }
    return d_mul(d_sub(v, select(rp_ox, rp_oy, k % 2u == 1u)), C_FOUR);
}

// An integral value of magnitude below 2^31 as an i32 (`as i64` on the core's small ones).
fn d_small_int(a: vec2<u32>) -> i32 {
    if (d64_is_zero(a)) {
        return 0;
    }
    let e = i32(d64_exp(a)) - 1023;
    let top_bits = (((a.y & 0xfffffu) | 0x100000u) << 11u) | (a.x >> 21u);
    let v = i32(top_bits >> u32(31 - e));
    return select(v, -v, (a.y & D64_SIGN) != 0u);
}

// Whether candidate `i` is active in the row (`cover`'s filter, after `cell_areas`'s for the
// cells), its y range and row then in `pr_*`. A magnified edge's least x is below 4, the filter's
// `hi` being 5: `x - ox < 1` rounds to at most 1.
fn probe(i: u32) -> bool {
    let at = candidate(rp_h, rp_band.x + i);
    if (rp_cells) {
        if (!(d_lt(e64(at, 1u), rp_below) && d_gt(e64(at, 3u), rp_oy)
            && d_lt(d_min(e64(at, 0u), e64(at, 2u)), rp_right))) {
            return false;
        }
    } else if (!d_lt(d_min(e64(at, 0u), e64(at, 2u)), rp_hi)) {
        return false;
    }
    let y0 = rp_coord(at, 1u);
    let y1 = rp_coord(at, 3u);
    if (!(d_lt(y0, rp_bottom) && d_gt(y1, rp_top))) {
        return false;
    }
    pr_y0 = y0;
    pr_y1 = y1;
    pr_at = at;
    return true;
}

fn row_active() {
    act_n = 0u;
    act_resume = rp_band.y;
    for (var i = 0u; i < rp_band.y; i++) {
        if (!probe(i)) {
            continue;
        }
        if (act_n < ACT_KEPT) {
            act_y0[act_n] = pr_y0;
            act_y1[act_n] = pr_y1;
            act_at[act_n] = pr_at;
        } else if (act_n == ACT_KEPT) {
            act_resume = i;
        }
        act_n += 1u;
    }
}

// Active edge `k` into `pr_*`, for `k` counting up from 0 after `act_cur = act_resume`.
fn act_load(k: u32) {
    if (k < ACT_KEPT) {
        pr_y0 = act_y0[k];
        pr_y1 = act_y1[k];
        pr_at = act_at[k];
        return;
    }
    loop {
        let i = act_cur;
        act_cur += 1u;
        if (probe(i)) {
            return;
        }
    }
}

// The row's next cut below `y` (`cover`'s `cuts`, sorted and without repeats).
fn next_cut(y: vec2<u32>) -> vec2<u32> {
    var next = rp_bottom;
    act_cur = act_resume;
    for (var k = 0u; k < act_n; k++) {
        act_load(k);
        for (var q = 0u; q < 2u; q++) {
            let v = select(pr_y0, pr_y1, q == 1u);
            if (d_gt(v, y) && d_lt(v, next)) {
                next = v;
            }
        }
    }
    return next;
}

// `Edge::x_at` of spanning edge `i`.
fn sp_x_at(i: u32, y: vec2<u32>) -> vec2<u32> {
    if (d_le(y, sp_y0[i])) {
        return sp_x0[i];
    }
    if (d_ge(y, sp_y1[i])) {
        return sp_x1[i];
    }
    let t = d_mul(d_sub(y, sp_y0[i]), d_sub(sp_x1[i], sp_x0[i]));
    return d_add(sp_x0[i], d_div(t, d_sub(sp_y1[i], sp_y0[i])));
}

// One entry of the row (`entries.push`): summed now if its key is `w_first`, held if between
// `w_first` and `w_cut`, left for a later cover of the row past it, dropped past the last key summed.
fn put(key: i32, v: vec2<u32>) {
    if (key > rp_kmax || key < w_first || key >= w_cut) {
        return;
    }
    if (key == w_first) {
        w_run = d_add(w_run, v);
        w_seen = true;
        return;
    }
    if (held_n == HELD) {
        var big = key;
        for (var j = 0u; j < held_n; j++) {
            big = max(big, held_key[j]);
        }
        w_cut = big;
        var kept = 0u;
        for (var j = 0u; j < held_n; j++) {
            if (held_key[j] < w_cut) {
                held_key[kept] = held_key[j];
                held_val[kept] = held_val[j];
                kept += 1u;
            }
        }
        held_n = kept;
        if (key >= w_cut) {
            return;
        }
    }
    held_key[held_n] = key;
    held_val[held_n] = v;
    held_n += 1u;
}

// `scanline::cell_row`: its entries, keys ascending from its first cell, made one at a time (one
// call of `put`, as Mesa inlines every call).
fn cell_row(x: vec2<u32>, xnext: vec2<u32>, d: vec2<u32>) {
    var x0 = x;
    var x1 = xnext;
    if (!d_lt(x, xnext)) {
        x0 = xnext;
        x1 = x;
    }
    let x0floor = d_floor(x0);
    let x0i = d_small_int(x0floor);
    let x1ceil = d_ceil(x1);
    var x1i = d_small_int(x1ceil);
    let narrow = x1i <= x0i + 1;
    var xmf = C_ZERO;
    var s = C_ZERO;
    var a0 = C_ZERO;
    var am = C_ZERO;
    var a1 = C_ZERO;
    var a2 = C_ZERO;
    if (narrow) {
        xmf = d_sub(d_mul(C_HALF, d_add(x, xnext)), x0floor);
        x1i = x0i + 1;
    } else {
        s = d_div(C_ONE, d_sub(x1, x0));
        let x0f = d_sub(x0, x0floor);
        a0 = d_mul(d_mul(d_mul(C_HALF, s), d_sub(C_ONE, x0f)), d_sub(C_ONE, x0f));
        let x1f = d_add(d_sub(x1, x1ceil), C_ONE);
        am = d_mul(d_mul(d_mul(C_HALF, s), x1f), x1f);
        a1 = d_mul(s, d_sub(C_1P5, x0f));
        a2 = d_add(a1, d_mul(d_from_i32(x1i - x0i - 3), s));
    }
    let ds = d_mul(d, s);
    for (var xi = x0i; xi <= min(x1i, rp_kmax); xi++) {
        var v = ds;
        if (narrow) {
            v = select(d_mul(d, xmf), d_sub(d, d_mul(d, xmf)), xi == x0i);
        } else if (xi == x0i) {
            v = d_mul(d, a0);
        } else if (xi == x1i) {
            v = d_mul(d, am);
        } else if (x1i == x0i + 2) {
            v = d_mul(d, d_sub(d_sub(C_ONE, a0), am));
        } else if (xi == x0i + 1) {
            v = d_mul(d, d_sub(a1, a0));
        } else if (xi == x1i - 1) {
            v = d_mul(d, d_sub(d_sub(C_ONE, a2), am));
        }
        put(xi, v);
    }
}

// `scanline::accumulate`.
fn accumulate(xa: vec2<u32>, xb: vec2<u32>, d: vec2<u32>) {
    if (d_ge(xa, rp_hi) && d_ge(xb, rp_hi)) {
        return;
    }
    // Its part left of `lo`, an entry at `lo`'s key, and the part it puts in cells (`cell_row`).
    var has_left = false;
    var left = C_ZERO;
    var row = true;
    var start = xa;
    var end = xb;
    var piece = d;
    if (d_le(xa, rp_lo) && d_le(xb, rp_lo)) {
        has_left = true;
        left = d;
        row = false;
    } else if (!(d_ge(xa, rp_lo) && d_ge(xb, rp_lo) && d_le(xa, rp_hi) && d_le(xb, rp_hi))) {
        // Clipped by the fraction of the band each part spans.
        var t = array<vec2<u32>, 2>(C_ZERO, C_ONE);
        let ends = array<vec2<u32>, 2>(xa, xb);
        for (var k = 0u; k < 2u; k++) {
            var bound = C_ZERO;
            var clip = false;
            if (d_lt(ends[k], rp_lo)) {
                bound = rp_lo;
                clip = true;
            } else if (d_gt(ends[k], rp_hi)) {
                bound = rp_hi;
                clip = true;
            }
            if (clip) {
                t[k] = d_div(d_sub(bound, xa), d_sub(xb, xa));
            }
        }
        var part = C_ZERO;
        if (d_lt(xa, rp_lo)) {
            part = t[0];
        } else if (d_lt(xb, rp_lo)) {
            part = d_sub(C_ONE, t[1]);
        }
        if (d_gt(part, C_ZERO)) {
            has_left = true;
            left = d_mul(d, part);
        }
        row = d_gt(t[1], t[0]);
        if (row) {
            var x = array<vec2<u32>, 2>(C_ZERO, C_ZERO);
            for (var k = 0u; k < 2u; k++) {
                x[k] = d_clamp(d_add(xa, d_mul(d_sub(xb, xa), t[k])), rp_lo, rp_hi);
            }
            start = x[0];
            end = x[1];
            piece = d_mul(d, d_sub(t[1], t[0]));
        }
    }
    if (has_left) {
        put(rp_lo_key, left);
    }
    if (row) {
        cell_row(start, end, piece);
    }
}

// `interval`'s `yc` of spanning edges `a` and `b`, `a` the earlier at the interval's top.
fn crossing(a: u32, b: u32, ya: vec2<u32>, yb: vec2<u32>) -> vec2<u32> {
    let d0 = d_sub(sp_a[a], sp_a[b]);
    let d1 = d_sub(sp_b[a], sp_b[b]);
    return d_add(ya, d_mul(d_div(d0, d_sub(d0, d1)), d_sub(yb, ya)));
}

// `scanline::interval` over `ya..yb`. Its insertion sort by x at the bottom swaps each pair whose
// order there is the reverse of its order at the top, once, the one earlier at the top first: the
// crossings are those pairs' `yc` inside the interval, each band's bottom the least of them below
// its top. A pair whose `yc` is not inside grazes; with no crossing and no graze the interval is
// one band in the order at its top, else each band is in the order at its middle.
fn interval(ya: vec2<u32>, yb: vec2<u32>) {
    sp_n = 0u;
    var over = 0u;
    act_cur = act_resume;
    for (var k = 0u; k < act_n; k++) {
        act_load(k);
        if (!(d_le(pr_y0, ya) && d_ge(pr_y1, yb))) {
            continue;
        }
        if (sp_n == SPAN_MOST) {
            over += 1u;
            continue;
        }
        sp_y0[sp_n] = pr_y0;
        sp_y1[sp_n] = pr_y1;
        sp_x0[sp_n] = rp_coord(pr_at, 0u);
        sp_x1[sp_n] = rp_coord(pr_at, 2u);
        sp_dir[sp_n] = i32_at(pr_at + 4u);
        sp_n += 1u;
    }
    if (over > 0u) {
        rp_over = sp_n + over;
        return;
    }
    let m = sp_n;
    if (m == 0u) {
        return;
    }
    for (var i = 0u; i < 2u * m; i++) {
        let v = sp_x_at(i / 2u, select(ya, yb, i % 2u == 1u));
        if (i % 2u == 0u) {
            sp_a[i / 2u] = v;
        } else {
            sp_b[i / 2u] = v;
        }
    }
    // Stable, by x at the top, then at the bottom (`total_cmp`).
    for (var k = 0u; k < m; k++) {
        var j = k;
        loop {
            if (j == 0u) {
                break;
            }
            let p = sp_top[j - 1u];
            let c = d_total_cmp(sp_a[p], sp_a[k]);
            if (!(c > 0 || (c == 0 && d_total_cmp(sp_b[p], sp_b[k]) > 0))) {
                break;
            }
            sp_top[j] = p;
            j -= 1u;
        }
        sp_top[j] = k;
    }
    // The crossings, sorted and without repeats, kept while CROSS_KEPT hold them; past that,
    // each band's bottom is found again from the pairs.
    var crossings = 0u;
    var kept_all = true;
    var grazing = false;
    for (var q = 1u; q < m; q++) {
        for (var p = 0u; p < q; p++) {
            if (!d_gt(sp_b[sp_top[p]], sp_b[sp_top[q]])) {
                continue;
            }
            let yc = crossing(sp_top[p], sp_top[q], ya, yb);
            if (!(d_gt(yc, ya) && d_lt(yc, yb))) {
                grazing = true;
                continue;
            }
            var j = crossings;
            while (j > 0u && d_gt(cross_y[j - 1u], yc)) {
                j -= 1u;
            }
            if (j > 0u && d_eq(cross_y[j - 1u], yc)) {
                continue;
            }
            if (crossings == CROSS_KEPT) {
                kept_all = false;
                continue;
            }
            for (var i = crossings; i > j; i--) {
                cross_y[i] = cross_y[i - 1u];
            }
            cross_y[j] = yc;
            crossings += 1u;
        }
    }
    let single = crossings == 0u && kept_all && !grazing;
    var ba = ya;
    var band = 0u;
    loop {
        var bb = yb;
        if (kept_all) {
            if (band < crossings) {
                bb = cross_y[band];
            }
        } else {
            for (var q = 1u; q < m; q++) {
                for (var p = 0u; p < q; p++) {
                    if (!d_gt(sp_b[sp_top[p]], sp_b[sp_top[q]])) {
                        continue;
                    }
                    let yc = crossing(sp_top[p], sp_top[q], ya, yb);
                    if (d_gt(yc, ba) && d_lt(yc, bb)) {
                        bb = yc;
                    }
                }
            }
        }
        band += 1u;
        if (single) {
            for (var k = 0u; k < m; k++) {
                sp_ord[k] = sp_top[k];
            }
        } else {
            let mid = d_mul(C_HALF, d_add(ba, bb));
            for (var k = 0u; k < m; k++) {
                sp_m[k] = sp_x_at(k, mid);
            }
            // The order at the top, stably sorted by x at the middle (`total_cmp`).
            for (var k = 0u; k < m; k++) {
                let i = sp_top[k];
                var j = k;
                while (j > 0u && d_total_cmp(sp_m[sp_ord[j - 1u]], sp_m[i]) > 0) {
                    sp_ord[j] = sp_ord[j - 1u];
                    j -= 1u;
                }
                sp_ord[j] = i;
            }
        }
        var winding = 0;
        for (var k = 0u; k < m; k++) {
            let i = sp_ord[k];
            let before = winding;
            winding += sp_dir[i];
            if ((before == 0) == (winding == 0)) {
                continue;
            }
            // Its x at the band's top and bottom (`x_at`; at the interval's, the values above).
            var ends = array<vec2<u32>, 2>(sp_a[i], sp_b[i]);
            for (var q = 0u; q < 2u; q++) {
                let y = select(ba, bb, q == 1u);
                if (!d_eq(y, select(ya, yb, q == 1u))) {
                    ends[q] = sp_x_at(i, y);
                }
            }
            var d = d_sub(bb, ba);
            if (before != 0) {
                d = d_neg(d);
            }
            accumulate(ends[0], ends[1], d);
        }
        if (single || d_eq(bb, yb)) {
            break;
        }
        ba = bb;
    }
}

// A key's run, its row's sum through it (`emit_row`): the cells from its column to the row's end
// (a later key's run takes its own), snapped; the pixel's sum.
fn record(row: u32, key: i32, sum: vec2<u32>) {
    if (!rp_cells) {
        area_sum = sum;
        area_run = true;
        return;
    }
    var area = sum;
    if (d_gt(sum, C_ONE_SNAP)) {
        area = C_ONE;
    } else if (d_lt(sum, C_SNAP)) {
        area = C_ZERO;
    }
    for (var col = u32(max(key, 0)); col < 4u; col++) {
        cells64[row * 4u + col] = area;
    }
}

// `scanline::cover`'s row `top..bottom`, its entries summed key by key as `emit_row` sums them,
// each key's run recorded.
fn cover_row(row: u32) {
    row_active();
    if (act_n == 0u) {
        return;
    }
    w_done = C_ZERO;
    w_first = rp_lo_key;
    loop {
        w_cut = rp_kmax + 1;
        w_run = w_done;
        w_seen = false;
        held_n = 0u;
        var ya = rp_top;
        loop {
            let yb = next_cut(ya);
            interval(ya, yb);
            if (rp_over != 0u || d_eq(yb, rp_bottom)) {
                break;
            }
            ya = yb;
        }
        if (rp_over != 0u) {
            return;
        }
        if (w_seen) {
            w_done = w_run;
            record(row, w_first, w_done);
        }
        var prev = w_first;
        loop {
            var key = w_cut;
            for (var j = 0u; j < held_n; j++) {
                if (held_key[j] > prev && held_key[j] < key) {
                    key = held_key[j];
                }
            }
            if (key == w_cut) {
                break;
            }
            for (var j = 0u; j < held_n; j++) {
                if (held_key[j] == key) {
                    w_done = d_add(w_done, held_val[j]);
                }
            }
            record(row, key, w_done);
            prev = key;
        }
        if (w_cut > rp_kmax) {
            break;
        }
        w_first = w_cut;
    }
}

// The core's 32-bit area of a listed pixel whose 64-bit sum is `a` (`emit_row`'s snap to 1 above
// 1 - SNAP, then `as f32`), as its bits.
fn core_area_bits(a: vec2<u32>) -> u32 {
    if (d_gt(a, C_ONE_SNAP)) {
        return 0x3f800000u;
    }
    return d_to_f32_rne(a);
}

struct Exact {
    // The core lists the pixel (a run covers it, its sum not below SNAP).
    listed: bool,
    // Its area's f32 bits.
    bits: u32,
    // The edges spanning one interval of a row past SPAN_MOST, where the replay met it; 0
    // otherwise.
    over: u32,
}

// The layer at header `h` (its candidates `band`) at pixel (x, y), its tile's row of the layer's
// box running from `left` to `right`: the pixel's area as the core's tile row sums it, and where
// the core lists it, its cells (`cells64`).
fn exact_coverage(h: u32, band: vec2<u32>, x: u32, y: u32, left: u32, right: u32) -> Exact {
    rp_h = h;
    rp_band = band;
    rp_over = 0u;
    rp_cells = false;
    rp_top = d_from_u32(y);
    rp_bottom = d_from_u32(y + 1u);
    rp_lo = d_from_i32(i32(left) - 1);
    rp_hi = d_from_u32(right + 1u);
    rp_lo_key = i32(left) - 1;
    rp_kmax = i32(x);
    area_run = false;
    cover_row(0u);
    var out = Exact(false, 0u, rp_over);
    if (rp_over != 0u || !area_run || d_lt(area_sum, C_SNAP)) {
        return out;
    }
    out.listed = true;
    out.bits = core_area_bits(area_sum);
    // `cell_areas`: `cover` over the pixel magnified four times about its corner, on the grid's
    // rectangle (0, 0)..(4, 4).
    rp_cells = true;
    rp_ox = d_from_u32(x);
    rp_oy = rp_top;
    rp_right = d_from_u32(x + 1u);
    rp_below = rp_bottom;
    rp_lo = d_from_i32(-1);
    rp_hi = d_from_u32(5u);
    rp_lo_key = -1;
    rp_kmax = 3;
    for (var s = 0u; s < 16u; s++) {
        cells64[s] = C_ZERO;
    }
    for (var row = 0u; row < 4u; row++) {
        rp_top = d_from_u32(row);
        rp_bottom = d_from_u32(row + 1u);
        cover_row(row);
        if (rp_over != 0u) {
            out.over = rp_over;
            return out;
        }
    }
    return out;
}

// The bound on the rounding of the core's sum of a pixel's area along its tile row and of its
// cells' sums: the core's along its tile row, `rows` edges of which `pairs` may cross, its entries
// at the `width` cells from its left side less one to the pixel, and the cells' own, four
// magnified rows of seven cells. A row of `e` edges is cut into at most 2e + 1 intervals, each into
// at most `pairs` + 1 bands (a band ends at a swap of two edges' order); each band's at most e
// boundary edges make at most two entries at any one cell, each at most its band's height (the
// heights sum to the row's, 1) and rounded within 16 units of the last place. So at most k = (2e +
// 1)(pairs + 1) e cells entries are summed, every running sum within 1 + 2e (the row's sum up to a
// cell is that cell's area, in [0, 1], before the cell's own entries), and the sum rounds within k
// (1 + 2e) + 16 e cells units. Each boundary's x is read where coordinates lie within 2^17 of the
// frame's corner (the guard band, 65536 pixels): rounded within 2^-35 of a pixel, across x or along
// y, it moves the area by at most 2^-35 a boundary edge. Doubled, in units of 2^-53. Where it is
// below 2^-30 and no edge can reach into the pixel, the core's sums snap to the winding's 0 or 1.
fn sum_rounding(rows: u32, pairs: u32, width: u32) -> f32 {
    let e = f32(rows);
    let cells = e * f32(width + 30u);
    return 0x1p-52f * cells * ((2.0 * e + 1.0) * (f32(pairs) + 1.0) * (2.0 * e + 1.0) + 16.0)
        + e * 0x1p-33f;
}
