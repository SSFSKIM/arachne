// A path layer's depth along its curve, read as the core reads it (`depth::Centreline`, through
// `path::CurveDepth`), bit for bit: every 64-bit float operation in the core's order, on the
// soft binary64 of `f64.wgsl`, from the table `table.wgsl` declares.
//
// The core reads among candidate lists it builds from a fine grid (`CurveDepth::near_cut`) or
// the tiles (`CurveDepth::candidates`), then cuts (`Centreline::cut`). This file builds no list:
// it streams, in ascending segment order, over a set that holds the core's own, and filters where
// the result depends on the exact set:
// - A read (`Centreline::find`, `key_under`, `keys_among`) folds the front key over the segments
//   holding its point and keeps the first nearest. Any ascending set holding every holder and the
//   nearest of the point reads alike (the core's own argument on `keys_under`, `candidates`,
//   `around`, `near_cut`). The pixel's tile list is such a set where the core's `candidates` test
//   answers from the tile (its `near` is a subset of it); every segment of the curve is one always.
// - A slide (`Centreline::slides_among`, `slide_under`) folds over every candidate within reach,
//   so its set is rebuilt with the core's own filters: the cut's (`gap2(box) <= limit^2`, the
//   limit from the centre's nearest segment) then `slides_among`'s, over a set holding the cut's
//   candidates.
// Private helpers carry the prefix cv_ / CV_.

// 64-bit constants, bit for bit as Rust computes them.
const CV_ZERO: vec2<u32> = vec2<u32>(0u, 0u);
const CV_HALF: vec2<u32> = vec2<u32>(0u, 0x3fe00000u);
const CV_3_4: vec2<u32> = vec2<u32>(0u, 0x3fe80000u);
const CV_ONE: vec2<u32> = vec2<u32>(0u, 0x3ff00000u);
const CV_TWO: vec2<u32> = vec2<u32>(0u, 0x40000000u);
const CV_THREE: vec2<u32> = vec2<u32>(0u, 0x40080000u);
const CV_SIX: vec2<u32> = vec2<u32>(0u, 0x40180000u);
const CV_INF: vec2<u32> = vec2<u32>(0u, 0x7ff00000u);
// 3u, 4u, 64u, 128u for the unit roundoff u = 2^-53 (`composite::U`).
const CV_3U: vec2<u32> = vec2<u32>(0u, 0x3cb80000u);
const CV_4U: vec2<u32> = vec2<u32>(0u, 0x3cc00000u);
const CV_64U: vec2<u32> = vec2<u32>(0u, 0x3d000000u);
const CV_128U: vec2<u32> = vec2<u32>(0u, 0x3d100000u);
// 1 + 4u, 1 + 16u, 1 + 64u (exact).
const CV_ONE_4U: vec2<u32> = vec2<u32>(2u, 0x3ff00000u);
const CV_ONE_16U: vec2<u32> = vec2<u32>(8u, 0x3ff00000u);
const CV_ONE_64U: vec2<u32> = vec2<u32>(0x20u, 0x3ff00000u);
// `1.0 + 1e-9`, rounded.
const CV_ONE_NANO: vec2<u32> = vec2<u32>(0x0044b830u, 0x3ff00000u);
// `depth::JOINS`, `2.0 + 2e-5` rounded; `2e-5`.
const CV_JOINS: vec2<u32> = vec2<u32>(0x7c5ac472u, 0x4000000au);
const CV_2EM5: vec2<u32> = vec2<u32>(0x88e368f1u, 0x3ef4f8b5u);

// ---------------------------------------------------------------------------------------------
// Rows.

// Segment `s`'s row (absolute index into H_SEGMENTS).
fn cv_row(s: u32) -> u32 {
    return th(H_SEGMENTS) + s * SEG_WORDS;
}

// A segment's ends and their keys: `(a, ka, b, kb)` of `Centreline::segments`.
struct CV_Seg {
    a0: vec2<u32>,
    a1: vec2<u32>,
    ka: vec2<u32>,
    b0: vec2<u32>,
    b1: vec2<u32>,
    kb: vec2<u32>,
}

fn cv_seg(s: u32) -> CV_Seg {
    let r = cv_row(s);
    return CV_Seg(td(r), td(r + 2u), td(r + 4u), td(r + 6u), td(r + 8u), td(r + 10u));
}

// What `Centreline::rounding` gives for `extent` on a curve of `scale`:
// `128 u max(scale, extent, 1)`.
fn cv_rounding(scale: vec2<u32>, extent: vec2<u32>) -> vec2<u32> {
    return d_mul(CV_128U, d_max(d_max(scale, extent), CV_ONE));
}

// ---------------------------------------------------------------------------------------------
// One segment against one point.

// `depth::foot`: the raw parameter of `p`'s projection onto the segment's line (0 for a segment
// of no length) and the squared distance from `p` to the segment.
struct CV_Foot {
    raw: vec2<u32>,
    d2: vec2<u32>,
}

fn cv_foot(g: CV_Seg, p0: vec2<u32>, p1: vec2<u32>) -> CV_Foot {
    let dx = d_sub(g.b0, g.a0);
    let dy = d_sub(g.b1, g.a1);
    let len2 = d_add(d_mul(dx, dx), d_mul(dy, dy));
    var raw = CV_ZERO;
    if (!d_eq(len2, CV_ZERO)) {
        raw = d_div(d_add(d_mul(d_sub(p0, g.a0), dx), d_mul(d_sub(p1, g.a1), dy)), len2);
    }
    let t = d_clamp(raw, CV_ZERO, CV_ONE);
    let ex = d_sub(d_add(g.a0, d_mul(dx, t)), p0);
    let ey = d_sub(d_add(g.a1, d_mul(dy, t)), p1);
    return CV_Foot(raw, d_add(d_mul(ex, ex), d_mul(ey, ey)));
}

// `depth::key_on`'s key alone: the segment's key at `p`, `raw` its foot's parameter. The same
// operations as `cv_keyed`'s key, which adds the bound.
fn cv_key(g: CV_Seg, p0: vec2<u32>, p1: vec2<u32>, raw: vec2<u32>) -> vec2<u32> {
    let dx = d_sub(g.b0, g.a0);
    let dy = d_sub(g.b1, g.a1);
    let len2 = d_add(d_mul(dx, dx), d_mul(dy, dy));
    if (d_eq(len2, CV_ZERO) || d_eq(g.ka, g.kb)) {
        return d_min(g.ka, g.kb);
    }
    if (d_lt(raw, CV_ZERO)) {
        return g.ka;
    }
    if (d_gt(raw, CV_ONE)) {
        return g.kb;
    }
    let gr = d_div(d_sub(g.kb, g.ka), len2);
    let bx = d_mul(gr, dx);
    let by = d_mul(gr, dy);
    // `Plane::new(ka - bx a0 - by a1, bx, by).at(p)`: `a + b x + c y + 0.0`.
    let pa = d_sub(d_sub(g.ka, d_mul(bx, g.a0)), d_mul(by, g.a1));
    let at = d_add(d_add(d_add(pa, d_mul(bx, p0)), d_mul(by, p1)), CV_ZERO);
    return d_clamp(at, d_min(g.ka, g.kb), d_max(g.ka, g.kb));
}

// `depth::key_on`: the key and its bound, the ends' keys within `ends`.
struct CV_Keyed {
    key: vec2<u32>,
    err: vec2<u32>,
}

fn cv_keyed(g: CV_Seg, ends: vec2<u32>, p0: vec2<u32>, p1: vec2<u32>, raw: vec2<u32>) -> CV_Keyed {
    let dx = d_sub(g.b0, g.a0);
    let dy = d_sub(g.b1, g.a1);
    let len2 = d_add(d_mul(dx, dx), d_mul(dy, dy));
    if (d_eq(len2, CV_ZERO) || d_eq(g.ka, g.kb)) {
        return CV_Keyed(d_min(g.ka, g.kb), d_add(ends, d_abs(d_sub(g.ka, g.kb))));
    }
    if (d_lt(raw, CV_ZERO)) {
        return CV_Keyed(g.ka, ends);
    }
    if (d_gt(raw, CV_ONE)) {
        return CV_Keyed(g.kb, ends);
    }
    let gr = d_div(d_sub(g.kb, g.ka), len2);
    let bx = d_mul(gr, dx);
    let by = d_mul(gr, dy);
    let pa = d_sub(d_sub(g.ka, d_mul(bx, g.a0)), d_mul(by, g.a1));
    let along = d_div(d_hypot(d_sub(p0, g.a0), d_sub(p1, g.a1)), d_sqrt(len2));
    let slope = d_mul(d_mul(CV_4U, d_abs(d_sub(g.kb, g.ka))), d_add(CV_ONE, along));
    let terms = d_mul(CV_3U, d_add(d_add(d_abs(g.ka), d_abs(d_mul(bx, g.a0))), d_abs(d_mul(by, g.a1))));
    // `Plane::read_error(p)`: `4u (|a| + |b x| + |c y|)`.
    let rd = d_mul(CV_4U, d_add(d_add(d_abs(pa), d_abs(d_mul(bx, p0))), d_abs(d_mul(by, p1))));
    let err = d_add(d_add(d_add(ends, slope), terms), rd);
    let at = d_add(d_add(d_add(pa, d_mul(bx, p0)), d_mul(by, p1)), CV_ZERO);
    return CV_Keyed(d_clamp(at, d_min(g.ka, g.kb), d_max(g.ka, g.kb)), err);
}

// ---------------------------------------------------------------------------------------------
// The sets a pixel's reads are made among.

// `CurveDepth::near` at pixel `(x, y)` (centre `(cx, cy)`), as `CurveDepth::candidates` reads it:
// whether a segment filed under the pixel's tile has bounds holding the centre, and the least
// squared distance from the centre to one; and the tile's list, `[lo, hi)` of H_TILED. A
// segment's bounds are `Centreline::segment_bounds(margin)`, recomputed from its ends and the
// curve's margin as `CurveDepth::new` computes them.
struct CV_Near {
    has: bool,
    n2: vec2<u32>,
    lo: u32,
    hi: u32,
}

fn cv_near(cr: u32, x: u32, y: u32, cx: vec2<u32>, cy: vec2<u32>) -> CV_Near {
    let t = (y / TILE) * table[cr + 4u] + x / TILE;
    let at = th(H_TILE_STARTS) + table[cr + 6u] + t;
    let lo = table[at];
    let hi = table[at + 1u];
    let margin = td(cr + 2u);
    var has = false;
    var n2 = CV_INF;
    for (var j = lo; j < hi; j++) {
        let s = table[th(H_TILED) + j];
        let g = cv_seg(s);
        let x0 = d_sub(d_min(g.a0, g.b0), margin);
        let y0 = d_sub(d_min(g.a1, g.b1), margin);
        let x1 = d_add(d_max(g.a0, g.b0), margin);
        let y1 = d_add(d_max(g.a1, g.b1), margin);
        if (d_ge(cx, x0) && d_le(cx, x1) && d_ge(cy, y0) && d_le(cy, y1)) {
            has = true;
            n2 = d_min(n2, cv_foot(g, cx, cy).d2);
        }
    }
    return CV_Near(has, n2, lo, hi);
}

// A range streamed in ascending segment order: the pixel's tile list (`[lo, hi)` of H_TILED)
// or every segment of the curve (`[lo, hi)` of H_SEGMENTS).
struct CV_Scan {
    tiled: bool,
    lo: u32,
    hi: u32,
}

fn cv_scan_seg(sc: CV_Scan, j: u32) -> u32 {
    if (sc.tiled) {
        return table[th(H_TILED) + j];
    }
    return j;
}

// Whether segment `q` is in the range (a tile list is ascending).
fn cv_in_scan(sc: CV_Scan, q: u32) -> bool {
    if (!sc.tiled) {
        return q >= sc.lo && q < sc.hi;
    }
    var lo = sc.lo;
    var hi = sc.hi;
    while (lo < hi) {
        let mid = lo + (hi - lo) / 2u;
        let v = table[th(H_TILED) + mid];
        if (v == q) {
            return true;
        }
        if (v < q) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return false;
}

// `CurveDepth::candidates`' test for a read of body `body`: where the segments whose bounds hold
// the centre hold every one such a read may take, the pixel's tile list (an ascending superset of
// them); else every segment of the curve. Either holds every segment the core's candidates and
// cut keep for that body, whichever of `near_cut` and `candidates` made them.
fn cv_scan(cr: u32, nr: CV_Near, cx: vec2<u32>, cy: vec2<u32>, body: vec2<u32>) -> CV_Scan {
    if (nr.has) {
        let nearest = d_sqrt(nr.n2);
        let reach = d_add(d_max(d_add(nearest, CV_3_4), body), CV_HALF);
        let room = cv_rounding(td(cr + 14u), d_add(reach, d_max(cx, cy)));
        if (d_lt(d_add(reach, room), td(cr + 2u))) {
            return CV_Scan(true, nr.lo, nr.hi);
        }
    }
    return CV_Scan(false, table[cr], table[cr + 1u]);
}

// The box of pixel `(x, y)`'s reads (its sub-samples and its centre) and how far the furthest
// lies from the centre, folded as `Centreline::reach` and `Centreline::slides_among` fold them.
struct CV_Box {
    x0: vec2<u32>,
    y0: vec2<u32>,
    x1: vec2<u32>,
    y1: vec2<u32>,
    spread: vec2<u32>,
}

fn cv_box(x: u32, y: u32) -> CV_Box {
    let cx = sample_x(x, 16u);
    let cy = sample_y(y, 16u);
    var b = CV_Box(cx, cy, cx, cy, CV_ZERO);
    for (var k = 0u; k < 17u; k++) {
        let p0 = sample_x(x, k);
        let p1 = sample_y(y, k);
        b.x0 = d_min(b.x0, p0);
        b.y0 = d_min(b.y0, p1);
        b.x1 = d_max(b.x1, p0);
        b.y1 = d_max(b.y1, p1);
        b.spread = d_max(b.spread, d_hypot(d_sub(p0, cx), d_sub(p1, cy)));
    }
    return b;
}

// `Centreline::gap2`: the squared distance from the segment's own bounds to the box.
fn cv_gap2(g: CV_Seg, b: CV_Box) -> vec2<u32> {
    let gx = d_max(d_max(d_sub(d_min(g.a0, g.b0), b.x1), d_sub(b.x0, d_max(g.a0, g.b0))), CV_ZERO);
    let gy = d_max(d_max(d_sub(d_min(g.a1, g.b1), b.y1), d_sub(b.y0, d_max(g.a1, g.b1))), CV_ZERO);
    return d_add(d_mul(gx, gx), d_mul(gy, gy));
}

// `Centreline::reach`'s limit for the box `b`, `nearest2` the centre's least squared distance
// and `body` the read's body: `max(nearest + spread, body)` and its rounding.
fn cv_cut_limit(scale: vec2<u32>, nearest2: vec2<u32>, body: vec2<u32>, b: CV_Box) -> vec2<u32> {
    let reach = d_max(d_add(d_sqrt(nearest2), b.spread), body);
    var extent = d_max(reach, d_abs(b.x0));
    extent = d_max(extent, d_abs(b.y0));
    extent = d_max(extent, d_abs(b.x1));
    extent = d_max(extent, d_abs(b.y1));
    return d_add(reach, cv_rounding(scale, extent));
}

// A set of segments: those of `scan` whose bounds lie within `cut2` (where `cut`) and within
// `slide2` (where `slide`) of the box, squared, each as the core's `retain` tests it.
struct CV_Set {
    scan: CV_Scan,
    cut: bool,
    cut2: vec2<u32>,
    slide: bool,
    slide2: vec2<u32>,
}

// Every segment of the curve at `cr`, unfiltered (the core's empty candidate list).
fn cv_every(cr: u32) -> CV_Set {
    return CV_Set(CV_Scan(false, table[cr], table[cr + 1u]), false, CV_ZERO, false, CV_ZERO);
}

// Whether a segment of the set's range passes its filters.
fn cv_kept(ks: CV_Set, b: CV_Box, g: CV_Seg) -> bool {
    if (!ks.cut && !ks.slide) {
        return true;
    }
    let gap = cv_gap2(g, b);
    if (ks.cut && !d_le(gap, ks.cut2)) {
        return false;
    }
    if (ks.slide && !d_le(gap, ks.slide2)) {
        return false;
    }
    return true;
}

// Whether segment `q` is in the set.
fn cv_member(ks: CV_Set, b: CV_Box, q: u32) -> bool {
    return cv_in_scan(ks.scan, q) && cv_kept(ks, b, cv_seg(q));
}

// The least squared distance from `(cx, cy)` to a segment of the set (`fold(INF, f64::min)`),
// and how many it holds.
struct CV_Least {
    d2: vec2<u32>,
    count: u32,
}

fn cv_least(ks: CV_Set, b: CV_Box, cx: vec2<u32>, cy: vec2<u32>) -> CV_Least {
    var least = CV_Least(CV_INF, 0u);
    for (var j = ks.scan.lo; j < ks.scan.hi; j++) {
        let g = cv_seg(cv_scan_seg(ks.scan, j));
        if (!cv_kept(ks, b, g)) {
            continue;
        }
        least.d2 = d_min(least.d2, cv_foot(g, cx, cy).d2);
        least.count += 1u;
    }
    return least;
}

// Whether the set holds any segment.
fn cv_any(ks: CV_Set, b: CV_Box) -> bool {
    for (var j = ks.scan.lo; j < ks.scan.hi; j++) {
        if (cv_kept(ks, b, cv_seg(cv_scan_seg(ks.scan, j)))) {
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------------------------
// The read: `point_depths`.

struct CurveRead {
    // keys_among's bound: the largest of the 17 reads' bounds.
    err: vec2<u32>,
    // Per read point (0..15 the sub-samples, 16 the centre): the segment (absolute index into
    // H_SEGMENTS rows) whose `key_on` at that point gives `key_under`'s key there: the front-most
    // (least key) of the segments holding the point, else the first nearest.
    seg: array<u32, 17>,
}

// `point_depths` of curve layer `layer` (its index among the frame's layers) at pixel (x, y):
// `Paths::point_depths` for `LayerDepth::Curve`, `Centreline::keys_among` over
// `Centreline::key_under` / `find` at each read point, recording the segment each read keys on
// instead of its key (`curve_key` gives the key). Where the core reads among the candidates
// `near_cut`, or `candidates` and `cut`, keep, this reads among the pixel's tile list where the
// core's `candidates` test answers from the tile, else among every segment: an ascending set
// holding every segment that holds a point and each point's first nearest, so every point's front
// key and bound fold over the same segments in the same order and its first nearest is the same
// (see the file's head). A plane's layer reads nothing (err 0, every segment NONE).
fn curve_read(layer: u32, x: u32, y: u32) -> CurveRead {
    var res: CurveRead;
    res.err = CV_ZERO;
    for (var k = 0u; k < 17u; k++) {
        res.seg[k] = NONE;
    }
    let lx = th(H_LX) + layer * LX_WORDS;
    let c = table[lx];
    if (c == NONE) {
        return res;
    }
    let cr = th(H_CURVES) + c * CURVE_WORDS;
    let body = td(lx + 2u);
    let body2 = d_mul(body, body);
    let cx = sample_x(x, 16u);
    let cy = sample_y(y, 16u);
    let sc = cv_scan(cr, cv_near(cr, x, y, cx, cy), cx, cy, body);
    // `keys_among`: one bound for every point, the largest of theirs.
    var err = CV_ZERO;
    for (var k = 0u; k < 17u; k++) {
        let p0 = sample_x(x, k);
        let p1 = sample_y(y, k);
        // `find`: the front-most key among the holders with their largest bound; the first
        // nearest's distance, segment and foot.
        var front = false;
        var front_key = CV_ZERO;
        var front_err = CV_ZERO;
        var front_seg = NONE;
        var near = false;
        var near_d2 = CV_ZERO;
        var near_seg = NONE;
        var near_raw = CV_ZERO;
        // A step past the range keys the nearest where no segment holds the point (`key_under`):
        // one call of `cv_keyed` serves both.
        for (var j = sc.lo; j <= sc.hi; j++) {
            var s = near_seg;
            var raw = near_raw;
            var holds = true;
            if (j < sc.hi) {
                s = cv_scan_seg(sc, j);
                let f = cv_foot(cv_seg(s), p0, p1);
                raw = f.raw;
                holds = d_le(CV_ZERO, f.raw) && d_le(f.raw, CV_ONE) && d_le(f.d2, body2);
                if (!near || d_lt(f.d2, near_d2)) {
                    near = true;
                    near_d2 = f.d2;
                    near_seg = s;
                    near_raw = f.raw;
                }
            } else if (front || !near) {
                break;
            }
            if (holds) {
                let ke = cv_keyed(cv_seg(s), td(cv_row(s) + 12u), p0, p1, raw);
                if (j == sc.hi) {
                    // `key_under`: no holder, the nearest segment keyed at its foot.
                    res.seg[k] = near_seg;
                    err = d_max(err, ke.err);
                } else if (!front) {
                    front = true;
                    front_key = ke.key;
                    front_err = ke.err;
                    front_seg = s;
                } else {
                    // `f.min(key)`: the segment whose key the fold keeps.
                    let m = d_min(front_key, ke.key);
                    if (all(m == ke.key)) {
                        front_seg = s;
                    }
                    front_key = m;
                    front_err = d_max(front_err, ke.err);
                }
            }
        }
        if (front) {
            res.seg[k] = front_seg;
            err = d_max(err, front_err);
        }
    }
    res.err = err;
    return res;
}

// `key_on(...)`'s key (not its bound) of segment `seg` at read point `k` of pixel (x, y), as
// `Centreline::find` / `key_under` compute it there, its foot's raw parameter included
// (`depth::foot`, then `depth::key_on`). NONE reads 0.
fn curve_key(seg: u32, x: u32, y: u32, k: u32) -> vec2<u32> {
    if (seg == NONE) {
        return CV_ZERO;
    }
    let p0 = sample_x(x, k);
    let p1 = sample_y(y, k);
    let g = cv_seg(seg);
    return cv_key(g, p0, p1, cv_foot(g, p0, p1).raw);
}

// ---------------------------------------------------------------------------------------------
// The slide: `own_at`.

// What a curve layer's slide reads: its curve's row, the curve's scale, the layer's body, shift
// and own share, the curve's `slack_bound(shift)`, and whether it is a stroke on its own fill.
struct CV_Ctx {
    cr: u32,
    scale: vec2<u32>,
    body: vec2<u32>,
    shift: vec2<u32>,
    share: vec2<u32>,
    bound: vec2<u32>,
    fill: bool,
}

// `Centreline::slack_bound`. The splits are ordered by `total_cmp`; `partition_point` runs as
// Rust's `binary_search_by` runs (the same answer as any search on a partitioned list).
fn cv_slack_bound(cr: u32, shift: vec2<u32>) -> vec2<u32> {
    if (table[cr + 8u] == table[cr + 9u]) {
        return CV_ZERO;
    }
    let lo = table[cr + 10u];
    let n = table[cr + 11u] - lo;
    let lim = d_mul(CV_JOINS, shift);
    var k = 0u;
    if (n > 0u) {
        var size = n;
        var base = 0u;
        while (size > 1u) {
            let half = size / 2u;
            let mid = base + half;
            if (d_le(td(th(H_SPLITS) + (lo + mid) * SPLIT_WORDS), lim)) {
                base = mid;
            }
            size -= half;
        }
        k = base + select(0u, 1u, d_le(td(th(H_SPLITS) + (lo + base) * SPLIT_WORDS), lim));
    }
    var split = CV_ZERO;
    if (k > 0u) {
        split = d_add(td(th(H_SPLITS) + (lo + k - 1u) * SPLIT_WORDS + 2u), d_mul(CV_2EM5, shift));
    }
    return d_max(td(cr + 12u), split);
}

// `Centreline::slack` of segment `s`: how far past the shift its start may move, its key past its
// share, and whether its ends move apart on their own. The joints are ordered by segment, one at
// most per segment; the search runs as Rust's `binary_search_by_key`.
struct CV_Slack {
    slack: vec2<u32>,
    key: vec2<u32>,
    whole: bool,
}

fn cv_slack(cx: CV_Ctx, s: u32) -> CV_Slack {
    let none = CV_Slack(CV_ZERO, CV_ZERO, false);
    let lo = table[cx.cr + 8u];
    let n = table[cx.cr + 9u] - lo;
    if (n == 0u) {
        return none;
    }
    var size = n;
    var base = 0u;
    while (size > 1u) {
        let half = size / 2u;
        let mid = base + half;
        if (!(table[th(H_JOINTS) + (lo + mid) * JOINT_WORDS] > s)) {
            base = mid;
        }
        size -= half;
    }
    let row = th(H_JOINTS) + (lo + base) * JOINT_WORDS;
    if (table[row] != s) {
        return none;
    }
    let gap = td(row + 1u);
    let tol = td(row + 3u);
    let key = d_mul(d_add(CV_ONE, cx.share), td(row + 5u));
    if (table[row + 7u] == 0u) {
        return CV_Slack(gap, key, true);
    }
    if (d_le(d_sub(gap, tol), d_mul(CV_JOINS, cx.shift))) {
        return CV_Slack(d_min(gap, d_add(tol, d_mul(CV_2EM5, cx.shift))), key, true);
    }
    return none;
}

// `Centreline::step` of segment `s`: how far a step of its cubic's piece count may move a read.
fn cv_step(cx: CV_Ctx, s: u32) -> vec2<u32> {
    let c = table[cv_row(s) + 18u];
    if (c == NONE) {
        return CV_ZERO;
    }
    let f = th(H_CUBICS) + c * CUBIC_WORDS;
    let clen = td(f);
    let fstep = td(f + 2u);
    let room = cv_rounding(cx.scale, clen);
    let window = d_add(d_mul(d_mul(CV_SIX, cx.shift), CV_ONE_NANO), room);
    if (d_is_nan(fstep) || d_gt(fstep, window)) {
        return CV_ZERO;
    }
    let kmax = td(f + 18u);
    let span = td(f + 22u);
    let keys = d_mul(d_mul(cx.share, d_add(CV_ONE, cx.share)), kmax);
    let lean = d_mul(CV_TWO, cx.shift);
    let rounding = d_mul(CV_64U, d_add(kmax, span));
    let v = td(f + 4u);
    if (d_le(v, d_add(d_mul(CV_TWO, lean), room))) {
        return d_mul(d_add(d_add(span, d_mul(CV_TWO, keys)), rounding), CV_ONE_16U);
    }
    let a = td(f + 6u);
    let short = d_sub(v, lean);
    let du = d_add(
        d_div(d_add(d_mul(lean, d_add(v, a)), d_mul(lean, lean)), d_mul(short, short)),
        d_div(
            d_mul(d_mul(d_mul(a, v), d_add(d_mul(CV_TWO, v), lean)), lean),
            d_mul(d_mul(d_mul(v, v), short), short),
        ),
    );
    let most_along = d_max(d_abs(td(f + 10u)), d_abs(td(f + 12u)));
    let wide = d_add(most_along, du);
    let lateral = td(f + 8u);
    let turned = d_add(d_mul(d_mul(cx.shift, d_add(CV_TWO, d_mul(CV_TWO, wide))), CV_ONE_NANO), room);
    if (d_gt(lateral, turned)) {
        return CV_ZERO;
    }
    let kends = td(f + 20u);
    let eps = d_mul(
        CV_128U,
        d_add(kmax, d_mul(d_mul(kends, d_add(CV_ONE, most_along)), d_add(CV_ONE, d_div(cx.scale, v)))),
    );
    let band0 = d_sub(td(f + 16u), td(f + 14u));
    if (d_lt(span, kmax) && d_le(band0, eps)) {
        return d_mul(
            d_add(d_mul(d_max(d_add(CV_ONE, cx.share), CV_TWO), d_add(band0, eps)), rounding),
            CV_ONE_16U,
        );
    }
    let band = d_add(band0, d_mul(CV_TWO, d_add(d_mul(d_mul(CV_TWO, keys), d_add(CV_ONE, wide)), d_mul(kends, du))));
    let adj = td(f + 24u);
    let slope = td(f + 26u);
    var adjacent = CV_INF;
    if (d_lt(window, CV_ONE) && d_is_finite(adj) && d_is_finite(slope)) {
        adjacent = d_add(adj, d_mul(CV_TWO, d_add(keys, d_mul(d_mul(slope, cx.shift), CV_ONE_NANO))));
    }
    return d_mul(d_add(d_min(band, adjacent), rounding), CV_ONE_16U);
}

// `slide_under`'s `read_of` past the foot and key: how far the move may take segment `s`'s foot
// parameter at `p` (`dt`) and, `want`ing it, its key (`moves`); `room` the read's rounding.
struct CV_Motion {
    dt: vec2<u32>,
    moves: vec2<u32>,
}

fn cv_motion(
    cx: CV_Ctx,
    s: u32,
    g: CV_Seg,
    p0: vec2<u32>,
    p1: vec2<u32>,
    raw: vec2<u32>,
    room: vec2<u32>,
    want: bool,
) -> CV_Motion {
    let len = d_hypot(d_sub(g.b0, g.a0), d_sub(g.b1, g.a1));
    let sl = cv_slack(cx, s);
    let moved = d_add(cx.shift, sl.slack);
    var turn: vec2<u32>;
    if (sl.whole) {
        turn = d_add(d_mul(CV_TWO, cx.shift), sl.slack);
    } else {
        turn = d_mul(cx.shift, td(cv_row(s) + 14u));
    }
    let spread = d_abs(d_sub(g.kb, g.ka));
    var stepped = CV_ZERO;
    if (want) {
        stepped = cv_step(cx, s);
    }
    let grow = d_add(CV_ONE, cx.share);
    if (d_gt(len, turn)) {
        let perp = d_sub(d_mul(d_sub(p0, g.a0), d_sub(g.b1, g.a1)), d_mul(d_sub(p1, g.a1), d_sub(g.b0, g.a0)));
        let q = d_div(d_abs(perp), len);
        let along = d_mul(d_mul(d_add(d_abs(d_sub(CV_ONE, raw)), d_abs(raw)), moved), len);
        let short = d_sub(len, turn);
        let dt = d_add(
            d_div(d_add(along, d_mul(d_add(d_add(q, moved), d_mul(d_abs(raw), turn)), turn)), d_mul(short, short)),
            d_div(room, len),
        );
        var moves = CV_ZERO;
        if (want) {
            let past = d_max(d_max(d_neg(raw), d_sub(raw, CV_ONE)), CV_ZERO);
            moves = d_add(
                d_add(d_mul(d_mul(grow, spread), d_clamp(d_sub(dt, past), CV_ZERO, CV_ONE)), sl.key),
                stepped,
            );
        }
        return CV_Motion(dt, moves);
    }
    var moves = CV_ZERO;
    if (want) {
        let most = d_max(d_abs(g.ka), d_abs(g.kb));
        moves = d_add(d_add(d_add(d_mul(grow, spread), d_mul(cx.share, most)), sl.key), stepped);
    }
    return CV_Motion(CV_INF, moves);
}

// What `slide_under` returns: the most the read may move and its magnitude.
struct CV_Slide {
    most: vec2<u32>,
    least: vec2<u32>,
}

// `Centreline::slide_under` at `p` among the set. The core builds every read of the set, then
// folds them; this streams over the set twice (the nearest, the read, the sure and the fill's
// reads first, then the folds that need them), each fold over the same reads in the same order.
// A read's dt, moves and partners are made only where a test of its own needs them (the same
// tests, evaluated in another order, are the same). Both passes, and `beside`'s partners, take
// their motion from one call (`cv_motion`): the shader compiler copies a function's arithmetic
// into each place it is called.
fn cv_slide_under(cx: CV_Ctx, ks: CV_Set, b: CV_Box, p0: vec2<u32>, p1: vec2<u32>) -> CV_Slide {
    let room = cv_rounding(cx.scale, d_max(d_abs(p0), d_abs(p1)));
    let reach = d_add(d_add(cx.shift, cx.bound), room);
    let body2 = d_mul(cx.body, cx.body);
    var near = false;
    var near_d2 = CV_ZERO;
    var near_seg = NONE;
    var near_key = CV_ZERO;
    var holds = false;
    var rd = CV_ZERO;
    var sure = false;
    var sure_key = CV_ZERO;
    var on = false;
    var filled = CV_ZERO;
    var near_lim = CV_ZERO;
    var may_lim = CV_ZERO;
    var low = CV_ZERO;
    var high = CV_ZERO;
    var most = CV_ZERO;
    var flo = CV_ZERO;
    var fill_most = CV_ZERO;
    for (var sweep = 0u; sweep < 2u; sweep++) {
        if (sweep == 1u) {
            if (!near) {
                return CV_Slide(CV_ZERO, CV_INF);
            }
            if (!holds) {
                rd = near_key;
            }
            if (!on) {
                filled = near_key;
            }
            near_lim = d_add(d_sqrt(near_d2), d_mul(CV_TWO, reach));
            may_lim = d_add(cx.body, reach);
            low = rd;
            high = rd;
            flo = filled;
        }
        for (var j = ks.scan.lo; j < ks.scan.hi; j++) {
            let s = cv_scan_seg(ks.scan, j);
            let g = cv_seg(s);
            if (!cv_kept(ks, b, g)) {
                continue;
            }
            let f = cv_foot(g, p0, p1);
            let d = d_sqrt(f.d2);
            // `may` needs `d <= body + reach`; `near` and the fill's set `d <= nearest + 2 reach`.
            let within = d_le(d, may_lim);
            let close = d_le(d, near_lim);
            if (sweep == 1u && !within && !close) {
                continue;
            }
            let key = cv_key(g, p0, p1, f.raw);
            // The first pass reads a motion where the read is sure to hold the segment; the
            // second reads every one, then, for the fill's test, `beside`: the segment lies more
            // than its `dt` past an end that its run's previous or next segment, a member of the
            // set, shares while that one's foot is not past it.
            let sure_test = sweep == 0u && d_le(d_add(d, reach), cx.body);
            let fill_test = sweep == 1u && cx.fill && close && s != near_seg;
            var m = CV_Motion(CV_ZERO, CV_ZERO);
            var beside = false;
            for (var t = 0u; t < 3u; t++) {
                var q = s;
                var gq = g;
                var raw = f.raw;
                if (t == 0u) {
                    if (sweep == 0u && !sure_test) {
                        break;
                    }
                } else {
                    if (!fill_test || beside) {
                        break;
                    }
                    var past: bool;
                    if (t == 1u) {
                        past = d_lt(f.raw, d_neg(m.dt));
                    } else {
                        past = d_gt(f.raw, d_add(CV_ONE, m.dt));
                    }
                    if (!past) {
                        continue;
                    }
                    q = table[cv_row(s) + 15u + t];
                    if (q == NONE || !cv_member(ks, b, q)) {
                        continue;
                    }
                    gq = cv_seg(q);
                    raw = cv_foot(gq, p0, p1).raw;
                }
                let mm = cv_motion(cx, q, gq, p0, p1, raw, room, sweep == 1u && t == 0u);
                if (t == 0u) {
                    m = mm;
                } else if (t == 1u) {
                    beside = d_le(raw, d_add(CV_ONE, mm.dt));
                } else {
                    beside = d_ge(raw, d_neg(mm.dt));
                }
            }
            if (sweep == 0u) {
                let inside = d_le(CV_ZERO, f.raw) && d_le(f.raw, CV_ONE);
                if (inside && d_le(f.d2, body2)) {
                    rd = select(key, d_min(rd, key), holds);
                    holds = true;
                }
                if (sure_test && d_ge(f.raw, m.dt) && d_le(f.raw, d_sub(CV_ONE, m.dt))) {
                    sure_key = select(key, d_min(sure_key, key), sure);
                    sure = true;
                }
                if (inside && d_le(f.d2, CV_ZERO)) {
                    filled = select(key, d_min(filled, key), on);
                    on = true;
                }
                if (!near || d_lt(f.d2, near_d2)) {
                    near = true;
                    near_d2 = f.d2;
                    near_seg = s;
                    near_key = key;
                }
                continue;
            }
            let may = d_ge(f.raw, d_neg(m.dt)) && d_le(f.raw, d_add(CV_ONE, m.dt)) && within;
            if (may || (!sure && close)) {
                most = d_max(most, m.moves);
                low = d_min(low, key);
                if (!sure) {
                    high = d_max(high, key);
                }
            }
            if (cx.fill && close && (s == near_seg || !beside)) {
                flo = d_min(flo, key);
                fill_most = d_max(fill_most, m.moves);
            }
        }
    }
    if (sure) {
        high = d_max(high, sure_key);
    }
    let grow = d_add(CV_ONE, cx.share);
    if (!cx.fill) {
        let jump = d_max(d_sub(rd, low), d_sub(high, rd));
        return CV_Slide(d_mul(d_add(d_mul(grow, jump), most), CV_ONE_64U), d_abs(rd));
    }
    let resolved = d_min(rd, filled);
    let jump = d_max(d_sub(rd, d_min(low, flo)), d_sub(high, resolved));
    return CV_Slide(
        d_mul(d_add(d_mul(grow, jump), d_max(most, fill_most)), CV_ONE_64U),
        d_min(d_abs(rd), d_abs(resolved)),
    );
}

// `own_at(layer, x, y)` for any path layer (returns the layer's own share unchanged where the
// core does): `Paths::own_at`, then `Centreline::slides_among` over `slide_under` at the pixel's
// 17 reads.
//
// The core's `among(wide)` keeps the candidates `near_cut`, or `candidates` and `cut`, keep for a
// body `wide`: those, of a list holding every segment within the cut's limit of the reads' box,
// whose bounds lie within it, the limit (`Centreline::reach`) taken from the centre's nearest
// segment, which the list holds. Here that set is the same filter over a range holding that list
// (the tile list where the core's `candidates` test answers from the tile, else every segment),
// the centre's nearest found over that range. `slides_among` then filters it by its own limit, and
// `slide_under` reads among what is left, each as the core does, an empty set standing for every
// segment as the core's empty list does.
fn curve_own(layer: u32, x: u32, y: u32) -> vec2<u32> {
    let lx = th(H_LX) + layer * LX_WORDS;
    let own = td(lx + 4u);
    let c = table[lx];
    if (c == NONE) {
        return own;
    }
    if (!(d_le(CV_ZERO, own) && d_lt(own, CV_INF))) {
        return own;
    }
    let cr = th(H_CURVES) + c * CURVE_WORDS;
    let scale = td(cr + 14u);
    let body = td(lx + 2u);
    let shift = td(lx + 6u);
    let ctx = CV_Ctx(cr, scale, body, shift, own, cv_slack_bound(cr, shift), (table[lx + 1u] & 1u) != 0u);
    let cx = sample_x(x, 16u);
    let cy = sample_y(y, 16u);
    let b = cv_box(x, y);
    let room = cv_rounding(scale, d_add(d_add(d_max(cx, cy), body), CV_TWO));
    let reach = d_add(d_add(shift, ctx.bound), room);
    let wide1 = d_add(body, d_mul(CV_TWO, reach));
    let nr = cv_near(cr, x, y, cx, cy);
    // The cut's nearest: the centre's nearest segment, in every range used here (step 0). Then
    // `among(body + 2 reach)`'s nearest (1), `among(wide)`'s where that is wider (2), and for
    // `slides_among`, its candidates, every segment where none, and their nearest (3). One call
    // of `cv_least` reads each step's set.
    let scan1 = cv_scan(cr, nr, cx, cy, wide1);
    var ks = CV_Set(scan1, false, CV_ZERO, false, CV_ZERO);
    var nearest2 = CV_ZERO;
    var least = CV_Least(CV_INF, 0u);
    for (var step = 0u; step < 4u; step++) {
        least = cv_least(ks, b, cx, cy);
        if (step == 0u) {
            nearest2 = least.d2;
            let limit1 = cv_cut_limit(scale, nearest2, wide1, b);
            ks = CV_Set(scan1, true, d_mul(limit1, limit1), false, CV_ZERO);
            continue;
        }
        if (step == 1u) {
            let wide = d_add(d_add(d_sqrt(least.d2), CV_3_4), d_mul(CV_THREE, reach));
            if (d_gt(wide, wide1)) {
                let limit2 = cv_cut_limit(scale, nearest2, wide, b);
                ks = CV_Set(cv_scan(cr, nr, cx, cy, wide), true, d_mul(limit2, limit2), false, CV_ZERO);
                continue;
            }
            step = 2u;
        }
        if (step == 2u && least.count == 0u) {
            ks = cv_every(cr);
            continue;
        }
        break;
    }
    var extent = d_max(d_add(body, b.spread), d_abs(b.x0));
    extent = d_max(extent, d_abs(b.y0));
    extent = d_max(extent, d_abs(b.x1));
    extent = d_max(extent, d_abs(b.y1));
    let room_sl = cv_rounding(scale, extent);
    let reach_sl = d_add(d_add(shift, ctx.bound), room_sl);
    let limit = d_add(
        d_max(d_add(body, reach_sl), d_add(d_add(d_sqrt(least.d2), b.spread), d_mul(CV_TWO, reach_sl))),
        room_sl,
    );
    ks.slide = true;
    ks.slide2 = d_mul(limit, limit);
    if (!cv_any(ks, b)) {
        ks = cv_every(cr);
    }
    var most = CV_ZERO;
    var least_k = CV_INF;
    for (var k = 0u; k < 17u; k++) {
        let r = cv_slide_under(ctx, ks, b, sample_x(x, k), sample_y(y, k));
        most = d_max(most, r.most);
        least_k = d_min(least_k, r.least);
    }
    if (d_gt(least_k, CV_ZERO)) {
        return d_add(own, d_mul(d_div(most, least_k), CV_ONE_4U));
    }
    return CV_INF;
}
