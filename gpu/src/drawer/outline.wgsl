// A sloped fill's depth at its fringe (`path::fringe_depths`, `path::Layer::nearest_on_outline`)
// and the near-parallel test of two flat records (`depth::near_parallel`, as `depth::tested`
// calls it), in the core's 64-bit arithmetic (`f64.wgsl`), from the resolve's table.

// The core's unit roundoff and the constants these read, as 64-bit floats.
const D_ZERO: vec2<u32> = vec2<u32>(0u, 0u);
const D_ONE: vec2<u32> = vec2<u32>(0u, 0x3ff00000u);
const D_TWO: vec2<u32> = vec2<u32>(0u, 0x40000000u);
const D_INF: vec2<u32> = vec2<u32>(0u, 0x7ff00000u);
const D_NEG_INF: vec2<u32> = vec2<u32>(0u, 0xfff00000u);
// 4u (`Plane::read_error`), 8u, 16u, 32u, 40u; 1 + 8u, 1 + 16u, 1 - 2u.
const D_4U: vec2<u32> = vec2<u32>(0u, 0x3cc00000u);
const D_16U: vec2<u32> = vec2<u32>(0u, 0x3ce00000u);
const D_32U: vec2<u32> = vec2<u32>(0u, 0x3cf00000u);
const D_40U: vec2<u32> = vec2<u32>(0u, 0x3cf40000u);
const D_ONE_8U: vec2<u32> = vec2<u32>(4u, 0x3ff00000u);
const D_ONE_16U: vec2<u32> = vec2<u32>(8u, 0x3ff00000u);
const D_ONE_M2U: vec2<u32> = vec2<u32>(0xfffffffeu, 0x3fefffffu);

// An outline segment's code: an edge's index into H_EDGES, or FLAT_CODE | a flat's index into
// H_FLATS.
const FLAT_CODE: u32 = 0x80000000u;

struct D2 {
    x: vec2<u32>,
    y: vec2<u32>,
}

// `Plane::at`: `a + b x + c y`, `-0.0` read as `0.0`.
fn plane_at(a: vec2<u32>, b: vec2<u32>, c: vec2<u32>, x: vec2<u32>, y: vec2<u32>) -> vec2<u32> {
    return d_add(d_add(d_add(a, d_mul(b, x)), d_mul(c, y)), D_ZERO);
}

// `Plane::read_error`: `4u (|a| + |b x| + |c y|)`.
fn read_error(a: vec2<u32>, b: vec2<u32>, c: vec2<u32>, x: vec2<u32>, y: vec2<u32>) -> vec2<u32> {
    return d_mul(D_4U, d_add(d_add(d_abs(a), d_abs(d_mul(b, x))), d_abs(d_mul(c, y))));
}

fn seg_a(code: u32) -> D2 {
    if ((code & FLAT_CODE) != 0u) {
        let w = th(H_FLATS) + (code & ~FLAT_CODE) * FLAT_WORDS;
        return D2(td(w + 2u), td(w));
    }
    let w = th(H_EDGES) + code * EDGE64_WORDS;
    return D2(td(w), td(w + 2u));
}

fn seg_b(code: u32) -> D2 {
    if ((code & FLAT_CODE) != 0u) {
        let w = th(H_FLATS) + (code & ~FLAT_CODE) * FLAT_WORDS;
        return D2(td(w + 4u), td(w));
    }
    let w = th(H_EDGES) + code * EDGE64_WORDS;
    return D2(td(w + 4u), td(w + 6u));
}

// The point of segment `code` nearest `p`, as `nearest_on_outline`'s `segment` makes it: its
// parameter along the segment clamped to its ends.
fn outline_point(code: u32, p: D2) -> D2 {
    let a = seg_a(code);
    let b = seg_b(code);
    let dx = d_sub(b.x, a.x);
    let dy = d_sub(b.y, a.y);
    let length = d_add(d_mul(dx, dx), d_mul(dy, dy));
    var t = D_ZERO;
    if (d_gt(length, D_ZERO)) {
        t = d_clamp(d_div(d_add(d_mul(d_sub(p.x, a.x), dx), d_mul(d_sub(p.y, a.y), dy)), length),
            D_ZERO, D_ONE);
    }
    return D2(d_add(a.x, d_mul(t, dx)), d_add(a.y, d_mul(t, dy)));
}

struct Nearest {
    code: u32,
    d2: vec2<u32>,
    reach: vec2<u32>,
}

// One segment of `nearest_on_outline`: skipped where its box lies beyond the nearest distance so
// far, else kept where strictly nearer.
fn outline_try(best: Nearest, code: u32, p: D2) -> Nearest {
    let a = seg_a(code);
    let b = seg_b(code);
    let reach = best.reach;
    if (d_lt(d_max(a.y, b.y), d_sub(p.y, reach)) || d_gt(d_min(a.y, b.y), d_add(p.y, reach))
        || d_lt(d_max(a.x, b.x), d_sub(p.x, reach)) || d_gt(d_min(a.x, b.x), d_add(p.x, reach))) {
        return best;
    }
    let q = outline_point(code, p);
    let ex = d_sub(q.x, p.x);
    let ey = d_sub(q.y, p.y);
    let d2 = d_add(d_mul(ex, ex), d_mul(ey, ey));
    if (d_lt(d2, best.d2)) {
        return Nearest(code, d2, d_sqrt(d2));
    }
    return best;
}

// `path::Layer::nearest_on_outline`: the segment of layer `lx`'s outline nearest `p`, a point
// of pixel row `y`, among its edges overlapping tile rows from `y - 2` to `y + 2`
// (`Layer::band_candidates`) and then its flats, in that order; NONE where none is there (the
// core reads `p` itself).
fn nearest_on_outline(lx: u32, p: D2, y: u32) -> u32 {
    var best = Nearest(NONE, D_INF, D_INF);
    let band0 = table[lx + 12u];
    let b_first = table[lx + 13u];
    let b_end = table[lx + 14u];
    let lo = select(0u, y - 2u, y >= 2u) / TILE;
    let hi = (y + 2u) / TILE;
    for (var band = lo; band <= hi; band++) {
        if (band < band0 || band - band0 >= b_end - b_first) {
            continue;
        }
        let row = th(H_BANDS) + (b_first + band - band0) * 2u;
        for (var e = table[row]; e < table[row + 1u]; e++) {
            best = outline_try(best, table[th(H_BAND_EDGES) + e], p);
        }
    }
    for (var f = table[lx + 10u]; f < table[lx + 11u]; f++) {
        best = outline_try(best, FLAT_CODE | f, p);
    }
    return best.code;
}

// `depth::near_parallel(low, high)` of the flat records of registry handles `low` <= `high`
// (`depth::tested` runs it with the lower handle first): whether the snapped input cannot tell
// their own planes apart in orientation.
fn np_normal(h: u32) -> array<vec2<u32>, 3> {
    let r = th(H_REGISTRY) + h * REG_WORDS;
    return array<vec2<u32>, 3>(td(r), td(r + 2u), td(r + 4u));
}

fn np_cross(u: array<vec2<u32>, 3>, v: array<vec2<u32>, 3>) -> array<vec2<u32>, 3> {
    return array<vec2<u32>, 3>(
        d_sub(d_mul(u[1], v[2]), d_mul(u[2], v[1])),
        d_sub(d_mul(u[2], v[0]), d_mul(u[0], v[2])),
        d_sub(d_mul(u[0], v[1]), d_mul(u[1], v[0])));
}

fn np_dot(u: array<vec2<u32>, 3>, v: array<vec2<u32>, 3>) -> vec2<u32> {
    return d_add(d_add(d_mul(u[0], v[0]), d_mul(u[1], v[1])), d_mul(u[2], v[2]));
}

fn np_point(i: u32) -> array<vec2<u32>, 3> {
    let w = th(H_REG_POINTS) + i * REG_POINT_WORDS;
    return array<vec2<u32>, 3>(td(w), td(w + 2u), td(w + 4u));
}

// `near_parallel`'s `turn` of record `h`, rounded down: `2 tau / span (1 - 2u)`.
fn np_turn(h: u32, axis: array<vec2<u32>, 3>, s: vec2<u32>, off_axis: vec2<u32>) -> vec2<u32> {
    let r = th(H_REGISTRY) + h * REG_WORDS;
    let across = np_cross(np_normal(h), axis);
    let p0 = table[r + 8u];
    let p1 = table[r + 9u];
    let first = np_point(p0);
    var lo = D_INF;
    var hi = D_NEG_INF;
    var far = D_ZERO;
    for (var i = p0; i < p1; i++) {
        let p = np_point(i);
        let q = array<vec2<u32>, 3>(d_sub(p[0], first[0]), d_sub(p[1], first[1]), d_sub(p[2], first[2]));
        let t = np_dot(q, across);
        lo = d_min(lo, t);
        hi = d_max(hi, t);
        far = d_max(far, d_sqrt(np_dot(q, q)));
    }
    var extent = d_mul(D_TWO, far);
    if (d_gt(s, D_ZERO)) {
        extent = d_sub(hi, lo);
    }
    var read = D_INF;
    if (d_le(off_axis, D_ONE)) {
        read = d_add(extent, d_mul(d_mul(D_TWO, far), d_add(off_axis, D_16U)));
    }
    let span = d_mul(d_min(read, d_mul(D_TWO, far)), D_ONE_8U);
    let twice = d_mul(D_TWO, td(r + 6u));
    return d_mul(d_div(twice, span), D_ONE_M2U);
}

fn near_parallel_records(low: u32, high: u32) -> bool {
    let na = np_normal(low);
    let nb = np_normal(high);
    let c = np_cross(na, nb);
    let s = d_sqrt(np_dot(c, c));
    let dihedral = d_atan2(s, d_abs(np_dot(na, nb)));
    let high_dihedral = d_add(d_mul(dihedral, D_ONE_16U), D_16U);
    var off_axis = D_INF;
    if (d_ge(s, D_32U)) {
        off_axis = d_add(d_div(D_40U, s), D_16U);
    }
    let axis = array<vec2<u32>, 3>(d_div(c[0], s), d_div(c[1], s), d_div(c[2], s));
    var turns: array<vec2<u32>, 2>;
    for (var t = 0u; t < 2u; t++) {
        turns[t] = np_turn(select(low, high, t == 1u), axis, s, off_axis);
    }
    return d_le(high_dihedral, d_mul(d_add(turns[0], turns[1]), D_ONE_M2U));
}

// `scanline::mask` at pixel (x, y), in the core's arithmetic: each order point's nonzero winding of
// the layer's edges listed for its tile row (`Layer::candidates`), a ray to the left, half-open in
// y (`e.y0 <= py < e.y1` and `e.x_at(py) < px`). The read `x_at` (`x0 + (py - y0) (x1 - x0) /
// (y1 - y0)`) lies within 8u (|x0| + |x1|) of the span [min(x0, x1), max(x0, x1)] (u = 2^-53: five
// roundings in the term, which the exact quotient keeps within |x1 - x0|, one in the sum), so an
// edge whose span lies clear of the point by 2^-48 (|x0| + |x1|) decides without the division;
// the others are read as the core reads them.
fn mask64(lx: u32, x: u32, y: u32) -> u32 {
    var winding: array<i32, 16>;
    let band0 = table[lx + 12u];
    let b_first = table[lx + 13u];
    let b_end = table[lx + 14u];
    let band = y / TILE;
    if (band < band0 || band - band0 >= b_end - b_first) {
        return 0u;
    }
    let row = th(H_BANDS) + (b_first + band - band0) * 2u;
    let top = d_from_u32(y);
    let bottom = d_from_u32(y + 1u);
    let right = d_from_u32(x + 1u);
    for (var e = table[row]; e < table[row + 1u]; e++) {
        let w = th(H_EDGES) + table[th(H_BAND_EDGES) + e] * EDGE64_WORDS;
        let x0 = td(w);
        let y0 = td(w + 2u);
        let x1 = td(w + 4u);
        let y1 = td(w + 6u);
        let dir = bitcast<i32>(table[w + 8u]);
        if (d_le(y1, top) || d_ge(y0, bottom) || d_ge(d_min(x0, x1), right)) {
            continue;
        }
        let margin = d_mul(D_32U, d_add(d_abs(x0), d_abs(x1)));
        let clear_left = d_add(d_max(x0, x1), margin);
        let clear_right = d_sub(d_min(x0, x1), margin);
        for (var k = 0u; k < 16u; k++) {
            let px = sample_x(x, k);
            let py = sample_y(y, k);
            if (!(d_le(y0, py) && d_lt(py, y1))) {
                continue;
            }
            var left: bool;
            if (d_le(py, y0)) {
                left = d_lt(x0, px);
            } else if (d_lt(clear_left, px)) {
                left = true;
            } else if (d_ge(clear_right, px)) {
                left = false;
            } else {
                let at = d_add(x0, d_div(d_mul(d_sub(py, y0), d_sub(x1, x0)), d_sub(y1, y0)));
                left = d_lt(at, px);
            }
            if (left) {
                winding[k] += dir;
            }
        }
    }
    var mask = 0u;
    for (var k = 0u; k < 16u; k++) {
        if (winding[k] != 0) {
            mask |= 1u << k;
        }
    }
    return mask;
}
