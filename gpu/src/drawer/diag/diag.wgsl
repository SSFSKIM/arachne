// The resolve's diagnosis (bench only, `drawer::diag`): appended to the resolve's own source, it
// adds entry points the drawer's frame draws never use. Nothing here is a drawer: every entry is a
// measurement of the resolve's cost, and every one but DG_FULL draws another frame than the core's.
//
// `fs_diag` is the resolve cut after each of its steps, or with a step replaced, chosen at run time
// by `P.wx0` (a frame draw's window words are otherwise unused) so that one compile serves every
// cut; its argument is `P.wy0`:
// - DG_PROLOGUE: the pixel's batch, its count, the bound and its slots, as `fs_resolve` begins;
// - DG_LIST: and its list read whole, put in the core's input sequence and coalesced;
// - DG_SETUP: and `setup` (each fragment's own share, bound, curve and fringe reads);
// - DG_ORDERS: and `orders` but its last step (`strokes_on_own_fills`, the flat test, the 32-bit
//   tier's verdicts, the 64-bit depth reads);
// - DG_PAIRS: and `pair_orders` (each pair's order, the open relations in 64 bits);
// - DG_FULL: and `resolve`: the drawer's own frame, through this module;
// - DG_F32 (timing only): DG_FULL with the 64-bit tier replaced by 32 bits: no 64-bit setup, depth
//   read or flat test, and a relation the 32-bit tier leaves open decided by its 32-bit planes;
// - DG_FLAT (timing only): DG_FULL with no pair decided by depth: the pixel taken as flat (paint
//   order for every pair, `pair_orders`' own flat path), then `resolve`;
// - DG_PEEL (not the core's order): each order point's K nearest covering fragments (`P.wy0`'s
//   low 16 bits = K, 0 for all of them), the later drawn first where two read one depth,
//   composited back to front and averaged as `composite_samples` does; nearest by their planes read
//   in 32 bits at the point (`fs_peel64`, an entry of its own, orders by the core's own depths:
//   below);
// - DG_ENUM (timing only): DG_LIST and the pairs' loop over the order points both cover, with no
//   relation read: the bare enumeration.
//
// `fs_peel64` is DG_PEEL ordered by the core's own depths at each order point (`setup`, every
// fragment's 64-bit depths read, `strokes_on_own_fills`: a curve's along its curve, a fringe's at
// its outline, a stroke's its fill's where it takes it), still without the core's pair decisions.
// It is an entry of its own so that `fs_diag` stays the size its cuts are timed at.
//
// `cs_diag_wg` (timing only) is DG_FULL with a pixel a workgroup: the per-fragment steps a fragment
// a lane, the pairs' decisions a row of pairs a lane, each pair decided once by the resolve's own
// functions; the list and `resolve` (the ranks, the units, the composite) on lane 0 alone. Each
// row of a fragment's pairwise orders is written by its own lane from the pair relations kept in
// the scratch (an order read from `R_A_LESS` where `pair_orders` reads `R_A_NEARER`: the same but
// for a depth that is NaN). Its colour goes to `out`, a word a pixel.

const DG_PROLOGUE: u32 = 1u;
const DG_LIST: u32 = 2u;
const DG_SETUP: u32 = 3u;
const DG_ORDERS: u32 = 4u;
const DG_PAIRS: u32 = 5u;
const DG_FULL: u32 = 6u;
const DG_F32: u32 = 7u;
const DG_FLAT: u32 = 8u;
const DG_PEEL: u32 = 9u;
const DG_ENUM: u32 = 10u;

// `fs_resolve`'s first steps for the pixel at (x, y): 0 drawn by this batch (`fbase`, `pxu`,
// `pyu` set), 1 not this batch's or empty, 2 refused (the bound, the slots), reported.
fn dg_claim(x: u32, y: u32) -> u32 {
    let t = (y / 64u) * P.tiles_x + x / 64u;
    let m = pix[P.member_at + t];
    var mine = false;
    if ((m & SPLIT) == 0u) {
        mine = m == P.batch;
    } else {
        mine = pix[P.member_at + (m & ~SPLIT) + (y % 64u) * 64u + x % 64u] == P.batch;
    }
    if (!mine || atomicLoad(&control[1]) != 0u) {
        return 1u;
    }
    let p = y * P.width + x;
    let count = pix[2u * p + 1u];
    if (count == 0u) {
        return 1u;
    }
    atomicMax(&control[8], count);
    if (count > N) {
        atomicAdd(&control[12], 1u);
        report(ERROR_BOUND, p, count);
        return 2u;
    }
    let first = atomicAdd(&control[13], count);
    if (first + count > P.slots) {
        report(ERROR_SLOTS, p, count);
        return 2u;
    }
    fbase = P.frag_at + first * FRAG_WORDS;
    pxu = x;
    pyu = y;
    n = 0u;
    flat = false;
    return 0u;
}

// `fs_resolve`'s list: read whole, in the core's input sequence, plain fragments coalesced.
fn dg_list() {
    let p = pyu * P.width + pxu;
    let count = pix[2u * p + 1u];
    var next = pix[2u * p];
    n = 0u;
    for (var i = 0u; i < count && next != 0u; i++) {
        let rec = next - 1u;
        next = work[rec * STRIDE];
        load(n, rec);
        var at = n;
        let key = sequence_key(n);
        if (at > 0u && sequence_key(at - 1u) > key) {
            let f = frag_get(n);
            while (at > 0u && sequence_key(at - 1u) > key) {
                frag_put(at, frag_get(at - 1u));
                at -= 1u;
            }
            frag_put(at, f);
        }
        n += 1u;
    }
    var kept = 0u;
    var last = NONE;
    for (var i = 0u; i < n; i++) {
        let f = frag_get(i);
        if (plain(f)) {
            if (last != NONE && repeats(frag_get(last), f)) {
                if (f.order > fr_order(last) || (f.order == fr_order(last) && f.sub > fr_sub(last))) {
                    frag_put(last, f);
                }
                continue;
            }
            last = kept;
        }
        frag_put(kept, f);
        kept += 1u;
    }
    n = kept;
    flat = false;
}

fn dg_background() -> vec4<u32> {
    return unpack(tw(th(H_BACKGROUND) + pyu * P.width + pxu));
}

// A cut's colour: its first fragment over the background (the steps before it wrote storage, so
// no compiler drops them).
fn dg_cut(bg: vec4<u32>) -> vec4<u32> {
    return blend(unpack(fr_colour(0u)), coverage8(0u), bg);
}

// `orders(false)` without its last step, `pair_orders`.
fn dg_orders_cut() {
    flat = false;
    var flat_state = 2u;
    for (var step = 0u; step < 3u; step++) {
        if (step == 0u) {
            for (var j = 0u; j < n; j++) {
                for (var i = 0u; i < n; i++) {
                    if (is_path(j) && fr_sub(j) % 3u == 1u && fr_sub(i) >= fr_sub(j) && own_layers(i, j)) {
                        need(i);
                        need(j);
                    }
                }
            }
        } else if (step == 1u) {
            strokes_on_own_fills();
            if (n > 1u) {
                flat_state = flat_quick();
                if (flat_state == 2u) {
                    for (var i = 0u; i < n; i++) {
                        need(i);
                    }
                }
            }
        } else {
            if (n > 1u) {
                if (flat_state == 2u) {
                    flat = flat_pixel();
                } else {
                    flat = flat_state == 1u;
                }
            }
            if (!flat) {
                dg_quick_verdicts(true);
            }
        }
        for (var i = 0u; i < n; i++) {
            if ((fr_flags(i) & (NEED_DEPTHS | DEPTHS_READ)) != NEED_DEPTHS) {
                continue;
            }
            dg_read_depths(i);
        }
    }
}

fn dg_read_depths(i: u32) {
    for (var k = 0u; k < 16u; k++) {
        let d = base_depth(i, k);
        let w = depth_word(i, k);
        work[P.scratch_at + w] = d.x;
        work[P.scratch_at + w + 1u] = d.y;
    }
    fw_flags(i, fr_flags(i) | DEPTHS_READ);
}

// `orders`' 32-bit tier: each pair's verdict at each order point both cover, kept in `b`'s word
// for `a`; with `mark`, a pair left open has both depths marked for reading. Rows `a` from `from`
// by `step`.
fn dg_quick_row(a: u32, mark: bool) {
    for (var b = a + 1u; b < n; b++) {
        var quick = 0u;
        for (var k = 0u; k < 16u; k++) {
            if (covers(a, k) && covers(b, k)) {
                let c = quick_code(relation32(a, b, k));
                quick |= c << (2u * k);
                if (c == 0u && mark) {
                    need(a);
                    need(b);
                }
            }
        }
        work[P.scratch_at + rel_word(b, a)] = quick;
    }
}

fn dg_quick_verdicts(mark: bool) {
    for (var a = 0u; a < n; a++) {
        dg_quick_row(a, mark);
    }
}

// DG_F32's `setup`: no 64-bit read; a path's own share kept (the 32-bit tier reads it).
fn dg_setup_f32() {
    for (var i = 0u; i < n; i++) {
        fw_flags(i, fr_flags(i) | FILL_NONE);
        fw_own(i, D_NEG_INF);
        if (is_path(i)) {
            fw_own(i, td(lx_of(i) + 4u));
        }
        fw_err(i, D_ZERO);
    }
}

// DG_F32's relation where the 32-bit tier is open: the two planes read in 32 bits at the point.
fn dg_relation_f32(a: u32, b: u32, k: u32) -> u32 {
    let ta = item(a);
    let tb = item(b);
    let x = f32(pxu * 32u + SAMPLE_X32[k]) * 0.03125;
    let y = f32(pyu * 32u + SAMPLE_Y32[k]) * 0.03125;
    let pa = bitcast<vec3<f32>>(vec3<u32>(tw(ta + 21u), tw(ta + 22u), tw(ta + 23u)));
    let pb = bitcast<vec3<f32>>(vec3<u32>(tw(tb + 21u), tw(tb + 22u), tw(tb + 23u)));
    let va = pa.x + pa.y * x + pa.z * y;
    let vb = pb.x + pb.y * x + pb.z * y;
    if (va == vb) {
        return R_TIE;
    }
    if (va < vb) {
        return R_A_NEARER | R_A_LESS;
    }
    return R_A_GREATER;
}

// `pair_orders` with each open relation decided by `dg_relation_f32`.
fn dg_pair_orders_f32() {
    for (var a = 0u; a < n; a++) {
        for (var w = 0u; w < PAIR_STRIDE; w++) {
            work[P.scratch_at + fr_rec(a) * SCRATCH_WORDS + w] = 0u;
        }
        for (var b = 0u; b < n; b++) {
            if (flat || b >= a) {
                work[P.scratch_at + rel_word(a, b)] = 0u;
            }
        }
    }
    for (var a = 0u; a < n; a++) {
        for (var b = a + 1u; b < n; b++) {
            let paint = painted(a, b);
            var o = paint;
            var strong = false;
            if (!flat) {
                let quick = work[P.scratch_at + rel_word(b, a)];
                var both = 0u;
                var a_front = 0u;
                var b_front = 0u;
                var ab = 0u;
                var ba = 0u;
                for (var k = 0u; k < 16u; k++) {
                    if (!covers(a, k) || !covers(b, k)) {
                        continue;
                    }
                    both += 1u;
                    let c = (quick >> (2u * k)) & 3u;
                    var r = 0u;
                    if (c == 0u) {
                        r = dg_relation_f32(a, b, k);
                    } else {
                        r = quick_relation(c);
                    }
                    if ((r & R_TIE) != 0u) {
                        ab |= 1u << k;
                        ba |= 1u << k;
                    }
                    if ((r & R_A_LESS) != 0u) {
                        ab |= 1u << (16u + k);
                    }
                    if ((r & R_A_GREATER) != 0u) {
                        ba |= 1u << (16u + k);
                    }
                    if ((r & R_TIE) == 0u) {
                        if ((r & R_A_NEARER) != 0u) {
                            a_front += 1u;
                        } else {
                            b_front += 1u;
                        }
                    }
                }
                work[P.scratch_at + rel_word(a, b)] = ab;
                work[P.scratch_at + rel_word(b, a)] = ba;
                if (both > 0u && !own_layers(a, b) && (a_front > 0u || b_front > 0u)) {
                    strong = true;
                    if (b_front == 0u) {
                        o = 0u;
                    } else if (a_front == 0u) {
                        o = 2u;
                    } else if (a_front > b_front) {
                        o = 0u;
                    } else if (a_front < b_front) {
                        o = 2u;
                    }
                }
            }
            if (o == 0u) {
                set_bit(0u, a, b);
            } else if (o == 2u) {
                set_bit(0u, b, a);
            }
            if (strong) {
                set_bit(1u, a, b);
                set_bit(1u, b, a);
            }
        }
    }
}

fn dg_orders_f32() {
    flat = false;
    var flat_state = 0u;
    if (n > 1u) {
        flat_state = flat_quick();
    }
    flat = flat_state == 1u;
    if (!flat) {
        dg_quick_verdicts(false);
    }
    dg_pair_orders_f32();
}

// Fragment `i`'s plane read in 32 bits at order point `k` (DG_PEEL's depth).
fn dg_depth32(i: u32, k: u32) -> f32 {
    let t = item(i);
    let x = f32(pxu * 32u + SAMPLE_X32[k]) * 0.03125;
    let y = f32(pyu * 32u + SAMPLE_Y32[k]) * 0.03125;
    let pl = bitcast<vec3<f32>>(vec3<u32>(tw(t + 21u), tw(t + 22u), tw(t + 23u)));
    return pl.x + pl.y * x + pl.z * y;
}

// `a` before `b` in DG_PEEL's order at `k`: the nearer, then the later drawn; with `own`, by the
// core's own 64-bit depths.
fn dg_peel_before(a: u32, b: u32, k: u32, own: bool) -> bool {
    if (own) {
        let oa = own_depth(a, k);
        let ob = own_depth(b, k);
        if (!d_eq(oa, ob)) {
            return d_lt(oa, ob);
        }
        return painted(a, b) == 0u;
    }
    let da = bitcast<f32>(work[P.scratch_at + depth_word(a, k)]);
    let db = bitcast<f32>(work[P.scratch_at + depth_word(b, k)]);
    if (da != db) {
        return da < db;
    }
    return painted(a, b) == 0u;
}

// DG_PEEL: at each order point its `keep` nearest covering fragments (0: all), back to front over
// the background; the pixel the mean of its order points.
// DG_PEEL's depths: each covering fragment's plane in 32 bits at each order point.
fn dg_peel_depths32() {
    for (var i = 0u; i < n; i++) {
        for (var k = 0u; k < 16u; k++) {
            if (covers(i, k)) {
                work[P.scratch_at + depth_word(i, k)] = bitcast<u32>(dg_depth32(i, k));
            }
        }
    }
}

// `fs_peel64`'s depths: the core's own, as `orders` reads them before its pairs.
fn dg_peel_depths_own() {
    if (n > 1u) {
        setup();
        for (var i = 0u; i < n; i++) {
            dg_read_depths(i);
        }
        strokes_on_own_fills();
    }
}

// The peel itself, its depths read: `keep` = K (0 for every fragment); `own`, by the core's depths.
fn dg_peel(bg: vec4<u32>, keep: u32, own: bool) -> vec4<u32> {
    var sum = vec4<u32>(0u);
    for (var k = 0u; k < 16u; k++) {
        var m = 0u;
        for (var i = 0u; i < n; i++) {
            if (cov8(i, k) != 0u) {
                set_lane(RK_IN, m, i);
                m += 1u;
            }
        }
        var lim = m;
        if (keep > 0u && keep < m) {
            lim = keep;
        }
        // A selection of the first `lim` in place.
        for (var r = 0u; r < lim; r++) {
            var best = r;
            for (var q = r + 1u; q < m; q++) {
                if (dg_peel_before(lane(RK_IN, q), lane(RK_IN, best), k, own)) {
                    best = q;
                }
            }
            if (best != r) {
                let t = lane(RK_IN, r);
                set_lane(RK_IN, r, lane(RK_IN, best));
                set_lane(RK_IN, best, t);
            }
        }
        var px4 = bg;
        for (var q = lim; q > 0u; q--) {
            let i = lane(RK_IN, q - 1u);
            px4 = blend(unpack(fr_colour(i)), cov8(i, k), px4);
        }
        sum += px4;
    }
    return (sum + vec4<u32>(8u)) / 16u;
}

// DG_ENUM: the pairs' loop over the order points both cover, nothing read of a relation.
fn dg_enumerate() {
    var both = 0u;
    for (var a = 0u; a < n; a++) {
        for (var b = a + 1u; b < n; b++) {
            for (var k = 0u; k < 16u; k++) {
                if (covers(a, k) && covers(b, k)) {
                    both += 1u;
                }
            }
        }
    }
    work[P.scratch_at + rel_word(0u, 0u)] = both;
}

@fragment
fn fs_diag(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<u32> {
    let x = u32(pos.x);
    let y = u32(pos.y);
    if (dg_claim(x, y) != 0u) {
        discard;
    }
    let code = P.wx0;
    let p = y * P.width + x;
    let bg = dg_background();
    if (code == DG_PROLOGUE) {
        return bg;
    }
    dg_list();
    if (code == DG_LIST) {
        return dg_cut(bg);
    }
    if (code == DG_ENUM) {
        dg_enumerate();
        return dg_cut(bg);
    }
    if (code == DG_PEEL) {
        pix[2u * P.width * P.height + p] = 3u;
        dg_peel_depths32();
        return dg_peel(bg, P.wy0, false);
    }
    if (n > 1u) {
        if (code == DG_F32) {
            dg_setup_f32();
            dg_orders_f32();
        } else if (code == DG_FLAT) {
            flat = true;
            pair_orders();
        } else {
            setup();
            if (code == DG_SETUP) {
                return dg_cut(bg);
            }
            if (code == DG_ORDERS) {
                dg_orders_cut();
                return dg_cut(bg);
            }
            orders(false);
            if (code == DG_PAIRS) {
                return dg_cut(bg);
            }
        }
    }
    let r = resolve(bg);
    pix[2u * P.width * P.height + p] = r.code;
    return r.colour;
}

@fragment
fn fs_peel64(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<u32> {
    let x = u32(pos.x);
    let y = u32(pos.y);
    if (dg_claim(x, y) != 0u) {
        discard;
    }
    let bg = dg_background();
    dg_list();
    pix[2u * P.width * P.height + y * P.width + x] = 3u;
    dg_peel_depths_own();
    return dg_peel(bg, P.wy0, true);
}

// ---- cs_diag_wg: a pixel a workgroup -----------------------------------------------------------

const WG: u32 = 64u;
var<workgroup> wg_go: u32;
var<workgroup> wg_n: u32;
var<workgroup> wg_fbase: u32;
var<workgroup> wg_flat: u32;
var<workgroup> wg_state: u32;
var<workgroup> wg_open: atomic<u32>;
var<workgroup> wg_differ: atomic<u32>;
var<workgroup> wg_exact: atomic<u32>;

// `setup`'s body for fragment `i` alone (each fragment's steps there are its own).
fn wg_setup_one(i: u32) {
    let cx = corner_x();
    let cy = corner_y();
    fw_flags(i, fr_flags(i) | FILL_NONE);
    fw_own(i, D_NEG_INF);
    if (is_path(i)) {
        fw_own(i, td(lx_of(i) + 4u));
    }
    if ((fr_flags(i) & CURVE) != 0u) {
        fw_own(i, curve_own(fr_row(i), pxu, pyu));
        let r = curve_read(fr_row(i), pxu, pyu);
        for (var k = 0u; k < 16u; k++) {
            work[P.rows_at + fr_rec(i) * ROWS_WORDS + k] = r.seg[k];
        }
        fw_err(i, r.err);
        return;
    }
    let t = item(i);
    let a = td(t + 4u);
    let b = td(t + 6u);
    let c = td(t + 8u);
    let e = td(t + 10u);
    var inside = 0xffffu;
    if (is_path(i) && !(d_eq(b, D_ZERO) && d_eq(c, D_ZERO))) {
        inside = mask64(lx_of(i), pxu, pyu);
    }
    if (inside != 0xffffu) {
        let lx = lx_of(i);
        var rounding = read_error(a, b, c, cx, cy);
        for (var k = 0u; k < 17u; k++) {
            var q = D2(spx(k), spy(k));
            var code = NONE;
            if (k < 16u && ((inside >> k) & 1u) == 0u) {
                code = nearest_on_outline(lx, q, pyu);
                if (code != NONE) {
                    q = outline_point(code, q);
                }
            }
            if (k < 16u) {
                work[P.rows_at + fr_rec(i) * ROWS_WORDS + k] = code;
            }
            rounding = d_max(rounding, read_error(a, b, c, q.x, q.y));
        }
        fw_flags(i, fr_flags(i) | FRINGE);
        fw_err(i, d_add(e, rounding));
        return;
    }
    fw_err(i, d_add(e, read_error(a, b, c, cx, cy)));
}

// `strokes_on_own_fills` for the fragment `i` that may take a fill's depth: every `j` in order.
fn wg_strokes_on_own_fill(i: u32) {
    for (var j = 0u; j < n; j++) {
        if (!is_path(j) || fr_sub(j) % 3u != 1u) {
            continue;
        }
        if (fr_sub(i) < fr_sub(j) || !own_layers(i, j)) {
            continue;
        }
        let on_err = fr_err(j);
        let own_err = fr_err(i);
        var err = D_ZERO;
        var taken = 0u;
        for (var k = 0u; k < 16u; k++) {
            if (cov8(j, k) == 0u || cov8(i, k) == 0u) {
                err = d_max(err, own_err);
                continue;
            }
            let f = stored_depth(j, k);
            let s = stored_depth(i, k);
            let nearer = d_lt(f, s);
            if (nearer) {
                taken |= 1u << k;
            }
            var e = own_err;
            if (tied(f, on_err, s, own_err)) {
                e = d_max(on_err, own_err);
            } else if (nearer) {
                e = on_err;
            }
            err = d_max(err, e);
        }
        fw_err(i, err);
        fw_cov(i, fr_cov(i) | (taken << 16u));
        fw_flags(i, (fr_flags(i) & ~FILL_NONE) | j);
    }
}

// The depth reads `orders` makes after each step, a fragment a lane.
fn wg_reads(lane: u32) {
    for (var i = lane; i < n; i += WG) {
        if ((fr_flags(i) & (NEED_DEPTHS | DEPTHS_READ)) == NEED_DEPTHS) {
            dg_read_depths(i);
        }
    }
}

// `pair_orders`' loop for the pairs of row `a` (`b > a`): each pair's relations kept in its two
// words, its open relations decided in 64 bits; the count of those returned.
fn wg_pair_row(a: u32) -> u32 {
    var exact = 0u;
    for (var b = a + 1u; b < n; b++) {
        if (flat) {
            continue;
        }
        let quick = work[P.scratch_at + rel_word(b, a)];
        var ab = 0u;
        var ba = 0u;
        for (var k = 0u; k < 16u; k++) {
            if (!covers(a, k) || !covers(b, k)) {
                continue;
            }
            let c = (quick >> (2u * k)) & 3u;
            var r = 0u;
            if (c == 0u) {
                r = relation(a, b, k);
                exact += 1u;
            } else {
                r = quick_relation(c);
            }
            if ((r & R_TIE) != 0u) {
                ab |= 1u << k;
                ba |= 1u << k;
            }
            if ((r & R_A_LESS) != 0u) {
                ab |= 1u << (16u + k);
            }
            if ((r & R_A_GREATER) != 0u) {
                ba |= 1u << (16u + k);
            }
        }
        work[P.scratch_at + rel_word(a, b)] = ab;
        work[P.scratch_at + rel_word(b, a)] = ba;
    }
    return exact;
}

// Row `a` of the pixel's pairwise orders, from the pairs' kept relations: `pair_orders`' rule
// (paint order where flat, between own layers, or where no order point decides; else depth, the
// majority where the order points disagree).
fn wg_order_row(a: u32) {
    for (var b = 0u; b < n; b++) {
        if (b == a) {
            continue;
        }
        let lo = min(a, b);
        let hi = max(a, b);
        var o = painted(lo, hi);
        var strong = false;
        if (!flat) {
            let ab = work[P.scratch_at + rel_word(lo, hi)];
            var both = 0u;
            var lo_front = 0u;
            var hi_front = 0u;
            for (var k = 0u; k < 16u; k++) {
                if (!covers(lo, k) || !covers(hi, k)) {
                    continue;
                }
                both += 1u;
                if (((ab >> k) & 1u) == 0u) {
                    if (((ab >> (16u + k)) & 1u) != 0u) {
                        lo_front += 1u;
                    } else {
                        hi_front += 1u;
                    }
                }
            }
            if (both > 0u && !own_layers(lo, hi) && (lo_front > 0u || hi_front > 0u)) {
                strong = true;
                if (hi_front == 0u) {
                    o = 0u;
                } else if (lo_front == 0u) {
                    o = 2u;
                } else if (lo_front > hi_front) {
                    o = 0u;
                } else if (lo_front < hi_front) {
                    o = 2u;
                }
            }
        }
        if ((a == lo && o == 0u) || (a == hi && o == 2u)) {
            set_bit(0u, a, b);
        }
        if (strong) {
            set_bit(1u, a, b);
        }
    }
}

@compute @workgroup_size(64)
fn cs_diag_wg(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let x = wid.x;
    let y = wid.y;
    if (lane == 0u) {
        var go = 0u;
        if (x < P.width && y < P.height && dg_claim(x, y) == 0u) {
            dg_list();
            go = 1u;
            wg_n = n;
            wg_fbase = fbase;
        }
        wg_go = go;
        atomicStore(&wg_open, 0u);
        atomicStore(&wg_differ, 0u);
        atomicStore(&wg_exact, 0u);
    }
    if (workgroupUniformLoad(&wg_go) == 0u) {
        return;
    }
    let count = workgroupUniformLoad(&wg_n);
    n = count;
    fbase = wg_fbase;
    pxu = x;
    pyu = y;
    flat = false;
    if (count > 1u) {
        for (var i = lane; i < count; i += WG) {
            wg_setup_one(i);
        }
        workgroupBarrier();
        // `orders`, step 0: the pairs of a path's stroke over its own fill, a stroke a lane.
        for (var j = lane; j < count; j += WG) {
            for (var i = 0u; i < count; i++) {
                if (is_path(j) && fr_sub(j) % 3u == 1u && fr_sub(i) >= fr_sub(j) && own_layers(i, j)) {
                    need(i);
                    need(j);
                }
            }
        }
        workgroupBarrier();
        wg_reads(lane);
        workgroupBarrier();
        // Step 1: `strokes_on_own_fills` a fragment a lane, then the flat test in 32 bits.
        for (var i = lane; i < count; i += WG) {
            wg_strokes_on_own_fill(i);
        }
        workgroupBarrier();
        for (var i = lane; i < count; i += WG) {
            if (is_path(i) && (tw(lx_of(i) + 1u) >> 4u) != 0u) {
                atomicStore(&wg_open, 1u);
            }
            if (i == 0u) {
                continue;
            }
            for (var k = 0u; k < 16u; k++) {
                let r = relation32(0u, i, k);
                if (r == R_UNKNOWN) {
                    atomicStore(&wg_open, 1u);
                } else if (r != R_TIE) {
                    atomicStore(&wg_differ, 1u);
                }
            }
        }
        workgroupBarrier();
        if (lane == 0u) {
            var state = 1u;
            if (atomicLoad(&wg_differ) != 0u) {
                state = 0u;
            } else if (atomicLoad(&wg_open) != 0u) {
                state = 2u;
            }
            wg_state = state;
            atomicStore(&wg_differ, 0u);
        }
        let state = workgroupUniformLoad(&wg_state);
        var is_flat = state == 1u;
        if (state == 2u) {
            for (var i = lane; i < count; i += WG) {
                need(i);
            }
            workgroupBarrier();
            wg_reads(lane);
            workgroupBarrier();
            // `flat_pixel`, a fragment a lane: every own depth and plane row against the first's.
            for (var i = lane; i < count; i += WG) {
                var same = true;
                for (var k = 0u; k < 16u; k++) {
                    if (!d_eq(own_depth(i, k), own_depth(0u, k))) {
                        same = false;
                    }
                }
                if (same && is_path(i)) {
                    let lx = lx_of(i);
                    let bits = tw(lx + 1u) >> 4u;
                    for (var s = 0u; s < 4u; s++) {
                        if (((bits >> s) & 1u) == 0u) {
                            continue;
                        }
                        let row = th(H_ON_PLANE) + (tw(lx + 15u) + countOneBits(bits & ((1u << s) - 1u))) * 8u;
                        for (var k = 0u; k < 16u; k++) {
                            let d = d_add(plane_at(td(row), td(row + 2u), td(row + 4u), spx(k), spy(k)), D_ZERO);
                            if (!d_eq(d, own_depth(0u, k))) {
                                same = false;
                            }
                        }
                    }
                }
                if (!same) {
                    atomicStore(&wg_differ, 1u);
                }
            }
            workgroupBarrier();
            if (lane == 0u) {
                wg_flat = select(1u, 0u, atomicLoad(&wg_differ) != 0u);
            }
            is_flat = workgroupUniformLoad(&wg_flat) != 0u;
        }
        flat = is_flat;
        if (!is_flat) {
            for (var a = lane; a < count; a += WG) {
                dg_quick_row(a, true);
            }
            workgroupBarrier();
            wg_reads(lane);
        }
        workgroupBarrier();
        // `pair_orders`: the rows cleared, each pair's relations, then each row a lane.
        for (var a = lane; a < count; a += WG) {
            for (var w = 0u; w < PAIR_STRIDE; w++) {
                work[P.scratch_at + fr_rec(a) * SCRATCH_WORDS + w] = 0u;
            }
            for (var b = 0u; b < count; b++) {
                if (is_flat || b >= a) {
                    work[P.scratch_at + rel_word(a, b)] = 0u;
                }
            }
        }
        workgroupBarrier();
        var exact = 0u;
        for (var a = lane; a < count; a += WG) {
            exact += wg_pair_row(a);
        }
        if (exact > 0u) {
            atomicAdd(&wg_exact, exact);
        }
        workgroupBarrier();
        for (var a = lane; a < count; a += WG) {
            wg_order_row(a);
        }
        workgroupBarrier();
    }
    if (lane == 0u) {
        let e = atomicLoad(&wg_exact);
        if (e > 0u && atomicAdd(&control[10], e) > 0xffffffffu - e) {
            atomicAdd(&control[11], 1u);
        }
        let p = y * P.width + x;
        let r = resolve(dg_background());
        pix[2u * P.width * P.height + p] = r.code;
        out[p] = r.colour.x | (r.colour.y << 8u) | (r.colour.z << 16u) | (r.colour.w << 24u);
    }
}
