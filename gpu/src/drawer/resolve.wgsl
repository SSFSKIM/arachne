// The resolve: one pixel's fragment list read whole and made its colour, as the core's
// `composite::resolve_pixel_traced` makes it (without labels, which the drawer refuses for now):
// the fast path, the coverage resolve over units, the sample resolve, each composited with Cairo's
// 8-bit "over" on encoded colour.
//
// The list arrives in no order. The fragments are first put in the core's input sequence (the
// opaque pass, then the transparent; within each, meshes, paths, blocks; within each, ascending
// row), where one point's coincident blocks are coalesced as the opaque pass coalesces them.
//
// THE ORDERING STEP is everything between the marks below: a fragment's depth at an order point,
// whether two fragments are one depth there, the pixel's pairwise orders and the ranks. Here a
// depth is its item's plane read in 32-bit floats, two depths tie where the core's own error
// bounds hold them one depth, and a comparison inside the 32-bit evaluation's own error marks the
// pixel undecided. What the core adds there (a curve's and a fringe's depths, a key on a shared
// identity's plane, `coplanar_tied`, `near_parallel`, `lines`, `own_layers`, a stroke over its own
// fill, the labels' placement, the exact second evaluation) replaces this step and nothing after.

struct Params {
    width: u32,
    height: u32,
    tiles_x: u32,
    batch: u32,
    // Where each producer's rows start in `table`, in words.
    tri_base: u32,
    layer_base: u32,
    block_base: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
    pad4: u32,
    pad5: u32,
    pad6: u32,
    pad7: u32,
    pad8: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> member: array<u32>;
@group(0) @binding(2) var<storage, read> pix: array<u32>;
@group(0) @binding(3) var<storage, read> pool: array<u32>;
// Per item (RES_WORDS): order, sub (a block's: its depth's hash), surface, flags (1 opaque pass, 2
// depth along a curve), its depth plane a, b, c and error bound as 32-bit floats, the hash of its
// plane's 64-bit a, b, c.
@group(0) @binding(4) var<storage, read> table: array<u32>;
@group(0) @binding(5) var<storage, read> background: array<u32>;
// Per pixel: its resolve (0 background, 1 fast, 2 coverage, 3 sample), | 0x100 decided inside the
// 32-bit evaluation's error, | 0x200 a depth read along a curve, which this resolve does not port.
@group(0) @binding(6) var<storage, read_write> classes: array<u32>;
@group(0) @binding(7) var<storage, read_write> control: array<atomic<u32>>;

// Per record of the pool, ROW_WORDS * 2 words: its fragment's rows of the pixel's pairwise orders.
@group(0) @binding(8) var<storage, read_write> scratch: array<u32>;

override STRIDE: u32 = 12u;

// The most fragments one pixel's resolve holds. A shader's running time must be bounded, so a
// pixel holding more is refused by name, with its count. The bound is what the resolve's private
// and function memory allow together within WGSL's guaranteed 8,192 bytes, from this layout:
// - per fragment, its `Frag` (48 bytes), one byte in each of the seven index lanes (7), and 16
//   bytes left to the ordering step that replaces this one: FRAGMENT_BYTES;
// - fixed, at most FIXED_BYTES: the order points' offsets (128), the shown set (16), the private
//   scalars (40), and every function's own variables summed (at most 584; fewer are ever live at
//   once).
// Nothing quadratic in the bound is private: the pairwise orders live in `scratch`, a region per
// pool record, so their size follows the pool. N is a multiple of 4 (four lane bytes a word) and
// below 256 (a lane byte holds an index or a count). The drawer's unit test measures this layout
// as naga lays it out (`drawer::tests`).
const PRIVATE_BUDGET: u32 = 8192u;
const FIXED_BYTES: u32 = 768u;
const FRAGMENT_BYTES: u32 = 71u;
const N: u32 = ((PRIVATE_BUDGET - FIXED_BYTES) / FRAGMENT_BYTES) / 4u * 4u;
const ROW_WORDS: u32 = (N + 31u) / 32u;
const PAIR_STRIDE: u32 = 2u * ROW_WORDS;
const RES_WORDS: u32 = 12u;
const SPLIT: u32 = 0x80000000u;
const AREA: u32 = 0x10000u;
const FULL: u32 = 0x20000u;
const OPAQUE: u32 = 0x40000u;
const CURVE: u32 = 0x80000u;
const PASS_TRANSPARENT: u32 = 0x100000u;
const KIND_BLOCK: u32 = 2u;
const ERROR_BOUND: u32 = 1u;
const NONE: u32 = 0xffffffffu;
const PIXEL: u32 = 99u;
const TIE: u32 = 0u;
const NEARER: u32 = 1u;
const FARTHER: u32 = 2u;
// A 64-bit float's unit roundoff (the core's read error), and a bound on a 32-bit evaluation of
// a + b x + c y from 64-bit coefficients (their conversion and the evaluation's own rounding).
const U64: f32 = 1.1102230246251565e-16;
const E32: f32 = 4.8e-7;

struct Frag {
    rec: u32,
    order: u32,
    sub: u32,
    surface: u32,
    // Producer (0 meshes, 1 paths, 2 blocks) << 24 | AREA, FULL, OPAQUE, CURVE, PASS_TRANSPARENT.
    flags: u32,
    // The order points its coverage is not zero at.
    cov: u32,
    colour: u32,
    hash: u32,
    plane: vec4<f32>,
}

var<private> F: array<Frag, N>;
var<private> n: u32;
var<private> px: f32;
var<private> py: f32;
var<private> flat: bool;
var<private> undecided: bool;
// Seven lanes of N bytes: the pixel's order (`ORD`, `no` long); the fragments the sub-samples are
// ranked among, once ranked (`RSET`, `nr` long); a rank's output, what is left to rank, and its
// input; each unit's first and end place in the order (`nu` units).
const ORD: u32 = 0u;
const RSET: u32 = 1u;
const RK_OUT: u32 = 2u;
const RK_LEFT: u32 = 3u;
const RK_IN: u32 = 4u;
const USTART: u32 = 5u;
const UEND: u32 = 6u;
var<private> lanes: array<u32, 7u * N / 4u>;
var<private> no: u32;
var<private> nr: u32;
var<private> ranked_samples: bool;
var<private> shown: array<u32, ROW_WORDS>;
var<private> nu: u32;

fn lane(l: u32, i: u32) -> u32 {
    let at = l * N + i;
    return (lanes[at / 4u] >> (8u * (at % 4u))) & 255u;
}

fn set_lane(l: u32, i: u32, v: u32) {
    let at = l * N + i;
    let shift = 8u * (at % 4u);
    lanes[at / 4u] = (lanes[at / 4u] & ~(255u << shift)) | ((v & 255u) << shift);
}

// Each order point's offset in its pixel (`composite::sample_point`).
var<private> SPX: array<f32, 16> = array<f32, 16>(
    0.03125, 0.46875, 0.71875, 0.84375, 0.15625, 0.28125, 0.53125, 0.90625,
    0.09375, 0.40625, 0.65625, 0.78125, 0.21875, 0.34375, 0.59375, 0.96875);
var<private> SPY: array<f32, 16> = array<f32, 16>(
    0.09375, 0.03125, 0.15625, 0.21875, 0.46875, 0.28125, 0.34375, 0.40625,
    0.65625, 0.53125, 0.71875, 0.59375, 0.84375, 0.78125, 0.96875, 0.90625);

fn unpack(v: u32) -> vec4<u32> {
    return vec4<u32>(v & 255u, (v >> 8u) & 255u, (v >> 16u) & 255u, v >> 24u);
}

// `a * b / 255`, rounded as pixman rounds (`composite::mul`), and as Cairo's span compositor
// (`composite::mul_7f`).
fn mul(a: u32, b: u32) -> u32 {
    let t = a * b + 0x80u;
    return ((t >> 8u) + t) >> 8u;
}

fn mul_7f(a: u32, b: u32) -> u32 {
    let t = a * b + 0x7fu;
    return (t + (t >> 8u)) >> 8u;
}

// `composite::blend`.
fn blend(src: vec4<u32>, coverage: u32, dst: vec4<u32>) -> vec4<u32> {
    if (src.w == 255u) {
        if (coverage == 255u) {
            return src;
        }
        let keep = 255u - coverage;
        return vec4<u32>(
            min(mul_7f(src.x, coverage) + mul_7f(dst.x, keep), 255u),
            min(mul_7f(src.y, coverage) + mul_7f(dst.y, keep), 255u),
            min(mul_7f(src.z, coverage) + mul_7f(dst.z, keep), 255u),
            min(mul_7f(src.w, coverage) + mul_7f(dst.w, keep), 255u));
    }
    var s = src;
    if (coverage != 255u) {
        s = vec4<u32>(mul(src.x, coverage), mul(src.y, coverage), mul(src.z, coverage), mul(src.w, coverage));
    }
    let keep = 255u - s.w;
    return vec4<u32>(
        min(s.x + mul(dst.x, keep), 255u),
        min(s.y + mul(dst.y, keep), 255u),
        min(s.z + mul(dst.z, keep), 255u),
        min(s.w + mul(dst.w, keep), 255u));
}

fn is_area(i: u32) -> bool {
    return (F[i].flags & AREA) != 0u;
}

fn is_full(i: u32) -> bool {
    return (F[i].flags & FULL) != 0u;
}

fn is_opaque(i: u32) -> bool {
    return (F[i].flags & OPAQUE) != 0u;
}

fn covers_whole(i: u32) -> bool {
    return is_opaque(i) && is_full(i);
}

fn source(i: u32) -> u32 {
    return F[i].flags >> 24u;
}

fn covers(i: u32, k: u32) -> bool {
    return ((F[i].cov >> k) & 1u) != 0u;
}

// Fragment `i`'s 8-bit coverage at order point `k`: a mask's bit, or its exact area inside the
// point's cell.
fn cov8(i: u32, k: u32) -> u32 {
    if (!is_area(i)) {
        return select(0u, 255u, covers(i, k));
    }
    if (is_full(i)) {
        return 255u;
    }
    let word = pool[F[i].rec * STRIDE + 8u + k / 4u];
    return (word >> (8u * (k % 4u))) & 255u;
}

// Its 8-bit coverage of the whole pixel (`Fragment::coverage8`).
fn coverage8(i: u32) -> u32 {
    if (!is_area(i)) {
        return (countOneBits(F[i].cov & 0xffffu) * 255u + 8u) / 16u;
    }
    let area = bitcast<f32>(pool[F[i].rec * STRIDE + 7u]);
    return u32(clamp(area, 0.0, 1.0) * 255.0 + 0.5);
}

fn mask_of(i: u32) -> u32 {
    return F[i].cov & 0xffffu;
}

// `order::painted`: 0 when `a` is drawn later (in front), 2 when earlier, 1 when one place.
fn painted(a: u32, b: u32) -> u32 {
    if (F[a].order != F[b].order) {
        return select(2u, 0u, F[a].order > F[b].order);
    }
    if (F[a].sub != F[b].sub) {
        return select(2u, 0u, F[a].sub > F[b].sub);
    }
    return 1u;
}

// ---- THE ORDERING STEP ----------------------------------------------------------------------

fn depth(i: u32, k: u32) -> f32 {
    let p = F[i].plane;
    return p.x + p.y * (px + SPX[k]) + p.z * (py + SPY[k]);
}

// The core's error bound of `i`'s depth anywhere in the pixel (`Depths::of_plane`), and the
// 32-bit evaluation's own.
fn err_core(i: u32) -> f32 {
    let p = F[i].plane;
    return p.w + 4.0 * U64 * (abs(p.x) + abs(p.y) * (px + 1.0) + abs(p.z) * (py + 1.0));
}

fn err32(i: u32) -> f32 {
    let p = F[i].plane;
    return E32 * (abs(p.x) + abs(p.y) * (px + 1.0) + abs(p.z) * (py + 1.0));
}

// `a` against `b` at order point `k`, both covering it: one depth (`order::tied`), or which is
// nearer. Where the 32-bit reading cannot tell the core's answer, it is taken as read and the
// pixel is marked undecided.
fn relation(a: u32, b: u32, k: u32) -> u32 {
    if (F[a].hash == F[b].hash && all(F[a].plane.xyz == F[b].plane.xyz)) {
        return TIE;
    }
    let da = depth(a, k);
    let db = depth(b, k);
    let d = abs(da - db);
    let t = err_core(a) + err_core(b);
    let e = err32(a) + err32(b);
    if (d > t + e) {
        return select(FARTHER, NEARER, da < db);
    }
    if (d + e <= t) {
        return TIE;
    }
    undecided = true;
    if (d <= t) {
        return TIE;
    }
    return select(FARTHER, NEARER, da < db);
}

// `order::at_sample` of `a` against `b` at `k` (0 in front, 1 equal, 2 behind), both covering it.
fn at_sample(a: u32, b: u32, k: u32) -> u32 {
    let r = relation(a, b, k);
    if (r == TIE) {
        return painted(a, b);
    }
    return select(2u, 0u, r == NEARER);
}

// The sub-sample orders as the resolve reads them (`front_at`, `behind_at`, `strong_at`): flat,
// paint order everywhere; otherwise only where both cover.
fn front_at(a: u32, b: u32, k: u32) -> bool {
    if (a == b) {
        return false;
    }
    if (flat) {
        return painted(a, b) == 0u;
    }
    return covers(a, k) && covers(b, k) && at_sample(a, b, k) == 0u;
}

fn behind_at(a: u32, b: u32, k: u32) -> bool {
    if (flat) {
        return painted(a, b) == 2u;
    }
    return covers(a, k) && covers(b, k) && at_sample(a, b, k) == 2u;
}

fn strong_at(a: u32, b: u32, k: u32) -> bool {
    if (flat) {
        return false;
    }
    return covers(a, k) && covers(b, k) && relation(a, b, k) != TIE;
}

// The pixel's pairwise orders, in the scratch region of each fragment's record: row `a` (at
// `a`'s record) holds bit `b` where `a` is in front of `b` (table 0), and where depth decided that
// pair (table 1).
fn pair_word(table: u32, a: u32, b: u32) -> u32 {
    return F[a].rec * PAIR_STRIDE + table * ROW_WORDS + b / 32u;
}

fn bit_of(table: u32, a: u32, b: u32) -> bool {
    return ((scratch[pair_word(table, a, b)] >> (b % 32u)) & 1u) != 0u;
}

fn set_bit(table: u32, a: u32, b: u32) {
    let w = pair_word(table, a, b);
    scratch[w] |= 1u << (b % 32u);
}

// Each pair's order at the pixel (`order::shared`, `Shared::decided`): flat, paint order;
// otherwise from the order points both cover: depth where every one that is not a tie agrees,
// the majority where they disagree, paint order where none decides.
fn pair_orders() {
    for (var a = 0u; a < n; a++) {
        for (var w = 0u; w < PAIR_STRIDE; w++) {
            scratch[F[a].rec * PAIR_STRIDE + w] = 0u;
        }
    }
    for (var a = 0u; a < n; a++) {
        for (var b = a + 1u; b < n; b++) {
            let paint = painted(a, b);
            var o = paint;
            var strong = false;
            if (!flat) {
                var both = 0u;
                var a_front = 0u;
                var b_front = 0u;
                for (var k = 0u; k < 16u; k++) {
                    if (!covers(a, k) || !covers(b, k)) {
                        continue;
                    }
                    both += 1u;
                    let r = relation(a, b, k);
                    if (r == NEARER) {
                        a_front += 1u;
                    } else if (r == FARTHER) {
                        b_front += 1u;
                    }
                }
                if (both > 0u && (a_front > 0u || b_front > 0u)) {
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

fn front_in(mode: u32, a: u32, b: u32) -> bool {
    if (mode == PIXEL) {
        return a != b && bit_of(0u, a, b);
    }
    return front_at(a, b, mode);
}

fn strong_in(mode: u32, a: u32, b: u32) -> bool {
    if (mode == PIXEL) {
        return bit_of(1u, a, b);
    }
    return strong_at(a, b, mode);
}

// `order::ranked`: `rk_in[..m]` ranked front first into `rk_out`, at the pixel (`mode` PIXEL)
// or at an order point. One order where the pairwise orders are one; else the weak orders
// yield, the later painted first among the free; where the strong orders cycle, 2 (`rank`), or,
// through cycles (`rank_sample`), the one in front of the most left first. Returns 0 one order,
// 1 weak, 2 strong.
fn rank(m: u32, mode: u32, through: bool) -> u32 {
    var len = 0u;
    for (var q = 0u; q < m; q++) {
        let i = lane(RK_IN, q);
        var at = len;
        for (var p = 0u; p < len; p++) {
            if (front_in(mode, i, lane(RK_OUT, p))) {
                at = p;
                break;
            }
        }
        for (var p = len; p > at; p--) {
            set_lane(RK_OUT, p, lane(RK_OUT, p - 1u));
        }
        set_lane(RK_OUT, at, i);
        len += 1u;
    }
    var one = true;
    for (var p = 0u; p < len && one; p++) {
        for (var q = p + 1u; q < len; q++) {
            if (!front_in(mode, lane(RK_OUT, p), lane(RK_OUT, q))) {
                one = false;
                break;
            }
        }
    }
    if (one) {
        return 0u;
    }
    var how = 1u;
    for (var q = 0u; q < m; q++) {
        set_lane(RK_LEFT, q, lane(RK_IN, q));
    }
    var left = m;
    var out = 0u;
    while (left > 0u) {
        var pick = NONE;
        var at = 0u;
        for (var q = 0u; q < left; q++) {
            let i = lane(RK_LEFT, q);
            var free = true;
            for (var r = 0u; r < left; r++) {
                let j = lane(RK_LEFT, r);
                if (j != i && strong_in(mode, j, i) && front_in(mode, j, i)) {
                    free = false;
                    break;
                }
            }
            if (free && (pick == NONE || painted(i, pick) == 0u)) {
                pick = i;
                at = q;
            }
        }
        if (pick == NONE) {
            if (!through) {
                return 2u;
            }
            how = 2u;
            var best = 0u;
            for (var q = 0u; q < left; q++) {
                let i = lane(RK_LEFT, q);
                var wins = 0u;
                for (var r = 0u; r < left; r++) {
                    let j = lane(RK_LEFT, r);
                    if (j != i && front_in(mode, i, j)) {
                        wins += 1u;
                    }
                }
                if (pick == NONE || wins > best || (wins == best && painted(i, pick) == 0u)) {
                    pick = i;
                    at = q;
                    best = wins;
                }
            }
        }
        set_lane(RK_OUT, out, pick);
        out += 1u;
        for (var q = at; q + 1u < left; q++) {
            set_lane(RK_LEFT, q, lane(RK_LEFT, q + 1u));
        }
        left -= 1u;
    }
    return how;
}

// Order point `k`'s rank of the ranked set's fragments covering it (`SampleRanks::rank`, through
// `order::rank_sample`), into `rk_out`; returns its length.
fn rank_point(k: u32) -> u32 {
    var m = 0u;
    for (var q = 0u; q < nr; q++) {
        let i = lane(RSET, q);
        if (cov8(i, k) != 0u) {
            set_lane(RK_IN, m, i);
            m += 1u;
        }
    }
    rank(m, k, true);
    return m;
}

// ---- end of the ordering step ----------------------------------------------------------------

fn rank_these(items: u32) {
    // items: 0 the pixel's order (`ord`), 1 every fragment in input order.
    if (items == 0u) {
        for (var q = 0u; q < no; q++) {
            set_lane(RSET, q, lane(ORD, q));
        }
        nr = no;
    } else {
        for (var q = 0u; q < n; q++) {
            set_lane(RSET, q, q);
        }
        nr = n;
    }
    ranked_samples = true;
}

fn is_shown(i: u32) -> bool {
    return ((shown[i / 32u] >> (i % 32u)) & 1u) != 0u;
}

// `SampleRanks::show`: the fragments some order point's rank puts in front of every fragment
// that hides the pixel (opaque and covering it whole, and with `tile_end` > `tile_start`, also the
// members of the unit `ord[tile_start..tile_end]`).
fn show(tile_start: u32, tile_end: u32) {
    for (var w = 0u; w < ROW_WORDS; w++) {
        shown[w] = 0u;
    }
    for (var k = 0u; k < 16u; k++) {
        let m = rank_point(k);
        for (var q = 0u; q < m; q++) {
            let i = lane(RK_OUT, q);
            shown[i / 32u] |= 1u << (i % 32u);
            var hides = covers_whole(i);
            for (var t = tile_start; t < tile_end; t++) {
                if (lane(ORD, t) == i) {
                    hides = true;
                }
            }
            if (hides) {
                break;
            }
        }
    }
}

// `SampleRanks::composite`: each order point composites its rank over the background, and the
// pixel is their mean.
fn composite_samples(bg: vec4<u32>) -> vec4<u32> {
    var sum = vec4<u32>(0u);
    for (var k = 0u; k < 16u; k++) {
        let m = rank_point(k);
        var px4 = bg;
        for (var q = m; q > 0u; q--) {
            let i = lane(RK_OUT, q - 1u);
            px4 = blend(unpack(F[i].colour), cov8(i, k), px4);
        }
        sum += px4;
    }
    return (sum + vec4<u32>(8u)) / 16u;
}

fn unit_mask(u: u32) -> u32 {
    var m = 0u;
    for (var q = lane(USTART, u); q < lane(UEND, u); q++) {
        let i = lane(ORD, q);
        if (is_area(i)) {
            return NONE;
        }
        m |= mask_of(i);
    }
    return m;
}

fn opaque_full(u: u32) -> bool {
    for (var q = lane(USTART, u); q < lane(UEND, u); q++) {
        if (!is_opaque(lane(ORD, q))) {
            return false;
        }
    }
    return unit_mask(u) == 0xffffu;
}

fn partial(u: u32) -> bool {
    let m = unit_mask(u);
    return m != NONE && m != 0xffffu;
}

// Whether every fragment of unit `u` is in front of every fragment of unit `v` at order point
// `k`, where both cover it.
fn before(u: u32, v: u32, k: u32) -> bool {
    for (var p = lane(USTART, u); p < lane(UEND, u); p++) {
        for (var q = lane(USTART, v); q < lane(UEND, v); q++) {
            let a = lane(ORD, p);
            let b = lane(ORD, q);
            let skip = !flat && (cov8(a, k) == 0u || cov8(b, k) == 0u);
            if (!skip && behind_at(a, b, k)) {
                return false;
            }
        }
    }
    return true;
}

struct Resolved {
    code: u32,
    colour: vec4<u32>,
}

// `composite::resolve_pixel_traced`, for `n` fragments over `bg`.
fn resolve(bg: vec4<u32>) -> Resolved {
    if (n == 1u) {
        if (covers_whole(0u)) {
            return Resolved(1u, unpack(F[0].colour));
        }
        return Resolved(2u, blend(unpack(F[0].colour), coverage8(0u), bg));
    }
    flat = true;
    for (var i = 1u; i < n; i++) {
        if (F[i].hash != F[0].hash || any(F[i].plane.xyz != F[0].plane.xyz)) {
            flat = false;
        }
    }
    pair_orders();
    ranked_samples = false;
    for (var q = 0u; q < n; q++) {
        set_lane(RK_IN, q, q);
    }
    let how = rank(n, PIXEL, false);
    if (how == 2u) {
        rank_these(1u);
        return Resolved(3u, composite_samples(bg));
    }
    no = n;
    for (var q = 0u; q < n; q++) {
        set_lane(ORD, q, lane(RK_OUT, q));
    }
    // Drop what an opaque fragment covering the pixel whole hides at every order point.
    var p = NONE;
    for (var q = 0u; q < no; q++) {
        if (covers_whole(lane(ORD, q))) {
            p = q;
            break;
        }
    }
    if (p != NONE) {
        if (flat) {
            no = p + 1u;
        } else {
            rank_these(0u);
            show(0u, 0u);
            var kept = 0u;
            for (var q = 0u; q < no; q++) {
                let f = lane(ORD, q);
                if (is_shown(f) || (F[f].cov == 0u && q < p)) {
                    set_lane(ORD, kept, f);
                    kept += 1u;
                }
            }
            no = kept;
        }
        if (no == 1u && covers_whole(lane(ORD, 0))) {
            return Resolved(1u, unpack(F[lane(ORD, 0)].colour));
        }
    }
    // Units: a run of one surface's mask fragments whose masks do not overlap is one.
    nu = 0u;
    var held = 0u;
    for (var q = 0u; q < no; q++) {
        let f = lane(ORD, q);
        var joins = false;
        if (nu > 0u && !is_area(f)) {
            let first = lane(ORD, lane(USTART, nu - 1u));
            joins = F[f].surface != 0u && F[f].surface == F[first].surface
                && source(f) == source(first) && !is_area(first) && (held & mask_of(f)) == 0u;
        }
        let m = select(mask_of(f), 0u, is_area(f));
        if (joins) {
            set_lane(UEND, nu - 1u, q + 1u);
            held |= m;
        } else {
            set_lane(USTART, nu, q);
            set_lane(UEND, nu, q + 1u);
            nu += 1u;
            held = m;
        }
    }
    // A merged opaque unit covering the pixel hides the units after it where every order point
    // puts them behind it (flat: always).
    for (var u = 0u; u < nu; u++) {
        if (lane(UEND, u) - lane(USTART, u) > 1u && opaque_full(u)) {
            var hidden = flat;
            if (!flat) {
                if (!ranked_samples) {
                    rank_these(0u);
                }
                show(lane(USTART, u), lane(UEND, u));
                hidden = true;
                for (var q = lane(UEND, u); q < no; q++) {
                    if (is_shown(lane(ORD, q))) {
                        hidden = false;
                    }
                }
            }
            if (hidden) {
                nu = u + 1u;
            }
            break;
        }
    }
    var partial_masks = 0u;
    var partial_area = false;
    for (var u = 0u; u < nu; u++) {
        if (partial(u)) {
            partial_masks += 1u;
        }
        let first = lane(ORD, lane(USTART, u));
        if (is_area(first) && !is_full(first)) {
            partial_area = true;
        }
    }
    if (partial_masks > 0u || partial_area) {
        for (var u = 0u; u < nu; u++) {
            if (partial(u)) {
                continue;
            }
            let first = F[lane(ORD, lane(USTART, u))].colour;
            for (var q = lane(USTART, u); q < lane(UEND, u); q++) {
                if (F[lane(ORD, q)].colour != first) {
                    partial_masks += 1u;
                    break;
                }
            }
        }
    }
    var one_order = partial_masks == 0u || (partial_masks == 1u && !partial_area);
    for (var k = 0u; k < 16u && one_order; k++) {
        for (var u = 0u; u < nu && one_order; u++) {
            for (var v = u + 1u; v < nu; v++) {
                if (!before(u, v, k)) {
                    one_order = false;
                    break;
                }
            }
        }
    }
    if (one_order) {
        var px4 = bg;
        for (var u = nu; u > 0u; u--) {
            let s = lane(USTART, u - 1u);
            let e = lane(UEND, u - 1u);
            if (e - s == 1u) {
                px4 = blend(unpack(F[lane(ORD, s)].colour), coverage8(lane(ORD, s)), px4);
            } else {
                var sum = vec4<u32>(0u);
                var count = 0u;
                for (var q = s; q < e; q++) {
                    let c = countOneBits(mask_of(lane(ORD, q)));
                    count += c;
                    sum += unpack(F[lane(ORD, q)].colour) * c;
                }
                let colour = (sum + vec4<u32>(count / 2u)) / count;
                let coverage = (countOneBits(unit_mask(u - 1u)) * 255u + 8u) / 16u;
                px4 = blend(colour, coverage, px4);
            }
        }
        return Resolved(2u, px4);
    }
    if (!ranked_samples) {
        rank_these(0u);
    }
    return Resolved(3u, composite_samples(bg));
}

// The input sequence's key of a fragment: the opaque pass first, then by producer, then by row.
fn sequence_key(f: Frag) -> u32 {
    let row = pool[f.rec * STRIDE + 1u] & 0x3fffffffu;
    return select(0u, 0x80000000u, (f.flags & PASS_TRANSPARENT) != 0u) | ((f.flags >> 24u) << 29u) | row;
}

fn load(i: u32, rec: u32) {
    let at = rec * STRIDE;
    let item = pool[at + 1u];
    let kind = item >> 30u;
    let row = item & 0x3fffffffu;
    var base = P.tri_base;
    if (kind == 1u) {
        base = P.layer_base;
    } else if (kind == 2u) {
        base = P.block_base;
    }
    let t = base + row * RES_WORDS;
    let tflags = table[t + 3u];
    var f: Frag;
    f.rec = rec;
    f.order = table[t];
    f.sub = select(table[t + 1u], pool[at + 2u], kind == KIND_BLOCK);
    f.surface = table[t + 2u];
    f.colour = pool[at + 3u];
    let mf = pool[at + 4u];
    f.flags = (kind << 24u) | (mf & (AREA | FULL)) | select(0u, OPAQUE, (f.colour >> 24u) == 255u)
        | select(0u, CURVE, (tflags & 2u) != 0u) | select(PASS_TRANSPARENT, 0u, (tflags & 1u) != 0u);
    if ((mf & AREA) != 0u) {
        if ((mf & FULL) != 0u) {
            f.cov = 0xffffu;
        } else {
            var bits = 0u;
            for (var k = 0u; k < 16u; k++) {
                let word = pool[at + 8u + k / 4u];
                if (((word >> (8u * (k % 4u))) & 255u) != 0u) {
                    bits |= 1u << k;
                }
            }
            f.cov = bits;
        }
    } else {
        f.cov = mf & 0xffffu;
    }
    f.plane = vec4<f32>(bitcast<f32>(table[t + 4u]), bitcast<f32>(table[t + 5u]),
        bitcast<f32>(table[t + 6u]), bitcast<f32>(table[t + 7u]));
    f.hash = table[t + 8u];
    F[i] = f;
}

fn report(code: u32, p: u32, count: u32) {
    loop {
        let r = atomicCompareExchangeWeak(&control[2], 0u, code);
        if (r.exchanged) {
            atomicStore(&control[3], p);
            atomicStore(&control[4], count);
            return;
        }
        if (r.old_value != 0u) {
            return;
        }
    }
}

@vertex
fn vs_full(@builtin(vertex_index) v: u32) -> @builtin(position) vec4<f32> {
    let x = f32((v << 1u) & 2u) * 2.0 - 1.0;
    let y = f32(v & 2u) * 2.0 - 1.0;
    return vec4<f32>(x, y, 0.0, 1.0);
}

@fragment
fn fs_resolve(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<u32> {
    let x = u32(pos.x);
    let y = u32(pos.y);
    let t = (y / 64u) * P.tiles_x + x / 64u;
    let m = member[t];
    var mine = false;
    if ((m & SPLIT) == 0u) {
        mine = m == P.batch;
    } else {
        mine = member[(m & ~SPLIT) + (y % 64u) * 64u + x % 64u] == P.batch;
    }
    // A batch whose list pass met the pool's bound is drawn again split: none of its lists is read.
    if (!mine || atomicLoad(&control[1]) != 0u) {
        discard;
    }
    let p = y * P.width + x;
    let count = pix[2u * p + 1u];
    if (count == 0u) {
        discard;
    }
    atomicMax(&control[8], count);
    if (count > N) {
        report(ERROR_BOUND, p, count);
        discard;
    }
    // The list, in the core's input sequence.
    var next = pix[2u * p];
    n = 0u;
    for (var i = 0u; i < count && next != 0u; i++) {
        let rec = next - 1u;
        load(n, rec);
        next = pool[rec * STRIDE];
        var at = n;
        let f = F[n];
        let key = sequence_key(f);
        while (at > 0u && sequence_key(F[at - 1u]) > key) {
            F[at] = F[at - 1u];
            at -= 1u;
        }
        F[at] = f;
        n += 1u;
    }
    // The opaque pass keeps the later of one point record's coincident blocks at one depth
    // (`composite::OpaquePass::add`, `repeats`).
    var kept = 0u;
    var last = NONE;
    for (var i = 0u; i < n; i++) {
        let f = F[i];
        let plain = source(i) == KIND_BLOCK && (f.flags & PASS_TRANSPARENT) == 0u && (f.flags & OPAQUE) != 0u;
        if (plain) {
            if (last != NONE) {
                let held = F[last];
                if (held.order == f.order && held.sub != f.sub && held.hash == f.hash
                    && all(held.plane == f.plane)) {
                    if (f.sub > held.sub) {
                        F[last] = f;
                    }
                    continue;
                }
            }
            last = kept;
        }
        F[kept] = f;
        kept += 1u;
    }
    n = kept;
    px = f32(x);
    py = f32(y);
    undecided = false;
    var unported = false;
    if (n > 1u) {
        for (var i = 0u; i < n; i++) {
            if ((F[i].flags & CURVE) != 0u) {
                unported = true;
            }
        }
    }
    let r = resolve(unpack(background[p]));
    var code = r.code;
    if (undecided) {
        code |= 0x100u;
        atomicAdd(&control[6], 1u);
    }
    if (unported) {
        code |= 0x200u;
        atomicAdd(&control[7], 1u);
    }
    classes[p] = code;
    return r.colour;
}
