// The resolve: one pixel's fragment list read whole and made its colour, as the core's
// `composite::resolve_pixel_traced` makes it (without labels, which the drawer refuses): the
// fast path, the coverage resolve over units, the sample resolve, each composited with Cairo's
// 8-bit "over" on encoded colour; and, asked for, the pixel's leaves as the core's contributor
// report finds them (`contributors::of_pixel_placed`), from the same draw.
//
// The list arrives in no order. The fragments are first put in the core's input sequence (the
// opaque pass, then the transparent; within each, meshes, paths, blocks; within each, ascending
// row), where one point's coincident plain fragments are coalesced as the opaque pass coalesces
// them.
//
// THE ORDERING STEP is everything between the marks below, a port of the core's: a fragment's
// depth at each order point and its bound (`composite::Depths::of`, `Producer::point_depths`,
// `plane_depths`, `composite::strokes_on_own_fills`), which depth a fragment is read at against
// which neighbour (`Depths::against`), the pair rules (`order::tied`, `coplanar_tied`,
// `within_term`, `lines`, `lines_term`, `near_parallel`, `own_layers`), and the pixel's and each
// order point's orders (`order::shared`, `Shared::decided`, `ranked`). Its arithmetic is the
// core's: every 64-bit float operation the core makes, in the core's order, on the core's own
// numbers from the table, in soft binary64 (`f64.wgsl`), so each decision is the core's bit for
// bit. A comparison is first tried in 32-bit floats with a bound on that evaluation's own error
// (`relation32`); only a comparison the bound decides is taken from it, the rest are made again
// in 64 bits.

struct Params {
    width: u32,
    height: u32,
    tiles_x: u32,
    batch: u32,
    // 0 the frame; MODE_LEAVES also each pixel's leaves into `out`; MODE_TRACE also what the
    // window's pixels read into `out`.
    mode: u32,
    // `out`'s words.
    out_words: u32,
    // The traced window, pixels `x0..x1` by `y0..y1`.
    wx0: u32,
    wy0: u32,
    wx1: u32,
    wy1: u32,
    // The table's words per chunk (`table.wgsl`'s `tw`).
    table_chunk: u32,
    // Where `work`'s scratch and rows regions start, and `pix`'s membership.
    scratch_at: u32,
    rows_at: u32,
    member_at: u32,
    // Where `work`'s fragment slots start, and how many it holds (the pool's records).
    frag_at: u32,
    slots: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
// Per pixel its list's head and count (`lists.wgsl`), then from word 2 * width * height, per
// pixel its resolve (0 background, 1 fast, 2 coverage, 3 sample) | its flags << 8; then from word
// P.member_at, the round's membership (`tiles::membership`): per tile its batch, or SPLIT and
// where its pixels' batches start (from P.member_at).
@group(0) @binding(1) var<storage, read_write> pix: array<u32>;
@group(0) @binding(2) var<storage, read_write> control: array<atomic<u32>>;
// Per pool record, in four regions: from word 0 the pool itself (STRIDE words a record, as the
// list pass wrote them); from P.scratch_at, SCRATCH_WORDS: its fragment's rows of the pixel's
// pairwise orders (in front, strong); for the first fragment of a leaf, the leaf's row of the
// contributor report's `before`; its word for each other fragment of the pixel, what `relation`
// read at each order point (REL_AT); its 16 depths (DEPTH_AT); from P.rows_at, ROWS_WORDS: at each
// order point, the curve segment its depth is read on (a stroke's), or the outline segment its
// fringe is read at (`outline.wgsl`; NONE: at the point itself); from P.frag_at, FRAG_WORDS: one
// fragment slot (below).
@group(0) @binding(3) var<storage, read_write> work: array<u32>;
// The leaves (LEAF_WORDS each) or the window's traces (TRACE_WORDS a pixel).
@group(0) @binding(4) var<storage, read_write> out: array<u32>;
// The table's chunks are bindings 5 to 8 (`table.wgsl`).

override STRIDE: u32 = 12u;

// The most fragments one pixel's resolve holds, N, is the drawer's constant (`LOOP_BOUND`), set
// at the top of this module when the drawer builds it. A shader's running time must be bounded,
// so a pixel holding more is refused by name, with its count: a ruled budget set by a nominal
// proxy of pair work (the pairs are ordered once each), not a bound on the whole resolve, whose
// rank and leaves' placement are cubic at worst, as the core's are (the drawer's `LOOP_BOUND`
// says which measured case reaches which). N bounds no memory of the
// invocation's own: every per-fragment value lives in storage, in regions sized per pool record
// (the scratch, the rows, the fragment slots), and the resolve's private and function memory is
// the same at any N (the drawer's unit test measures it as naga lays it out). N is even (a trace
// word holds two ranks) and below 0xffff (a lane holds an index, a count, or 0xffff for none).
const ROW_WORDS: u32 = (N + 31u) / 32u;
const PAIR_STRIDE: u32 = 2u * ROW_WORDS;
// Past the two tables and the leaves' `before` row: a word for each fragment `b` of the pixel,
// what the order read of the record's fragment against `b` at each order point both cover (bit
// `k`: one depth; bit `16 + k`: the lesser by `total_cmp`), and its 16 depths (64-bit).
const REL_AT: u32 = 3u * ROW_WORDS;
const DEPTH_AT: u32 = REL_AT + N;
const SCRATCH_WORDS: u32 = DEPTH_AT + 32u;
const ROWS_WORDS: u32 = 16u;
// A fragment slot: a `Frag` (12 words), then its place's seven index lanes and its shown bit, a
// 16-bit half each (4 words). A pixel's resolve takes `count` consecutive slots (`fbase`), counted
// out of `control[13]` for each batch; a batch's pixels hold at most its records together, so the
// region holds one slot a pool record.
const FRAG_WORDS: u32 = 16u;
const LANE_AT: u32 = 12u;
const SHOWN_LANE: u32 = 7u;
const LANE_NONE: u32 = 0xffffu;
const LEAF_WORDS: u32 = 4u;
// A traced pixel: its count, resolve, flat, a word spare; per fragment its order, sub, colour and
// the order points it covers, its depths' bound and its 16 depths (64-bit); each order point's
// rank of every fragment covering it, front first, 16 bits each (0xffff past its end); each
// fragment's rows of the pairwise orders.
// Last, RANK_WORDS: what the pixel's own resolve did in `rank` (`rk_*`, below), before the
// trace's ranks.
const RANK_WORDS: u32 = 8u;
const TRACE_WORDS: u32 = 4u + 38u * N + 8u * N + PAIR_STRIDE * N + RANK_WORDS;
const MODE_LEAVES: u32 = 1u;
const MODE_TRACE: u32 = 2u;
const SPLIT: u32 = 0x80000000u;
// Frag.flags: the fill whose depth a stroke takes (`strokes_on_own_fills`), 0xffff none; AREA,
// FULL as listed; OPAQUE; CURVE its depth along a curve; PASS_TRANSPARENT; FRINGE its depth read
// at its outline where an order point lies outside it; NEED_DEPTHS, DEPTHS_READ (below); its
// producer << 24.
const FILL_NONE: u32 = 0xffffu;
const FRINGE: u32 = 0x200000u;
const AREA: u32 = 0x10000u;
const FULL: u32 = 0x20000u;
const OPAQUE: u32 = 0x40000u;
const CURVE: u32 = 0x80000u;
const PASS_TRANSPARENT: u32 = 0x100000u;
const KIND_TRI: u32 = 0u;
const KIND_LAYER: u32 = 1u;
const KIND_BLOCK: u32 = 2u;
const ERROR_BOUND: u32 = 1u;
const ERROR_LEAVES: u32 = 4u;
const ERROR_SLOTS: u32 = 8u;
const PIXEL: u32 = 99u;

struct Frag {
    rec: u32,
    // Its row in its producer's table.
    row: u32,
    order: u32,
    sub: u32,
    surface: u32,
    flags: u32,
    // Bits 0..15: the order points it covers (its coverage there not zero); bits 16..31: those
    // where its depth is its own fill's (`strokes_on_own_fills`).
    cov: u32,
    colour: u32,
    // Its depths' bound (`Depths::err`) and its own share (`Fragment::own`), 64-bit.
    err: vec2<u32>,
    own: vec2<u32>,
}

// The pixel's fragments, in its slots (`FRAG_WORDS`) from word `fbase` of `work`.
var<private> fbase: u32;
var<private> n: u32;
var<private> pxu: u32;
var<private> pyu: u32;
var<private> flat: bool;
// Seven lanes, a 16-bit half of each fragment slot each: the pixel's order (`ORD`, `no` long);
// the fragments the sub-samples are ranked among, once ranked (`RSET`, `nr` long); a rank's
// output, what is left to rank, and its input; each unit's first and end place in the order (`nu`
// units). The leaves reuse them once the colour is made. Element `i` of a lane lives in slot `i`.
const ORD: u32 = 0u;
const RSET: u32 = 1u;
const RK_OUT: u32 = 2u;
const RK_LEFT: u32 = 3u;
const RK_IN: u32 = 4u;
const USTART: u32 = 5u;
const UEND: u32 = 6u;
var<private> no: u32;
var<private> nr: u32;
var<private> ranked_samples: bool;
var<private> nu: u32;
// What `rank` did for this pixel, for a trace (the cost of its paths, counted, not timed): its
// calls; those that found one order; the picks of its pick loop (one a removal); the candidates'
// scans of what is left (each a pair looked at); the picks through a strong cycle; and the
// calls that stopped at a strong cycle (`through` false). Counted only in the trace's own
// pipeline (`COUNT_RANKS` set when it is built): every other pipeline leaves it false, a
// constant of the pipeline, so its draws carry no counting; a trace's counts in another
// pipeline read 0.
override COUNT_RANKS: bool = false;
var<private> rk_calls: u32;
var<private> rk_one: u32;
var<private> rk_picks: u32;
var<private> rk_scans: u32;
var<private> rk_fallbacks: u32;
var<private> rk_cycle_exits: u32;

// Word `w` of slot `i`.
fn slot_word(i: u32, w: u32) -> u32 {
    return fbase + i * FRAG_WORDS + w;
}

fn lane(l: u32, i: u32) -> u32 {
    return (work[slot_word(i, LANE_AT + l / 2u)] >> (16u * (l % 2u))) & 0xffffu;
}

fn set_lane(l: u32, i: u32, v: u32) {
    let at = slot_word(i, LANE_AT + l / 2u);
    let shift = 16u * (l % 2u);
    work[at] = (work[at] & ~(0xffffu << shift)) | ((v & 0xffffu) << shift);
}

// Fragment `i`'s fields, read and written in its slot.
fn fr_rec(i: u32) -> u32 {
    return work[slot_word(i, 0u)];
}

fn fr_row(i: u32) -> u32 {
    return work[slot_word(i, 1u)];
}

fn fr_order(i: u32) -> u32 {
    return work[slot_word(i, 2u)];
}

fn fr_sub(i: u32) -> u32 {
    return work[slot_word(i, 3u)];
}

fn fr_surface(i: u32) -> u32 {
    return work[slot_word(i, 4u)];
}

fn fr_flags(i: u32) -> u32 {
    return work[slot_word(i, 5u)];
}

fn fr_cov(i: u32) -> u32 {
    return work[slot_word(i, 6u)];
}

fn fr_colour(i: u32) -> u32 {
    return work[slot_word(i, 7u)];
}

fn fr_err(i: u32) -> vec2<u32> {
    return vec2<u32>(work[slot_word(i, 8u)], work[slot_word(i, 9u)]);
}

fn fr_own(i: u32) -> vec2<u32> {
    return vec2<u32>(work[slot_word(i, 10u)], work[slot_word(i, 11u)]);
}

fn fw_flags(i: u32, v: u32) {
    work[slot_word(i, 5u)] = v;
}

fn fw_cov(i: u32, v: u32) {
    work[slot_word(i, 6u)] = v;
}

fn fw_err(i: u32, v: vec2<u32>) {
    work[slot_word(i, 8u)] = v.x;
    work[slot_word(i, 9u)] = v.y;
}

fn fw_own(i: u32, v: vec2<u32>) {
    work[slot_word(i, 10u)] = v.x;
    work[slot_word(i, 11u)] = v.y;
}

fn frag_get(i: u32) -> Frag {
    var f: Frag;
    f.rec = fr_rec(i);
    f.row = fr_row(i);
    f.order = fr_order(i);
    f.sub = fr_sub(i);
    f.surface = fr_surface(i);
    f.flags = fr_flags(i);
    f.cov = fr_cov(i);
    f.colour = fr_colour(i);
    f.err = fr_err(i);
    f.own = fr_own(i);
    return f;
}

fn frag_put(i: u32, f: Frag) {
    work[slot_word(i, 0u)] = f.rec;
    work[slot_word(i, 1u)] = f.row;
    work[slot_word(i, 2u)] = f.order;
    work[slot_word(i, 3u)] = f.sub;
    work[slot_word(i, 4u)] = f.surface;
    fw_flags(i, f.flags);
    fw_cov(i, f.cov);
    work[slot_word(i, 7u)] = f.colour;
    fw_err(i, f.err);
    fw_own(i, f.own);
}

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
    return (fr_flags(i) & AREA) != 0u;
}

fn is_full(i: u32) -> bool {
    return (fr_flags(i) & FULL) != 0u;
}

fn is_opaque(i: u32) -> bool {
    return (fr_flags(i) & OPAQUE) != 0u;
}

fn covers_whole(i: u32) -> bool {
    return is_opaque(i) && is_full(i);
}

fn source(i: u32) -> u32 {
    return fr_flags(i) >> 24u;
}

fn covers(i: u32, k: u32) -> bool {
    return ((fr_cov(i) >> k) & 1u) != 0u;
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
    let word = work[fr_rec(i) * STRIDE + 8u + k / 4u];
    return (word >> (8u * (k % 4u))) & 255u;
}

// Its 8-bit coverage of the whole pixel (`Fragment::coverage8`).
fn coverage8(i: u32) -> u32 {
    if (!is_area(i)) {
        return (countOneBits(fr_cov(i) & 0xffffu) * 255u + 8u) / 16u;
    }
    return coverage_byte(work[fr_rec(i) * STRIDE + 7u]);
}

fn mask_of(i: u32) -> u32 {
    return fr_cov(i) & 0xffffu;
}

// `order::painted`: 0 when `a` is drawn later (in front), 2 when earlier, 1 when one place.
fn painted(a: u32, b: u32) -> u32 {
    if (fr_order(a) != fr_order(b)) {
        return select(2u, 0u, fr_order(a) > fr_order(b));
    }
    if (fr_sub(a) != fr_sub(b)) {
        return select(2u, 0u, fr_sub(a) > fr_sub(b));
    }
    return 1u;
}

// ---- THE ORDERING STEP ----------------------------------------------------------------------

// Fragment `i`'s item row in the table, its path layer's extra row, its identities, shares and
// flat record.
fn item(i: u32) -> u32 {
    return th(source(i)) + fr_row(i) * RES_WORDS;
}

fn lx_of(i: u32) -> u32 {
    return th(H_LX) + fr_row(i) * LX_WORDS;
}

fn is_path(i: u32) -> bool {
    return source(i) == KIND_LAYER;
}

fn ident(i: u32, s: u32) -> u32 {
    return tw(item(i) + 12u + s);
}

fn snap_of(i: u32) -> vec2<u32> {
    return td(item(i) + 16u);
}

fn wide_of(i: u32) -> vec2<u32> {
    return td(item(i) + 18u);
}

fn record_of(i: u32) -> u32 {
    return tw(item(i) + 20u);
}

fn fill_of(i: u32) -> u32 {
    return fr_flags(i) & FILL_NONE;
}

fn rows_at(i: u32, k: u32) -> u32 {
    return work[P.rows_at + fr_rec(i) * ROWS_WORDS + k];
}

// `composite::shared_identity`: where in `a`'s identities lies the first one `b` holds too; NONE.
fn shared_identity(a: u32, b: u32) -> u32 {
    for (var s = 0u; s < 4u; s++) {
        let p = ident(a, s);
        if (p != 0u && (p == ident(b, 0u) || p == ident(b, 1u) || p == ident(b, 2u) || p == ident(b, 3u))) {
            return s;
        }
    }
    return NONE;
}

// `order::one_plane`.
fn one_plane(a: u32, b: u32) -> bool {
    return shared_identity(a, b) != NONE;
}

// `order::own_layers`: one path's fill and one of its own strokes.
fn own_layers(a: u32, b: u32) -> bool {
    return is_path(a) && is_path(b) && fr_order(a) == fr_order(b) && fr_sub(a) / 3u == fr_sub(b) / 3u
        && fr_sub(a) != fr_sub(b) && (fr_sub(a) % 3u == 1u || fr_sub(b) % 3u == 1u);
}

// Order point `k`'s coordinates, 64-bit, as `composite::sample_point` makes them (16: the
// pixel's centre).
fn spx(k: u32) -> vec2<u32> {
    return sample_x(pxu, k);
}

fn spy(k: u32) -> vec2<u32> {
    return sample_y(pyu, k);
}

// `x + 1.0`, `y + 1.0` of the pixel, where `Depths` reads a plane's rounding.
fn corner_x() -> vec2<u32> {
    return d_from_u32(pxu + 1u);
}

fn corner_y() -> vec2<u32> {
    return d_from_u32(pyu + 1u);
}

// Fragment `i`'s depth at order point `k` as its producer reads it (`Depths::of`): along its
// curve at the segment its read found (`Producer::point_depths`, `curve.wgsl`); for a sloped
// fill at its fringe, its plane at the outline's nearest point (`path::fringe_depths`);
// elsewhere its plane (`Depths::of_plane`).
fn base_depth(i: u32, k: u32) -> vec2<u32> {
    if ((fr_flags(i) & CURVE) != 0u) {
        return d_add(curve_key(rows_at(i, k), pxu, pyu, k), D_ZERO);
    }
    let t = item(i);
    let a = td(t + 4u);
    let b = td(t + 6u);
    let c = td(t + 8u);
    if ((fr_flags(i) & FRINGE) != 0u) {
        let code = rows_at(i, k);
        if (code != NONE) {
            let q = outline_point(code, D2(spx(k), spy(k)));
            return d_add(plane_at(a, b, c, q.x, q.y), D_ZERO);
        }
        return d_add(plane_at(a, b, c, spx(k), spy(k)), D_ZERO);
    }
    if (d_eq(b, D_ZERO) && d_eq(c, D_ZERO)) {
        return d_add(a, D_ZERO);
    }
    return plane_at(a, b, c, spx(k), spy(k));
}

// Its depth at `k` as the order reads it against a fragment it shares no plane with: its own,
// or its own fill's where `strokes_on_own_fills` took that.
fn own_depth(i: u32, k: u32) -> vec2<u32> {
    return stored_depth(select(i, fill_of(i), ((fr_cov(i) >> (16u + k)) & 1u) != 0u), k);
}

// `base_depth` as `setup` stored it, in the fragment's scratch.
fn depth_word(i: u32, k: u32) -> u32 {
    return fr_rec(i) * SCRATCH_WORDS + DEPTH_AT + 2u * k;
}

fn stored_depth(i: u32, k: u32) -> vec2<u32> {
    let w = depth_word(i, k);
    return vec2<u32>(work[P.scratch_at + w], work[P.scratch_at + w + 1u]);
}

// Where `a` is read against `b` on a plane both lie on (`Depths::against`): its path layer's
// key on the first identity of its own that `b` lies on too, where it has one (its row in
// H_ON_PLANE, `Producer::plane_depths`); NONE: its own depths.
fn against_row(a: u32, b: u32) -> u32 {
    if (!is_path(a)) {
        return NONE;
    }
    let s = shared_identity(a, b);
    if (s == NONE) {
        return NONE;
    }
    let lx = lx_of(a);
    let bits = tw(lx + 1u) >> 4u;
    if (((bits >> s) & 1u) == 0u) {
        return NONE;
    }
    return th(H_ON_PLANE) + (tw(lx + 15u) + countOneBits(bits & ((1u << s) - 1u))) * 8u;
}

struct Read {
    d: vec2<u32>,
    e: vec2<u32>,
}

// `a`'s depth at `k` and its bound, as read against `b` (`Depths::against`).
fn read_against(a: u32, b: u32, k: u32) -> Read {
    let row = against_row(a, b);
    if (row != NONE) {
        let pa = td(row);
        let pb = td(row + 2u);
        let pc = td(row + 4u);
        return Read(d_add(plane_at(pa, pb, pc, spx(k), spy(k)), D_ZERO),
            d_add(td(row + 6u), read_error(pa, pb, pc, corner_x(), corner_y())));
    }
    return Read(own_depth(a, k), fr_err(a));
}

// `order::tied`.
fn tied(a: vec2<u32>, ea: vec2<u32>, b: vec2<u32>, eb: vec2<u32>) -> bool {
    return d_eq(a, b) || (d_is_finite(a) && d_is_finite(b) && d_le(d_abs(d_sub(a, b)), d_add(ea, eb)));
}

// `within_term`'s and `lines_term`'s `reach`: `e + (|d| + e) share`.
fn reach(d: vec2<u32>, e: vec2<u32>, share: vec2<u32>) -> vec2<u32> {
    return d_add(e, d_mul(d_add(d_abs(d), e), share));
}

// `within_term`'s share of `f` against `other`: its `wide` where both carry one, else its `snap`.
fn share_of(f: u32, other: u32) -> vec2<u32> {
    if (d_ge(wide_of(f), D_ZERO) && d_ge(wide_of(other), D_ZERO)) {
        return wide_of(f);
    }
    return snap_of(f);
}

// `order::lines`.
fn lines(a: u32, b: u32) -> bool {
    return d_ge(fr_own(a), D_ZERO) && d_ge(fr_own(b), D_ZERO) && !one_plane(a, b);
}

// `order::near_parallel`, as `depth::tested` runs it: the lower handle first.
fn near_parallel(a: u32, b: u32) -> bool {
    let ha = record_of(a) - 1u;
    let hb = record_of(b) - 1u;
    return near_parallel_records(min(ha, hb), max(ha, hb));
}

// `order::coplanar_tied`: on one plane, `within_term`; for two lines, `lines_term`; for two
// records, `within_term` and `near_parallel`. The terms are one test, `tied` of the two reaches,
// written once: each copy of a 64-bit test is a copy of its arithmetic in the compiled shader.
fn coplanar_tied(a: u32, ra: Read, b: u32, rb: Read) -> bool {
    var term = 0u;
    if (one_plane(a, b)) {
        term = 1u;
    } else if (lines(a, b)) {
        term = 2u;
    } else if (record_of(a) != 0u && record_of(b) != 0u) {
        term = 3u;
    }
    if (term == 0u) {
        return false;
    }
    // `order::within_term`: a share that is not finite ties the two.
    var sa = share_of(a, b);
    var sb = share_of(b, a);
    var within = !(d_is_finite(sa) && d_is_finite(sb));
    if (term == 2u) {
        sa = fr_own(a);
        sb = fr_own(b);
        within = false;
    }
    let t = within || tied(ra.d, reach(ra.d, ra.e, sa), rb.d, reach(rb.d, rb.e, sb));
    if (term == 3u) {
        return t && near_parallel(a, b);
    }
    return t;
}

// What `order::shared` reads of `a` against `b` at an order point both cover: R_TIE where they
// are one depth (`tied`, `coplanar_tied`); R_A_NEARER where `a`'s depth is the less; R_A_LESS and
// R_A_GREATER `total_cmp`'s order of the two (what `order::ordered` reads where depth decides).
const R_TIE: u32 = 1u;
const R_A_NEARER: u32 = 2u;
const R_A_LESS: u32 = 4u;
const R_A_GREATER: u32 = 8u;
const R_UNKNOWN: u32 = 0x80000000u;

// The 32-bit tier's verdicts as `orders` keeps them for `pair_orders`, two bits an order point:
// 0 open, 1 R_TIE, 2 R_A_NEARER | R_A_LESS, 3 R_A_GREATER (what `relation32` returns).
fn quick_code(r: u32) -> u32 {
    if (r == R_TIE) {
        return 1u;
    }
    if ((r & R_A_LESS) != 0u) {
        return 2u;
    }
    return select(0u, 3u, r == R_A_GREATER);
}

fn quick_relation(c: u32) -> u32 {
    if (c == 1u) {
        return R_TIE;
    }
    return select(R_A_GREATER, R_A_NEARER | R_A_LESS, c == 2u);
}

// `relation` in 64 bits, where the 32-bit tier left it open: the two fragments' depths are read,
// `orders` having marked both when it took the 32-bit verdict.
fn relation(a: u32, b: u32, k: u32) -> u32 {
    var reads: array<Read, 2>;
    for (var s = 0u; s < 2u; s++) {
        reads[s] = read_against(select(a, b, s == 1u), select(b, a, s == 1u), k);
    }
    let ra = reads[0];
    let rb = reads[1];
    var r = 0u;
    if (tied(ra.d, ra.e, rb.d, rb.e) || coplanar_tied(a, ra, b, rb)) {
        r = R_TIE;
    }
    if (d_lt(ra.d, rb.d)) {
        r |= R_A_NEARER;
    }
    let c = d_total_cmp(ra.d, rb.d);
    if (c < 0) {
        r |= R_A_LESS;
    } else if (c > 0) {
        r |= R_A_GREATER;
    }
    return r;
}

// Whether `a`'s depth at `k` against `b` is its item's plane read at the point: no curve, no
// fringe there, not its fill's, no plane row against `b`.
fn plain_read(a: u32, b: u32, k: u32) -> bool {
    let f = fr_flags(a);
    if ((f & CURVE) != 0u || ((fr_cov(a) >> (16u + k)) & 1u) != 0u) {
        return false;
    }
    if ((f & FRINGE) != 0u && rows_at(a, k) != NONE) {
        return false;
    }
    return against_row(a, b) == NONE;
}

// The 32-bit tier: `relation` where its 32-bit evaluation decides it, else R_UNKNOWN. Two depths
// read on one plane's identical coefficients are one depth (`tied`'s `a == b`). Otherwise each
// depth is read in 32 bits from its plane's coefficients as 32-bit floats (`v`), the order
// point's coordinates exact; `v` lies within `E = 2^-20 (|a| + |b x| + |c y|) + 2^-100` of the
// 64-bit read (the coefficients' conversion, `2^-24` of each term; the 32-bit evaluation's own
// roundings, `3 2^-24`; the 64-bit read's, `3 2^-53`; and a flushed subnormal, below `2^-126`).
// The pair is one depth in the core only where `|da - db|` is at most `ea + eb` (`tied`) or the
// reaches of `coplanar_tied`'s term, each at most `e + (|d| + e) s` with `s` the share that
// applies (`snap` or `wide`, `own` for `lines`); where `|va - vb|` less both `E`s exceeds the
// largest of those, read from above, by a margin past the 32-bit rounding of the test itself,
// the two are not one depth, and `va < vb` is `da < db`. A share that is not finite, and any
// coefficient or bound that is not a finite 32-bit float, leave it to the 64-bit tier.
// A 64-bit float's magnitude, rounded up to a 32-bit float.
fn mag_up(v: vec2<u32>) -> f32 {
    return max(abs(d_to_f32_up(v)), abs(d_to_f32_down(v)));
}

// Whether a 32-bit float's encoding is finite with magnitude below 2^e, and a 64-bit float's: read
// from the words, before any arithmetic, because WGSL may assume float arithmetic finite.
fn f32_below(w: u32, e: u32) -> bool {
    return ((w >> 23u) & 0xffu) < 127u + e;
}

fn f64_below(v: vec2<u32>, e: u32) -> bool {
    return ((v.y >> 20u) & 0x7ffu) < 1023u + e;
}

// The 32-bit tier runs only on operands whose every intermediate stays finite with room: plane
// coefficients below 2^40 (with x, y below 2^14 each term is below 2^54, each read below 2^56),
// bounds below 2^40, shares below 2^20 (so T stays below 2^79 and the gap below 2^58); anything
// else, an infinite key or an unbounded share among them, goes to the 64-bit tier.
fn relation32(a: u32, b: u32, k: u32) -> u32 {
    if (!plain_read(a, b, k) || !plain_read(b, a, k)) {
        return R_UNKNOWN;
    }
    let ta = item(a);
    let tb = item(b);
    if (tw(ta + 4u) == tw(tb + 4u) && tw(ta + 5u) == tw(tb + 5u)
        && tw(ta + 6u) == tw(tb + 6u) && tw(ta + 7u) == tw(tb + 7u)
        && tw(ta + 8u) == tw(tb + 8u) && tw(ta + 9u) == tw(tb + 9u)
        && d_is_finite(td(ta + 4u)) && d_is_finite(td(ta + 6u)) && d_is_finite(td(ta + 8u))) {
        return R_TIE;
    }
    let wa = vec3<u32>(tw(ta + 21u), tw(ta + 22u), tw(ta + 23u));
    let wb = vec3<u32>(tw(tb + 21u), tw(tb + 22u), tw(tb + 23u));
    if (!(f32_below(wa.x, 40u) && f32_below(wa.y, 40u) && f32_below(wa.z, 40u)
        && f32_below(wb.x, 40u) && f32_below(wb.y, 40u) && f32_below(wb.z, 40u)
        && f64_below(fr_err(a), 40u) && f64_below(fr_err(b), 40u)
        && (fr_err(a).y >> 31u) == 0u && (fr_err(b).y >> 31u) == 0u)) {
        return R_UNKNOWN;
    }
    // The shares that can apply (`coplanar_tied`'s terms), read only where finite and bounded.
    var sa = 0.0;
    var sb = 0.0;
    if (one_plane(a, b) || (record_of(a) != 0u && record_of(b) != 0u)) {
        let ha = share_of(a, b);
        let hb = share_of(b, a);
        if (!(f64_below(ha, 20u) && f64_below(hb, 20u))) {
            return R_UNKNOWN;
        }
        sa = mag_up(ha);
        sb = mag_up(hb);
    }
    if (d_ge(fr_own(a), D_ZERO) && d_ge(fr_own(b), D_ZERO)) {
        if (!(f64_below(fr_own(a), 20u) && f64_below(fr_own(b), 20u))) {
            return R_UNKNOWN;
        }
        sa = max(sa, mag_up(fr_own(a)));
        sb = max(sb, mag_up(fr_own(b)));
    }
    let x = f32(pxu * 32u + SAMPLE_X32[k]) * 0.03125;
    let y = f32(pyu * 32u + SAMPLE_Y32[k]) * 0.03125;
    let pa = bitcast<vec3<f32>>(wa);
    let pb = bitcast<vec3<f32>>(wb);
    let ma = abs(pa.x) + abs(pa.y * x) + abs(pa.z * y);
    let mb = abs(pb.x) + abs(pb.y * x) + abs(pb.z * y);
    let va = pa.x + pa.y * x + pa.z * y;
    let vb = pb.x + pb.y * x + pb.z * y;
    let big_a = ma * 9.5367431640625e-7 + 7.888609052210118e-31;
    let big_b = mb * 9.5367431640625e-7 + 7.888609052210118e-31;
    let ea = d_to_f32_up(fr_err(a));
    let eb = d_to_f32_up(fr_err(b));
    let t = ea + eb + (abs(va) + big_a + ea) * sa + (abs(vb) + big_b + eb) * sb;
    let gap = abs(va - vb) * (1.0 - 2.384185791015625e-7) - (big_a + big_b);
    if (gap > t * (1.0 + 3.814697265625e-6) + 7.52316384526264e-37) {
        if (va < vb) {
            return R_A_NEARER | R_A_LESS;
        }
        return R_A_GREATER;
    }
    return R_UNKNOWN;
}

// `order::at_sample` of `a` against `b` at `k` (0 in front, 1 equal, 2 behind), both covering it:
// paint order where weak (`weak_at`: own layers, one depth), else `total_cmp`'s.
// `relation` as `pair_orders` stored it: `a`'s word for `b`.
fn rel_word(a: u32, b: u32) -> u32 {
    return fr_rec(a) * SCRATCH_WORDS + REL_AT + b;
}

fn at_sample(a: u32, b: u32, k: u32) -> u32 {
    let r = work[P.scratch_at + rel_word(a, b)];
    if (own_layers(a, b) || ((r >> k) & 1u) != 0u) {
        return painted(a, b);
    }
    if (((r >> (16u + k)) & 1u) != 0u) {
        return 0u;
    }
    return select(1u, 2u, ((work[P.scratch_at + rel_word(b, a)] >> (16u + k)) & 1u) != 0u);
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

// `order::strong_at`.
fn strong_at(a: u32, b: u32, k: u32) -> bool {
    if (flat) {
        return false;
    }
    return covers(a, k) && covers(b, k) && !own_layers(a, b) && ((work[P.scratch_at + rel_word(a, b)] >> k) & 1u) == 0u;
}

// The pixel's pairwise orders, in the scratch region of each fragment's record: row `a` (at
// `a`'s record) holds bit `b` where `a` is in front of `b` (table 0), and where depth decided that
// pair (table 1).
fn pair_word(table_: u32, a: u32, b: u32) -> u32 {
    return fr_rec(a) * SCRATCH_WORDS + table_ * ROW_WORDS + b / 32u;
}

fn bit_of(table_: u32, a: u32, b: u32) -> bool {
    return ((work[P.scratch_at + pair_word(table_, a, b)] >> (b % 32u)) & 1u) != 0u;
}

fn set_bit(table_: u32, a: u32, b: u32) {
    let w = pair_word(table_, a, b);
    work[P.scratch_at + w] |= 1u << (b % 32u);
}

// Each pair's order at the pixel (`order::shared`, `Shared::decided`): flat, paint order;
// otherwise from the order points both cover: paint order between a path's fill and its own
// stroke, depth where every one that is not a tie agrees, the majority where they disagree,
// paint order where none decides.
// Each pair's relation at each order point both cover is decided once: by the 32-bit tier in
// `orders`, whose verdict waits in `b`'s word for `a` (a < b), else here in 64 bits on the depths
// `orders` read for that verdict; then kept (`rel_word`) for the order points' ranks.
fn pair_orders() {
    var exact = 0u;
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
    // The frame's count in two words, the low one's carry into the high (`control[11]`).
    if (exact > 0u && atomicAdd(&control[10], exact) > 0xffffffffu - exact) {
        atomicAdd(&control[11], 1u);
    }
}

// What the order reads of each fragment before any pair (`Depths::of`, then
// `strokes_on_own_fills`): its own share, its depths' bound, and where its depths do not come
// from its plane at the point, which curve or outline segment gives each (`rows`).
fn setup() {
    let cx = corner_x();
    let cy = corner_y();
    for (var i = 0u; i < n; i++) {
        fw_flags(i, fr_flags(i) | FILL_NONE);
        fw_own(i, D_NEG_INF);
        if (is_path(i)) {
            fw_own(i, td(lx_of(i) + 4u));
        }
        if ((fr_flags(i) & CURVE) != 0u) {
            // `path::own_at`, `Producer::point_depths` along the curve.
            fw_own(i, curve_own(fr_row(i), pxu, pyu));
            let r = curve_read(fr_row(i), pxu, pyu);
            for (var k = 0u; k < 16u; k++) {
                work[P.rows_at + fr_rec(i) * ROWS_WORDS + k] = r.seg[k];
            }
            fw_err(i, r.err);
            continue;
        }
        let t = item(i);
        let a = td(t + 4u);
        let b = td(t + 6u);
        let c = td(t + 8u);
        let e = td(t + 10u);
        var inside = 0xffffu;
        if (is_path(i) && !(d_eq(b, D_ZERO) && d_eq(c, D_ZERO))) {
            // `scanline::mask`, read from the layer's 64-bit edges as the core reads it (the list
            // pass's 32-bit winding may round an edge onto an order point).
            inside = mask64(lx_of(i), pxu, pyu);
        }
        if (inside != 0xffffu) {
            // `path::fringe_depths`: at an order point outside its outline (the exact
            // point-in-outline test), the plane at the outline's nearest point; the bound the
            // plane's own and the most any read rounds.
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
            continue;
        }
        // `Depths::of_plane`.
        fw_err(i, d_add(e, read_error(a, b, c, cx, cy)));
    }
}

// `composite::strokes_on_own_fills`: where a stroke drawn after its fill and the fill both cover
// an order point, the stroke takes the nearer of the two depths there.
fn strokes_on_own_fills() {
    for (var j = 0u; j < n; j++) {
        if (!is_path(j) || fr_sub(j) % 3u != 1u) {
            continue;
        }
        for (var i = 0u; i < n; i++) {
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
}

// Whether every fragment's depths, and every plane row it has, equal the first fragment's at
// every order point (`resolve_pixel_traced`'s `flat`): paint order then decides every pair.
fn flat_pixel() -> bool {
    var first: array<vec2<u32>, 16>;
    for (var k = 0u; k < 16u; k++) {
        first[k] = own_depth(0u, k);
    }
    for (var i = 0u; i < n; i++) {
        for (var k = 0u; k < 16u; k++) {
            if (!d_eq(own_depth(i, k), first[k])) {
                return false;
            }
        }
        if (!is_path(i)) {
            continue;
        }
        let lx = lx_of(i);
        let bits = tw(lx + 1u) >> 4u;
        for (var s = 0u; s < 4u; s++) {
            if (((bits >> s) & 1u) == 0u) {
                continue;
            }
            let row = th(H_ON_PLANE) + (tw(lx + 15u) + countOneBits(bits & ((1u << s) - 1u))) * 8u;
            for (var k = 0u; k < 16u; k++) {
                let d = d_add(plane_at(td(row), td(row + 2u), td(row + 4u), spx(k), spy(k)), D_ZERO);
                if (!d_eq(d, first[k])) {
                    return false;
                }
            }
        }
    }
    return true;
}

// Each fragment's depths are read in 64 bits only where a decision needs them (`F.flags`
// NEED_DEPTHS, then DEPTHS_READ, `scratch` at `depth_word`): the fill and stroke pairs of
// `strokes_on_own_fills`; every fragment where the 32-bit tier cannot tell whether the pixel is
// flat; the two of a pair at an order point both cover where the 32-bit tier leaves their
// relation open; every fragment of a traced pixel. One loop reads them after each step that marks
// them, from one call of `base_depth`.
const NEED_DEPTHS: u32 = 0x400000u;
const DEPTHS_READ: u32 = 0x800000u;

fn need(i: u32) {
    fw_flags(i, fr_flags(i) | NEED_DEPTHS);
}

// Whether the pixel is flat as the 32-bit tier reads it: 0 not (two own depths differ at an order
// point beyond both bounds), 1 flat (every fragment's depths read on the first's identical plane,
// none on a plane row), 2 open.
fn flat_quick() -> u32 {
    var open = false;
    for (var i = 0u; i < n; i++) {
        if (is_path(i) && (tw(lx_of(i) + 1u) >> 4u) != 0u) {
            open = true;
        }
        if (i == 0u) {
            continue;
        }
        for (var k = 0u; k < 16u; k++) {
            let r = relation32(0u, i, k);
            if (r == R_UNKNOWN) {
                open = true;
            } else if (r != R_TIE) {
                return 0u;
            }
        }
    }
    return select(1u, 2u, open);
}

// The order's reads before the resolve: `strokes_on_own_fills`, `flat`, and the pairwise orders.
fn orders(tracing: bool) {
    flat = false;
    var flat_state = 2u;
    for (var step = 0u; step < 3u; step++) {
        if (step == 0u) {
            for (var j = 0u; j < n; j++) {
                for (var i = 0u; i < n; i++) {
                    if (tracing || (is_path(j) && fr_sub(j) % 3u == 1u && fr_sub(i) >= fr_sub(j) && own_layers(i, j))) {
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
                // The 32-bit tier's one verdict on each pair at each order point both cover, kept
                // for `pair_orders`; a pair it leaves open has both depths read below.
                for (var a = 0u; a < n; a++) {
                    for (var b = a + 1u; b < n; b++) {
                        var quick = 0u;
                        for (var k = 0u; k < 16u; k++) {
                            if (covers(a, k) && covers(b, k)) {
                                let c = quick_code(relation32(a, b, k));
                                quick |= c << (2u * k);
                                if (c == 0u) {
                                    need(a);
                                    need(b);
                                }
                            }
                        }
                        work[P.scratch_at + rel_word(b, a)] = quick;
                    }
                }
            }
        }
        for (var i = 0u; i < n; i++) {
            if ((fr_flags(i) & (NEED_DEPTHS | DEPTHS_READ)) != NEED_DEPTHS) {
                continue;
            }
            for (var k = 0u; k < 16u; k++) {
                let d = base_depth(i, k);
                let w = depth_word(i, k);
                work[P.scratch_at + w] = d.x;
                work[P.scratch_at + w + 1u] = d.y;
            }
            fw_flags(i, fr_flags(i) | DEPTHS_READ);
        }
    }
    if (n > 1u) {
        pair_orders();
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
    if (COUNT_RANKS) { rk_calls += 1u; }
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
        if (COUNT_RANKS) { rk_one += 1u; }
        return 0u;
    }
    var how = 1u;
    for (var q = 0u; q < m; q++) {
        set_lane(RK_LEFT, q, lane(RK_IN, q));
    }
    var left = m;
    var out = 0u;
    while (left > 0u) {
        if (COUNT_RANKS) { rk_picks += 1u; }
        var pick = NONE;
        var at = 0u;
        for (var q = 0u; q < left; q++) {
            let i = lane(RK_LEFT, q);
            var free = true;
            for (var r = 0u; r < left; r++) {
                if (COUNT_RANKS) { rk_scans += 1u; }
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
                if (COUNT_RANKS) { rk_cycle_exits += 1u; }
                return 2u;
            }
            if (COUNT_RANKS) { rk_fallbacks += 1u; }
            how = 2u;
            var best = 0u;
            for (var q = 0u; q < left; q++) {
                let i = lane(RK_LEFT, q);
                var wins = 0u;
                for (var r = 0u; r < left; r++) {
                    if (COUNT_RANKS) { rk_scans += 1u; }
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
    return lane(SHOWN_LANE, i) != 0u;
}

// `SampleRanks::show`: the fragments some order point's rank puts in front of every fragment
// that hides the pixel (opaque and covering it whole, and with `tile_end` > `tile_start`, also the
// members of the unit `ord[tile_start..tile_end]`).
fn show(tile_start: u32, tile_end: u32) {
    for (var i = 0u; i < n; i++) {
        set_lane(SHOWN_LANE, i, 0u);
    }
    for (var k = 0u; k < 16u; k++) {
        let m = rank_point(k);
        for (var q = 0u; q < m; q++) {
            let i = lane(RK_OUT, q);
            set_lane(SHOWN_LANE, i, 1u);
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
            px4 = blend(unpack(fr_colour(i)), cov8(i, k), px4);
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
            return Resolved(1u, unpack(fr_colour(0)));
        }
        return Resolved(2u, blend(unpack(fr_colour(0)), coverage8(0u), bg));
    }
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
                if (is_shown(f) || (mask_of(f) == 0u && q < p)) {
                    set_lane(ORD, kept, f);
                    kept += 1u;
                }
            }
            no = kept;
        }
        if (no == 1u && covers_whole(lane(ORD, 0))) {
            return Resolved(1u, unpack(fr_colour(lane(ORD, 0))));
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
            joins = fr_surface(f) != 0u && fr_surface(f) == fr_surface(first)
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
            let first = fr_colour(lane(ORD, lane(USTART, u)));
            for (var q = lane(USTART, u); q < lane(UEND, u); q++) {
                if (fr_colour(lane(ORD, q)) != first) {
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
                px4 = blend(unpack(fr_colour(lane(ORD, s))), coverage8(lane(ORD, s)), px4);
            } else {
                var sum = vec4<u32>(0u);
                var count = 0u;
                for (var q = s; q < e; q++) {
                    let c = countOneBits(mask_of(lane(ORD, q)));
                    count += c;
                    sum += unpack(fr_colour(lane(ORD, q))) * c;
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

// ---- The leaves: the contributor report from the same draw ---------------------------------

// Fragment `i`'s leaf, `(object, part)` (`Stream::leaf_of`): an `instances` record's member
// reporting its own object, else its record's object and its entry's part.
fn leaf_key(i: u32) -> vec2<u32> {
    let e = th(H_ENTRIES) + fr_order(i) * 4u;
    let per = tw(e + 2u);
    if (per > 0u) {
        return vec2<u32>(tw(th(H_ENTRY_OBJECTS) + tw(e + 3u) + fr_sub(i) / per), 0u);
    }
    return vec2<u32>(tw(e), tw(e + 1u));
}

// The lanes the leaves reuse once the colour is made: each fragment's leaf; each leaf's first
// fragment, its state (L_COVERED, L_SHOWN, L_SEEN at this order point, L_PLACED), its nearest
// place in the pixel's one order; and the leaves front to back.
const L_OF: u32 = USTART;
const L_FIRST: u32 = UEND;
const L_STATE: u32 = ORD;
const L_NEAR: u32 = RSET;
const L_ORDER: u32 = RK_IN;
const L_COVERED: u32 = 1u;
const L_SHOWN: u32 = 2u;
const L_SEEN: u32 = 4u;
const L_PLACED: u32 = 8u;
// A leaf's flags as written: shown; a leaf of another object lies above it; the pixel is a
// crossing (`PixelContributors::crossing`); its place, bottom first, << 8.
const LEAF_SHOWN: u32 = 1u;
const LEAF_ABOVE: u32 = 2u;
const LEAF_CROSSING: u32 = 4u;

fn before_word(a: u32, b: u32) -> u32 {
    return fr_rec(lane(L_FIRST, a)) * SCRATCH_WORDS + 2u * ROW_WORDS + b / 32u;
}

fn is_before(a: u32, b: u32) -> bool {
    return ((work[P.scratch_at + before_word(a, b)] >> (b % 32u)) & 1u) != 0u;
}

// `of_pixel_placed`'s `centre`: by the nearest place in the pixel's one order, then by leaf.
fn centre_first(a: u32, b: u32) -> bool {
    let na = lane(L_NEAR, a);
    let nb = lane(L_NEAR, b);
    return na < nb || (na == nb && a < b);
}

// `contributors::of_pixel_placed` with no label placed: the leaves covering an order point, each
// once, bottom first, with what the object map reads of each, appended to `out`.
fn leaves(p: u32) {
    // Leaves by first appearance among the fragments, and each fragment's leaf.
    var nl = 0u;
    for (var i = 0u; i < n; i++) {
        let key = leaf_key(i);
        var l = nl;
        for (var m = 0u; m < nl; m++) {
            if (all(leaf_key(lane(L_FIRST, m)) == key)) {
                l = m;
                break;
            }
        }
        if (l == nl) {
            set_lane(L_FIRST, nl, i);
            set_lane(L_STATE, nl, 0u);
            nl += 1u;
        }
        set_lane(L_OF, i, l);
    }
    var crossing = false;
    if (n == 1u) {
        if (mask_of(0u) != 0u) {
            set_lane(L_STATE, 0u, L_COVERED | L_SHOWN);
        }
        set_lane(L_ORDER, 0u, 0u);
    } else {
        for (var l = 0u; l < nl; l++) {
            for (var w = 0u; w < ROW_WORDS; w++) {
                work[P.scratch_at + fr_rec(lane(L_FIRST, l)) * SCRATCH_WORDS + 2u * ROW_WORDS + w] = 0u;
            }
        }
        // Each order point's fragments as the sample resolve ranks them, front to back: a leaf
        // shown where no fragment of another leaf in front of it there is opaque and covers the
        // point whole; `before[a][b]` where a fragment of `a` lies before one of `b`.
        rank_these(1u);
        for (var k = 0u; k < 16u; k++) {
            let m = rank_point(k);
            for (var l = 0u; l < nl; l++) {
                set_lane(L_STATE, l, lane(L_STATE, l) & ~L_SEEN);
            }
            var covered_whole = false;
            for (var q = 0u; q < m; q++) {
                let i = lane(RK_OUT, q);
                let l = lane(L_OF, i);
                var st = lane(L_STATE, l) | L_COVERED;
                if ((st & L_SEEN) == 0u) {
                    st |= L_SEEN;
                    if (!covered_whole) {
                        st |= L_SHOWN;
                    }
                }
                set_lane(L_STATE, l, st);
                if ((fr_colour(i) >> 24u) == 255u && cov8(i, k) == 255u) {
                    covered_whole = true;
                }
                for (var r = q + 1u; r < m; r++) {
                    let lb = lane(L_OF, lane(RK_OUT, r));
                    if (lb != l) {
                        work[P.scratch_at + before_word(l, lb)] |= 1u << (lb % 32u);
                    }
                }
            }
        }
        for (var a = 0u; a < nl; a++) {
            for (var b = a + 1u; b < nl; b++) {
                if (is_before(a, b) && is_before(b, a)) {
                    crossing = true;
                }
            }
        }
        // The pixel's one order, ranked through cycles (`order::rank_through_cycles` of the
        // pixel's pairwise orders), and each leaf's nearest place in it.
        for (var q = 0u; q < n; q++) {
            set_lane(RK_IN, q, q);
        }
        rank(n, PIXEL, true);
        for (var l = 0u; l < nl; l++) {
            set_lane(L_NEAR, l, LANE_NONE);
        }
        for (var q = 0u; q < n; q++) {
            let l = lane(L_OF, lane(RK_OUT, q));
            if (lane(L_NEAR, l) == LANE_NONE) {
                set_lane(L_NEAR, l, q);
            }
        }
        // Front to back: every order point's order kept, the rest by the centre's; where no
        // order keeps them all, a crossing, ordered by the centre's alone.
        var live = 0u;
        for (var l = 0u; l < nl; l++) {
            if ((lane(L_STATE, l) & L_COVERED) != 0u) {
                live += 1u;
            }
        }
        var placed = 0u;
        if (!crossing) {
            while (placed < live) {
                var pick = NONE;
                for (var b = 0u; b < nl; b++) {
                    let sb = lane(L_STATE, b);
                    if ((sb & L_COVERED) == 0u || (sb & L_PLACED) != 0u) {
                        continue;
                    }
                    var ready = true;
                    for (var a = 0u; a < nl; a++) {
                        let sa = lane(L_STATE, a);
                        if (a != b && (sa & L_COVERED) != 0u && (sa & L_PLACED) == 0u && is_before(a, b)) {
                            ready = false;
                            break;
                        }
                    }
                    if (ready && (pick == NONE || centre_first(b, pick))) {
                        pick = b;
                    }
                }
                if (pick == NONE) {
                    crossing = true;
                    break;
                }
                set_lane(L_ORDER, placed, pick);
                set_lane(L_STATE, pick, lane(L_STATE, pick) | L_PLACED);
                placed += 1u;
            }
        }
        if (crossing) {
            for (var l = 0u; l < nl; l++) {
                set_lane(L_STATE, l, lane(L_STATE, l) & ~L_PLACED);
            }
            for (var q = 0u; q < live; q++) {
                var pick = NONE;
                for (var l = 0u; l < nl; l++) {
                    let st = lane(L_STATE, l);
                    if ((st & L_COVERED) != 0u && (st & L_PLACED) == 0u
                        && (pick == NONE || centre_first(l, pick))) {
                        pick = l;
                    }
                }
                set_lane(L_ORDER, q, pick);
                set_lane(L_STATE, pick, lane(L_STATE, pick) | L_PLACED);
            }
        }
    }
    var live = 0u;
    for (var l = 0u; l < nl; l++) {
        if ((lane(L_STATE, l) & L_COVERED) != 0u) {
            live += 1u;
        }
    }
    if (live == 0u) {
        return;
    }
    let at = atomicAdd(&control[9], live);
    if ((at + live) * LEAF_WORDS > P.out_words) {
        report(ERROR_LEAVES, p, live);
        return;
    }
    for (var q = 0u; q < live; q++) {
        let l = lane(L_ORDER, q);
        let key = leaf_key(lane(L_FIRST, l));
        var flags = select(0u, LEAF_SHOWN, (lane(L_STATE, l) & L_SHOWN) != 0u)
            | select(0u, LEAF_CROSSING, crossing) | ((live - 1u - q) << 8u);
        for (var r = 0u; r < q; r++) {
            if (leaf_key(lane(L_FIRST, lane(L_ORDER, r))).x != key.x) {
                flags |= LEAF_ABOVE;
                break;
            }
        }
        let w = (at + q) * LEAF_WORDS;
        out[w] = p;
        out[w + 1u] = key.x;
        out[w + 2u] = key.y;
        out[w + 3u] = flags;
    }
}

// What a traced pixel read (`TRACE_WORDS`), for the tests that compare it with the core's
// `resolve_trace`: each fragment's depths and bound as the order reads them against a fragment
// it shares no plane with (`Reads::depths`, `Reads::err`), each order point's rank of every
// fragment covering it (`Reads::samples_all`), the pixel's pairwise orders (`Pixel::pairs`).
fn trace(code: u32) {
    let base = ((pyu - P.wy0) * (P.wx1 - P.wx0) + (pxu - P.wx0)) * TRACE_WORDS;
    out[base] = n;
    out[base + 1u] = code;
    out[base + 2u] = select(0u, 1u, flat && n > 1u);
    out[base + 3u] = 0u;
    let rk = base + TRACE_WORDS - RANK_WORDS;
    out[rk] = rk_calls;
    out[rk + 1u] = rk_one;
    out[rk + 2u] = rk_picks;
    out[rk + 3u] = rk_scans;
    out[rk + 4u] = rk_fallbacks;
    out[rk + 5u] = rk_cycle_exits;
    for (var i = 0u; i < n; i++) {
        let w = base + 4u + i * 38u;
        out[w] = fr_order(i);
        out[w + 1u] = fr_sub(i);
        out[w + 2u] = fr_colour(i);
        out[w + 3u] = mask_of(i);
        out[w + 4u] = fr_err(i).x;
        out[w + 5u] = fr_err(i).y;
        for (var k = 0u; k < 16u; k++) {
            let d = own_depth(i, k);
            out[w + 6u + 2u * k] = d.x;
            out[w + 7u + 2u * k] = d.y;
        }
    }
    rank_these(1u);
    for (var k = 0u; k < 16u; k++) {
        let m = rank_point(k);
        let w = base + 4u + 38u * N + k * (N / 2u);
        for (var q = 0u; q < N / 2u; q++) {
            var word = 0u;
            for (var b = 0u; b < 2u; b++) {
                var v = LANE_NONE;
                if (2u * q + b < m) {
                    v = lane(RK_OUT, 2u * q + b);
                }
                word |= v << (16u * b);
            }
            out[w + q] = word;
        }
    }
    for (var i = 0u; i < n; i++) {
        let w = base + 4u + 46u * N + i * PAIR_STRIDE;
        for (var q = 0u; q < PAIR_STRIDE; q++) {
            out[w + q] = select(0u, work[P.scratch_at + fr_rec(i) * SCRATCH_WORDS + q], n > 1u);
        }
    }
}

// The input sequence's key of fragment `i`: the opaque pass first, then by producer, then by row.
fn sequence_key(i: u32) -> u32 {
    let flags = fr_flags(i);
    return select(0u, 0x80000000u, (flags & PASS_TRANSPARENT) != 0u) | ((flags >> 24u) << 29u) | fr_row(i);
}

fn load(i: u32, rec: u32) {
    let at = rec * STRIDE;
    let it = work[at + 1u];
    let kind = it >> 30u;
    let row = it & 0x3fffffffu;
    let t = th(kind) + row * RES_WORDS;
    let tflags = tw(t + 3u);
    var f: Frag;
    f.rec = rec;
    f.row = row;
    f.order = tw(t);
    f.sub = select(tw(t + 1u), work[at + 2u], kind == KIND_BLOCK);
    f.surface = tw(t + 2u);
    f.colour = work[at + 3u];
    let mf = work[at + 4u];
    f.flags = (kind << 24u) | (mf & (AREA | FULL)) | select(0u, OPAQUE, (f.colour >> 24u) == 255u)
        | select(0u, CURVE, (tflags & T_CURVE) != 0u) | select(PASS_TRANSPARENT, 0u, (tflags & T_OPAQUE) != 0u);
    if ((mf & AREA) != 0u) {
        if ((mf & FULL) != 0u) {
            f.cov = 0xffffu;
        } else {
            var bits = 0u;
            for (var k = 0u; k < 16u; k++) {
                let word = work[at + 8u + k / 4u];
                if (((word >> (8u * (k % 4u))) & 255u) != 0u) {
                    bits |= 1u << k;
                }
            }
            f.cov = bits;
        }
    } else {
        f.cov = mf & 0xffffu;
    }
    f.err = D_ZERO;
    f.own = D_NEG_INF;
    frag_put(i, f);
}

// `composite::plain`: opaque, a mask covering every order point, and carrying nothing the order
// reads but its depth, its draw order and its producer.
fn plain(f: Frag) -> bool {
    let t = th(f.flags >> 24u) + f.row * RES_WORDS;
    return (f.flags & (PASS_TRANSPARENT | AREA)) == 0u && (f.flags & OPAQUE) != 0u
        && (f.cov & 0xffffu) == 0xffffu && f.surface == 0u && (f.flags >> 24u) != KIND_LAYER
        && tw(t + 12u) == 0u && tw(t + 13u) == 0u && tw(t + 14u) == 0u && tw(t + 15u) == 0u
        && tw(t + 20u) == 0u && d_eq(td(t + 18u), D_NEG_INF);
}

// `composite::repeats`: one record's, one producer's, at one depth plane with one bound and one
// snap share.
fn repeats(a: Frag, b: Frag) -> bool {
    let ta = th(a.flags >> 24u) + a.row * RES_WORDS;
    let tb = th(b.flags >> 24u) + b.row * RES_WORDS;
    return a.order == b.order && a.sub != b.sub && (a.flags >> 24u) == (b.flags >> 24u)
        && d_eq(td(ta + 4u), td(tb + 4u)) && d_eq(td(ta + 6u), td(tb + 6u))
        && d_eq(td(ta + 8u), td(tb + 8u)) && d_eq(td(ta + 10u), td(tb + 10u))
        && tw(ta + 16u) == tw(tb + 16u) && tw(ta + 17u) == tw(tb + 17u);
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
    let m = pix[P.member_at + t];
    var mine = false;
    if ((m & SPLIT) == 0u) {
        mine = m == P.batch;
    } else {
        mine = pix[P.member_at + (m & ~SPLIT) + (y % 64u) * 64u + x % 64u] == P.batch;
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
        atomicAdd(&control[12], 1u);
        report(ERROR_BOUND, p, count);
        discard;
    }
    // The pixel's slots: a batch's pixels hold no more fragments together than its records, so
    // the region never runs out unless a list lies about its count.
    let first = atomicAdd(&control[13], count);
    if (first + count > P.slots) {
        report(ERROR_SLOTS, p, count);
        discard;
    }
    fbase = P.frag_at + first * FRAG_WORDS;
    rk_calls = 0u;
    rk_one = 0u;
    rk_picks = 0u;
    rk_scans = 0u;
    rk_fallbacks = 0u;
    rk_cycle_exits = 0u;
    pxu = x;
    pyu = y;
    let tracing = P.mode == MODE_TRACE && x >= P.wx0 && x < P.wx1 && y >= P.wy0 && y < P.wy1;
    let bg = unpack(tw(th(H_BACKGROUND) + p));
    // The list, in the core's input sequence.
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
    // The opaque pass keeps the later of two plain fragments one stands for the other of
    // (`composite::OpaquePass::add`, `plain`, `repeats`), in the place of the first.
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
    if (n > 1u || tracing) {
        setup();
        orders(tracing);
    }
    let r = resolve(bg);
    let code = r.code;
    pix[2u * P.width * P.height + p] = code;
    if (P.mode == MODE_LEAVES) {
        leaves(p);
    }
    if (tracing) {
        trace(code);
    }
    return r.colour;
}
