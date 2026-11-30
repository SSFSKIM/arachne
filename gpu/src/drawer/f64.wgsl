// IEEE 754 binary64 arithmetic on 32-bit words, bit-exact with a CPU f64.
// A value is vec2<u32>: .x the low 32 bits, .y the high 32 bits of the encoding.
// Internal helpers carry the prefix d64_ / D64_.
//
// `d_hypot`, `d64_atan` and `d_atan2` are ports of the Rust `libm` crate 0.2.16 (MIT; notice in
// LICENSES/libm-MIT.txt), whose `atan` and `atan2` derive from FreeBSD's msun s_atan.c and
// e_atan2.c, which carry the notice below; the ports keep their arithmetic and constants.

const D64_SIGN: u32 = 0x80000000u;
const D64_NAN = vec2<u32>(0u, 0x7FF80000u);
const D64_ONE = vec2<u32>(0u, 0x3FF00000u);
const D64_NEG_ONE = vec2<u32>(0u, 0xBFF00000u);
const D64_TWO = vec2<u32>(0u, 0x40000000u);
const D64_1P5 = vec2<u32>(0u, 0x3FF80000u);
const D64_SPLIT = vec2<u32>(0x02000000u, 0x41A00000u);   // 0x1p27 + 1
const D64_1P700 = vec2<u32>(0u, 0x6BB00000u);
const D64_1PM700 = vec2<u32>(0u, 0x14300000u);
const D64_PI = vec2<u32>(0x54442D18u, 0x400921FBu);
const D64_NEG_PI = vec2<u32>(0x54442D18u, 0xC00921FBu);
const D64_PI_LO = vec2<u32>(0x33145C07u, 0x3CA1A626u);
const D64_PI_2 = vec2<u32>(0x54442D18u, 0x3FF921FBu);
const D64_NEG_PI_2 = vec2<u32>(0x54442D18u, 0xBFF921FBu);
const D64_PI_4 = vec2<u32>(0x54442D18u, 0x3FE921FBu);
const D64_NEG_PI_4 = vec2<u32>(0x54442D18u, 0xBFE921FBu);
const D64_3PI_4 = vec2<u32>(0x7F3321D2u, 0x4002D97Cu);
const D64_NEG_3PI_4 = vec2<u32>(0x7F3321D2u, 0xC002D97Cu);
const D64_ATANHI0 = vec2<u32>(0x0561BB4Fu, 0x3FDDAC67u);
const D64_ATANHI1 = vec2<u32>(0x54442D18u, 0x3FE921FBu);
const D64_ATANHI2 = vec2<u32>(0xD281F69Bu, 0x3FEF730Bu);
const D64_ATANHI3 = vec2<u32>(0x54442D18u, 0x3FF921FBu);
const D64_ATANLO0 = vec2<u32>(0x222F65E2u, 0x3C7A2B7Fu);
const D64_ATANLO1 = vec2<u32>(0x33145C07u, 0x3C81A626u);
const D64_ATANLO2 = vec2<u32>(0x7AF0CBBDu, 0x3C700788u);
const D64_ATANLO3 = vec2<u32>(0x33145C07u, 0x3C91A626u);
const D64_AT0 = vec2<u32>(0x5555550Du, 0x3FD55555u);
const D64_AT1 = vec2<u32>(0x9998EBC4u, 0xBFC99999u);
const D64_AT2 = vec2<u32>(0x920083FFu, 0x3FC24924u);
const D64_AT3 = vec2<u32>(0xFE231671u, 0xBFBC71C6u);
const D64_AT4 = vec2<u32>(0xC54C206Eu, 0x3FB745CDu);
const D64_AT5 = vec2<u32>(0xAF749A6Du, 0xBFB3B0F2u);
const D64_AT6 = vec2<u32>(0xA0D03D51u, 0x3FB10D66u);
const D64_AT7 = vec2<u32>(0x52DEFD9Au, 0xBFADDE2Du);
const D64_AT8 = vec2<u32>(0x24760DEBu, 0x3FA97B4Bu);
const D64_AT9 = vec2<u32>(0x2C6A6C2Fu, 0xBFA2B444u);
const D64_AT10 = vec2<u32>(0xE322DA11u, 0x3F90AD3Au);

// ---------------------------------------------------------------------------
// Two-word unsigned integers (internal): vec2<u32> as (low, high).

// Unsigned 64-bit a < b.
fn d64_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}

// 64-bit wrapping a + b.
fn d64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    return vec2<u32>(lo, a.y + b.y + select(0u, 1u, lo < a.x));
}

// 64-bit wrapping a - b.
fn d64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x - b.x, a.y - b.y - select(0u, 1u, a.x < b.x));
}

// Count of leading zero bits of a 64-bit value (64 for zero).
fn d64_clz(a: vec2<u32>) -> u32 {
    return select(countLeadingZeros(a.y), 32u + countLeadingZeros(a.x), a.y == 0u);
}

// 64-bit left shift by any n (0 for n >= 64).
fn d64_shl(a: vec2<u32>, n: u32) -> vec2<u32> {
    if (n == 0u) { return a; }
    if (n >= 64u) { return vec2<u32>(0u, 0u); }
    if (n >= 32u) { return vec2<u32>(0u, a.x << (n - 32u)); }
    return vec2<u32>(a.x << n, (a.y << n) | (a.x >> (32u - n)));
}

// 64-bit logical right shift by any n (0 for n >= 64).
fn d64_shr(a: vec2<u32>, n: u32) -> vec2<u32> {
    if (n == 0u) { return a; }
    if (n >= 64u) { return vec2<u32>(0u, 0u); }
    if (n >= 32u) { return vec2<u32>(a.y >> (n - 32u), 0u); }
    return vec2<u32>((a.x >> n) | (a.y << (32u - n)), a.y >> n);
}

// 64-bit right shift by any n that ORs every bit shifted out into bit 0 (sticky).
fn d64_shr_jam(a: vec2<u32>, n: u32) -> vec2<u32> {
    if (n == 0u) { return a; }
    if (n >= 64u) { return vec2<u32>(select(0u, 1u, (a.x | a.y) != 0u), 0u); }
    let r = d64_shr(a, n);
    let lost = any(d64_shl(r, n) != a);
    return vec2<u32>(r.x | select(0u, 1u, lost), r.y);
}

// Full 32 x 32 -> 64-bit product from 16-bit limbs.
fn d64_mul32(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xFFFFu;
    let a1 = a >> 16u;
    let b0 = b & 0xFFFFu;
    let b1 = b >> 16u;
    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;
    let mid = p01 + p10;
    let mid_carry = select(0u, 0x10000u, mid < p01);
    let lo = p00 + (mid << 16u);
    let lo_carry = select(0u, 1u, lo < p00);
    return vec2<u32>(lo, p11 + (mid >> 16u) + mid_carry + lo_carry);
}

// Full 64 x 64 -> 128-bit product, words from least to most significant.
fn d64_mul128(a: vec2<u32>, b: vec2<u32>) -> vec4<u32> {
    let p00 = d64_mul32(a.x, b.x);
    let p01 = d64_mul32(a.x, b.y);
    let p10 = d64_mul32(a.y, b.x);
    let p11 = d64_mul32(a.y, b.y);
    let t1 = p00.y + p01.x;
    let c1 = select(0u, 1u, t1 < p00.y);
    let w1 = t1 + p10.x;
    let c2 = select(0u, 1u, w1 < t1);
    let t2 = p11.x + p01.y;
    let c3 = select(0u, 1u, t2 < p11.x);
    let t3 = t2 + p10.y;
    let c4 = select(0u, 1u, t3 < t2);
    let w2 = t3 + c1 + c2;
    let c5 = select(0u, 1u, w2 < t3);
    return vec4<u32>(p00.x, w1, w2, p11.y + c3 + c4 + c5);
}

// ---------------------------------------------------------------------------
// Packing and rounding (internal).

// Biased exponent field.
fn d64_exp(a: vec2<u32>) -> u32 {
    return (a.y >> 20u) & 0x7FFu;
}

// True for +0 and -0.
fn d64_is_zero(a: vec2<u32>) -> bool {
    return (a.x | (a.y & 0x7FFFFFFFu)) == 0u;
}

// The NaN with its quiet bit set (payload and sign kept).
fn d64_quiet(a: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x, a.y | 0x00080000u);
}

// Signed infinity or zero with the given sign word.
fn d64_inf(sign: u32) -> vec2<u32> {
    return vec2<u32>(0u, sign | 0x7FF00000u);
}

// Nonzero finite value as (53-bit significand with its leading 1 at bit 52, exponent):
// .xy the significand, .z the exponent as i32 bits (below 1 for subnormals).
fn d64_norm(a: vec2<u32>) -> vec3<u32> {
    let e = d64_exp(a);
    let f = vec2<u32>(a.x, a.y & 0xFFFFFu);
    if (e != 0u) {
        return vec3<u32>(f.x, f.y | 0x100000u, e);
    }
    let sh = d64_clz(f) - 11u;
    let s = d64_shl(f, sh);
    return vec3<u32>(s.x, s.y, bitcast<u32>(1 - i32(sh)));
}

// Rounds sig * 2^(exp - 1084) to nearest, ties to even, with gradual underflow and
// overflow to infinity. sig < 2^63; when exp > 0, sig's leading 1 is at bit 62.
fn d64_round_pack(sign: u32, exp: i32, sig: vec2<u32>) -> vec2<u32> {
    if (exp > 0x7FD) { return d64_inf(sign); }
    let tiny = exp < 0;
    let s = select(sig, d64_shr_jam(sig, u32(-exp)), tiny);
    let e = select(u32(exp), 0u, tiny);
    let tie = (s.x & 0x3FFu) == 0x200u;
    let t = d64_add(s, vec2<u32>(0x200u, 0u));
    let lo = ((t.x >> 10u) | (t.y << 22u)) & select(0xFFFFFFFFu, 0xFFFFFFFEu, tie);
    let hi = t.y >> 10u;
    let ef = select(e, 0u, (lo | hi) == 0u);
    return vec2<u32>(lo, sign | ((ef << 20u) + hi));
}

// d64_round_pack after shifting sig (< 2^63) so its leading 1 is at bit 62; zero gives signed zero.
fn d64_norm_round_pack(sign: u32, exp: i32, sig: vec2<u32>) -> vec2<u32> {
    if ((sig.x | sig.y) == 0u) { return vec2<u32>(0u, sign); }
    let sh = d64_clz(sig) - 1u;
    return d64_round_pack(sign, exp - i32(sh), d64_shl(sig, sh));
}

// ---------------------------------------------------------------------------
// Public API.

// The binary64 value with the given low and high words.
fn d_bits(lo: u32, hi: u32) -> vec2<u32> {
    return vec2<u32>(lo, hi);
}

// IEEE negate: flips the sign bit only (NaN payload kept).
fn d_neg(a: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x, a.y ^ D64_SIGN);
}

// IEEE abs: clears the sign bit only (NaN payload kept).
fn d_abs(a: vec2<u32>) -> vec2<u32> {
    return vec2<u32>(a.x, a.y & 0x7FFFFFFFu);
}

// f64::is_nan.
fn d_is_nan(a: vec2<u32>) -> bool {
    let h = a.y & 0x7FFFFFFFu;
    return h > 0x7FF00000u || (h == 0x7FF00000u && a.x != 0u);
}

// f64::is_finite.
fn d_is_finite(a: vec2<u32>) -> bool {
    return (a.y & 0x7FF00000u) != 0x7FF00000u;
}

// f64::is_infinite.
fn d_is_inf(a: vec2<u32>) -> bool {
    return (a.y & 0x7FFFFFFFu) == 0x7FF00000u && a.x == 0u;
}

// IEEE addition, round to nearest even; NaN operands propagate quieted (a's first),
// inf - inf is the default NaN, an exact zero sum is +0 unless both operands are -0.
fn d_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let ea = d64_exp(a);
    let eb = d64_exp(b);
    if (ea == 0x7FFu || eb == 0x7FFu) {
        if (d_is_nan(a)) { return d64_quiet(a); }
        if (d_is_nan(b)) { return d64_quiet(b); }
        if (ea == eb && ((a.y ^ b.y) & D64_SIGN) != 0u) { return D64_NAN; }
        return select(b, a, ea == 0x7FFu);
    }
    let swap = d64_lt(d_abs(a), d_abs(b));
    let x = select(a, b, swap);
    let y = select(b, a, swap);
    let ex = d64_exp(x);
    let ey = d64_exp(y);
    let sx = d64_shl(vec2<u32>(x.x, (x.y & 0xFFFFFu) | select(0u, 0x100000u, ex != 0u)), 9u);
    let sy = d64_shl(vec2<u32>(y.x, (y.y & 0xFFFFFu) | select(0u, 0x100000u, ey != 0u)), 9u);
    let exn = max(ex, 1u);
    let syj = d64_shr_jam(sy, exn - max(ey, 1u));
    let sign = x.y & D64_SIGN;
    if (((x.y ^ y.y) & D64_SIGN) == 0u) {
        return d64_norm_round_pack(sign, i32(exn), d64_add(sx, syj));
    }
    let diff = d64_sub(sx, syj);
    if ((diff.x | diff.y) == 0u) { return vec2<u32>(0u, 0u); }
    return d64_norm_round_pack(sign, i32(exn), diff);
}

// IEEE subtraction a - b (a + (-b)); x - x is +0.
fn d_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return d_add(a, d_neg(b));
}

// IEEE multiplication, round to nearest even; inf * 0 is the default NaN.
fn d_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let sign = (a.y ^ b.y) & D64_SIGN;
    let za = d64_is_zero(a);
    let zb = d64_is_zero(b);
    if (d64_exp(a) == 0x7FFu || d64_exp(b) == 0x7FFu) {
        if (d_is_nan(a)) { return d64_quiet(a); }
        if (d_is_nan(b)) { return d64_quiet(b); }
        if (za || zb) { return D64_NAN; }
        return d64_inf(sign);
    }
    if (za || zb) { return vec2<u32>(0u, sign); }
    let na = d64_norm(a);
    let nb = d64_norm(b);
    let p = d64_mul128(d64_shl(na.xy, 10u), d64_shl(nb.xy, 11u));
    let sig = vec2<u32>(p.z | select(0u, 1u, (p.x | p.y) != 0u), p.w);
    let exp = bitcast<i32>(na.z) + bitcast<i32>(nb.z) - 0x3FF;
    let low = sig.y < 0x40000000u;
    return d64_round_pack(sign, select(exp, exp - 1, low), select(sig, d64_shl(sig, 1u), low));
}

// IEEE division, round to nearest even; 0/0 and inf/inf are the default NaN, x/0 is signed inf.
fn d_div(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let sign = (a.y ^ b.y) & D64_SIGN;
    let ea = d64_exp(a);
    let eb = d64_exp(b);
    if (ea == 0x7FFu || eb == 0x7FFu) {
        if (d_is_nan(a)) { return d64_quiet(a); }
        if (d_is_nan(b)) { return d64_quiet(b); }
        if (ea == eb) { return D64_NAN; }
        if (ea == 0x7FFu) { return d64_inf(sign); }
        return vec2<u32>(0u, sign);
    }
    let za = d64_is_zero(a);
    if (d64_is_zero(b)) {
        if (za) { return D64_NAN; }
        return d64_inf(sign);
    }
    if (za) { return vec2<u32>(0u, sign); }
    let na = d64_norm(a);
    let nb = d64_norm(b);
    let below = d64_lt(na.xy, nb.xy);
    // Restoring division: q = floor(r * 2^54 / d), 55 bits, remainder kept for the sticky bit.
    var r = select(na.xy, d64_shl(na.xy, 1u), below);
    var q = vec2<u32>(0u, 0u);
    for (var i = 0u; i < 55u; i = i + 1u) {
        let ge = !d64_lt(r, nb.xy);
        r = select(r, d64_sub(r, nb.xy), ge);
        q = vec2<u32>((q.x << 1u) | select(0u, 1u, ge), (q.y << 1u) | (q.x >> 31u));
        r = vec2<u32>(r.x << 1u, (r.y << 1u) | (r.x >> 31u));
    }
    let s = d64_shl(q, 8u);
    let sig = vec2<u32>(s.x | select(0u, 1u, (r.x | r.y) != 0u), s.y);
    let exp = bitcast<i32>(na.z) - bitcast<i32>(nb.z) + select(1022, 1021, below);
    return d64_round_pack(sign, exp, sig);
}

// IEEE square root, correctly rounded; sqrt(-0) = -0, negative or NaN input gives NaN.
fn d_sqrt(a: vec2<u32>) -> vec2<u32> {
    if (d_is_nan(a)) { return d64_quiet(a); }
    if (d64_is_zero(a)) { return a; }
    if ((a.y & D64_SIGN) != 0u) { return D64_NAN; }
    if (d64_exp(a) == 0x7FFu) { return a; }
    let n = d64_norm(a);
    let e = bitcast<i32>(n.z) - 1023;
    let odd = (e & 1) != 0;
    let m = select(n.xy, d64_shl(n.xy, 1u), odd);     // [2^52, 2^54)
    let half = (e - select(0, 1, odd)) >> 1u;
    // Digit recurrence: q = floor(sqrt(m * 2^56)), 55 bits, remainder kept for the sticky bit.
    var r = vec2<u32>(0u, 0u);
    var q = vec2<u32>(0u, 0u);
    for (var i = 0u; i < 55u; i = i + 1u) {
        let pair = select(0u, d64_shr(m, 52u - 2u * i).x & 3u, i < 27u);
        r = vec2<u32>((r.x << 2u) | pair, (r.y << 2u) | (r.x >> 30u));
        let t = vec2<u32>((q.x << 2u) | 1u, (q.y << 2u) | (q.x >> 30u));
        let ge = !d64_lt(r, t);
        r = select(r, d64_sub(r, t), ge);
        q = vec2<u32>((q.x << 1u) | select(0u, 1u, ge), (q.y << 1u) | (q.x >> 31u));
    }
    let s = d64_shl(q, 8u);
    let sig = vec2<u32>(s.x | select(0u, 1u, (r.x | r.y) != 0u), s.y);
    return d64_round_pack(0u, half + 1022, sig);
}

// Key of Rust's f64::total_cmp: the bits as i64 with the magnitude flipped for negatives.
fn d64_key(a: vec2<u32>) -> vec2<u32> {
    let m = select(0u, 0xFFFFFFFFu, (a.y & D64_SIGN) != 0u);
    return vec2<u32>(a.x ^ m, a.y ^ (m >> 1u));
}

// Signed 64-bit comparison of total_cmp keys: key(a) < key(b).
fn d64_key_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    let ka = d64_key(a);
    let kb = d64_key(b);
    return bitcast<i32>(ka.y) < bitcast<i32>(kb.y) || (ka.y == kb.y && ka.x < kb.x);
}

// Rust f64::total_cmp: -1, 0 or 1 (-0 < +0, NaNs ordered by their bits).
fn d_total_cmp(a: vec2<u32>, b: vec2<u32>) -> i32 {
    if (d64_key_lt(a, b)) { return -1; }
    if (d64_key_lt(b, a)) { return 1; }
    return 0;
}

// IEEE ==: -0 == +0, NaN equals nothing.
fn d_eq(a: vec2<u32>, b: vec2<u32>) -> bool {
    if (d_is_nan(a) || d_is_nan(b)) { return false; }
    return (d64_is_zero(a) && d64_is_zero(b)) || all(a == b);
}

// IEEE <: false when either is NaN.
fn d_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    if (d_is_nan(a) || d_is_nan(b)) { return false; }
    return !(d64_is_zero(a) && d64_is_zero(b)) && d64_key_lt(a, b);
}

// IEEE <=: false when either is NaN.
fn d_le(a: vec2<u32>, b: vec2<u32>) -> bool {
    if (d_is_nan(a) || d_is_nan(b)) { return false; }
    return (d64_is_zero(a) && d64_is_zero(b)) || !d64_key_lt(b, a);
}

// IEEE >: false when either is NaN.
fn d_gt(a: vec2<u32>, b: vec2<u32>) -> bool {
    return d_lt(b, a);
}

// IEEE >=: false when either is NaN.
fn d_ge(a: vec2<u32>, b: vec2<u32>) -> bool {
    return d_le(b, a);
}

// Rust f64::min: a NaN operand yields the other; equal operands (-0 vs +0 too) yield a.
fn d_min(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    if (d_is_nan(a)) { return b; }
    if (d_is_nan(b)) { return a; }
    return select(a, b, d_lt(b, a));
}

// Rust f64::max: a NaN operand yields the other; equal operands (-0 vs +0 too) yield a.
fn d_max(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    if (d_is_nan(a)) { return b; }
    if (d_is_nan(b)) { return a; }
    return select(a, b, d_gt(b, a));
}

// Rust f64::clamp: if v < lo { lo } else if v > hi { hi } else { v } (NaN v passes through).
fn d_clamp(v: vec2<u32>, lo: vec2<u32>, hi: vec2<u32>) -> vec2<u32> {
    if (d_lt(v, lo)) { return lo; }
    if (d_gt(v, hi)) { return hi; }
    return v;
}

// Exact conversion of a u32 (Rust `x as f64`).
fn d_from_u32(x: u32) -> vec2<u32> {
    if (x == 0u) { return vec2<u32>(0u, 0u); }
    let lz = countLeadingZeros(x);
    let f = (x << lz) << 1u;
    return vec2<u32>(f << 20u, ((1054u - lz) << 20u) | (f >> 12u));
}

// Exact conversion of an i32 (Rust `x as f64`).
fn d_from_i32(x: i32) -> vec2<u32> {
    let neg = x < 0;
    let m = d_from_u32(select(u32(x), 0u - u32(x), neg));
    return vec2<u32>(m.x, m.y | select(0u, D64_SIGN, neg));
}

// For a non-NaN value, the f32 bits of (the greatest normal-or-zero f32 <= |a|,
// the least normal-or-zero-or-inf f32 >= |a|).
fn d64_f32_bounds(a: vec2<u32>) -> vec2<u32> {
    let e = d64_exp(a);
    if (e == 0x7FFu) { return vec2<u32>(0x7F800000u, 0x7F800000u); }
    if (d64_is_zero(a)) { return vec2<u32>(0u, 0u); }
    let fe = i32(e) - 896;
    if (fe <= 0) { return vec2<u32>(0u, 0x00800000u); }
    if (fe >= 255) { return vec2<u32>(0x7F7FFFFFu, 0x7F800000u); }
    let bits = (u32(fe) << 23u) | ((a.y & 0xFFFFFu) << 3u) | (a.x >> 29u);
    return vec2<u32>(bits, bits + select(0u, 1u, (a.x & 0x1FFFFFFFu) != 0u));
}

// Greatest f32 not above a (never subnormal: (0, 2^-126) gives 0, (-2^-126, 0) gives -2^-126).
fn d_to_f32_down(a: vec2<u32>) -> f32 {
    if (d_is_nan(a)) { return bitcast<f32>(0x7FC00000u); }
    let b = d64_f32_bounds(a);
    let sign = a.y & D64_SIGN;
    return bitcast<f32>(select(b.x, b.y | sign, sign != 0u));
}

// Least f32 not below a (never subnormal: (0, 2^-126) gives 2^-126, (-2^-126, 0) gives -0).
fn d_to_f32_up(a: vec2<u32>) -> f32 {
    if (d_is_nan(a)) { return bitcast<f32>(0x7FC00000u); }
    let b = d64_f32_bounds(a);
    let sign = a.y & D64_SIGN;
    return bitcast<f32>(select(b.y, b.x | sign, sign != 0u));
}

// An f32 within one ulp of a (truncated toward zero); ±inf beyond f32::MAX, ±0 below 2^-126.
fn d_to_f32(a: vec2<u32>) -> f32 {
    if (d_is_nan(a)) { return bitcast<f32>(0x7FC00000u); }
    let b = d64_f32_bounds(a);
    let mag = select(b.x, 0x7F800000u, b.y == 0x7F800000u);
    return bitcast<f32>(mag | (a.y & D64_SIGN));
}

// Rust's `f64::floor` and `f64::ceil`.
fn d_floor(a: vec2<u32>) -> vec2<u32> {
    return d64_round_toward(a, false);
}

fn d_ceil(a: vec2<u32>) -> vec2<u32> {
    return d64_round_toward(a, true);
}

fn d64_round_toward(a: vec2<u32>, up: bool) -> vec2<u32> {
    let e = i32(d64_exp(a)) - 1023;
    if (e >= 52 || d64_is_zero(a)) {
        return a;
    }
    let negative = (a.y & D64_SIGN) != 0u;
    if (e < 0) {
        // |a| < 1: 0 toward its sign's zero, or one away.
        if (negative != up) {
            return select(D64_ONE, d_neg(D64_ONE), negative);
        }
        return vec2<u32>(0u, a.y & D64_SIGN);
    }
    let bits = u32(52 - e);
    let mask = d64_sub(d64_shl(vec2<u32>(1u, 0u), bits), vec2<u32>(1u, 0u));
    if (((a.x & mask.x) | (a.y & mask.y)) == 0u) {
        return a;
    }
    let t = vec2<u32>(a.x & ~mask.x, a.y & ~mask.y);
    if (negative != up) {
        return select(d_add(t, D64_ONE), d_sub(t, D64_ONE), negative);
    }
    return t;
}

// The exact binary64 value of an f32 (Rust `x as f64`).
fn d_from_f32(f: f32) -> vec2<u32> {
    let b = bitcast<u32>(f);
    let sign = b & 0x80000000u;
    let e = (b >> 23u) & 255u;
    let m = b & 0x7fffffu;
    if (e == 0u) {
        let s = d_mul(d_from_u32(m), vec2<u32>(0u, 0x36a00000u));
        return vec2<u32>(s.x, s.y | sign);
    }
    if (e == 255u) {
        // A NaN is quieted, its payload kept, as x86 and ARM convert it.
        let q = select(m, m | 0x400000u, m != 0u);
        return vec2<u32>(q << 29u, sign | 0x7ff00000u | (q >> 3u));
    }
    return vec2<u32>(m << 29u, sign | ((e + 896u) << 20u) | (m >> 3u));
}

// 64-bit unsigned a < b.
fn d64_ult(a: vec2<u32>, b: vec2<u32>) -> bool {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}

// The f32 nearest a (ties to even, subnormals and overflow to infinity), as Rust's `a as f32`,
// as its bits; NaN gives 0x7FC00000.
fn d_to_f32_rne(a: vec2<u32>) -> u32 {
    if (d_is_nan(a)) {
        return 0x7fc00000u;
    }
    let sign = a.y & D64_SIGN;
    if (d64_is_zero(a)) {
        return sign;
    }
    if (d64_exp(a) == 0x7ffu) {
        return sign | 0x7f800000u;
    }
    let n = d64_norm(a);
    let fe = bitcast<i32>(n.z) - 896;
    if (fe >= 255) {
        return sign | 0x7f800000u;
    }
    let sig = n.xy;
    var s = 29u;
    if (fe < 1) {
        s = u32(30 - fe);
    }
    if (s >= 54u) {
        return sign;
    }
    var kept = d64_shr(sig, s).x;
    let rem = d64_sub(sig, d64_shl(vec2<u32>(kept, 0u), s));
    let half = d64_shl(vec2<u32>(1u, 0u), s - 1u);
    if (d64_ult(half, rem) || (all(rem == half) && (kept & 1u) == 1u)) {
        kept += 1u;
    }
    var bits = kept;
    if (fe >= 1) {
        bits = (u32(fe - 1) << 23u) + kept;
    }
    return sign | min(bits, 0x7f800000u);
}

// libm 0.2.16 hypot's sq(): (hi, lo) with hi + lo = x * x, operation by operation.
fn d64_sq_hi(x: vec2<u32>) -> vec2<u32> {
    return d_mul(x, x);
}

fn d64_sq_lo(x: vec2<u32>, hi: vec2<u32>) -> vec2<u32> {
    let xc = d_mul(x, D64_SPLIT);
    let xh = d_add(d_sub(x, xc), xc);
    let xl = d_sub(x, xh);
    return d_add(d_add(d_sub(d_mul(xh, xh), hi), d_mul(d_mul(D64_TWO, xh), xl)), d_mul(xl, xl));
}

// Rust libm 0.2.16 hypot, bit for bit (hypot(±inf, NaN) = +inf; NaN results carry |NaN|'s bits).
fn d_hypot(x0: vec2<u32>, y0: vec2<u32>) -> vec2<u32> {
    let ax = d_abs(x0);
    let ay = d_abs(y0);
    let swap = d64_lt(ax, ay);
    let ux = select(ax, ay, swap);
    let uy = select(ay, ax, swap);
    let ex = i32(ux.y >> 20u);
    let ey = i32(uy.y >> 20u);
    if (ey == 0x7FF) { return uy; }
    if (ex == 0x7FF || (uy.x | uy.y) == 0u) { return ux; }
    if (ex - ey > 64) { return d_add(ux, uy); }
    let big = ex > 0x3FF + 510;
    let small = !big && ey < 0x3FF - 450;
    let z = select(select(D64_ONE, D64_1PM700, small), D64_1P700, big);
    let scale = select(select(D64_ONE, D64_1P700, small), D64_1PM700, big);
    let x = d_mul(ux, scale);
    let y = d_mul(uy, scale);
    let hx = d64_sq_hi(x);
    let lx = d64_sq_lo(x, hx);
    let hy = d64_sq_hi(y);
    let ly = d64_sq_lo(y, hy);
    return d_mul(z, d_sqrt(d_add(d_add(d_add(ly, lx), hy), hx)));
}

// From libm 0.2.16 src/math/atan.rs and src/math/atan2.rs (origin: FreeBSD
// /usr/src/lib/msun/src/s_atan.c and e_atan2.c):
// ====================================================
// Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
//
// Developed at SunPro, a Sun Microsystems, Inc. business.
// Permission to use, copy, modify, and distribute this
// software is freely granted, provided that this notice
// is preserved.
// ====================================================

// libm 0.2.16 atan's argument reduction for |x| >= 0.4375 (ix: high word of |x|).
fn d64_atan_reduce(ax: vec2<u32>, ix: u32) -> vec2<u32> {
    if (ix < 0x3FE60000u) {
        return d_div(d_sub(d_mul(D64_TWO, ax), D64_ONE), d_add(D64_TWO, ax));
    }
    if (ix < 0x3FF30000u) {
        return d_div(d_sub(ax, D64_ONE), d_add(ax, D64_ONE));
    }
    if (ix < 0x40038000u) {
        return d_div(d_sub(ax, D64_1P5), d_add(D64_ONE, d_mul(D64_1P5, ax)));
    }
    return d_div(D64_NEG_ONE, ax);
}

// Rust libm 0.2.16 atan, bit for bit.
fn d64_atan(x0: vec2<u32>) -> vec2<u32> {
    let sign = x0.y & D64_SIGN;
    let ix = x0.y & 0x7FFFFFFFu;
    if (ix >= 0x44100000u) {
        if (d_is_nan(x0)) { return x0; }
        let z = d_add(D64_ATANHI3, vec2<u32>(0x03800000u, 0u));
        return select(z, d_neg(z), sign != 0u);
    }
    if (ix < 0x3E400000u) { return x0; }
    let small = ix < 0x3FDC0000u;
    var x = x0;
    if (!small) { x = d64_atan_reduce(d_abs(x0), ix); }
    let z = d_mul(x, x);
    let w = d_mul(z, z);
    let s1 = d_mul(z, d_add(D64_AT0, d_mul(w, d_add(D64_AT2, d_mul(w, d_add(D64_AT4,
        d_mul(w, d_add(D64_AT6, d_mul(w, d_add(D64_AT8, d_mul(w, D64_AT10)))))))))));
    let s2 = d_mul(w, d_add(D64_AT1, d_mul(w, d_add(D64_AT3, d_mul(w, d_add(D64_AT5,
        d_mul(w, d_add(D64_AT7, d_mul(w, D64_AT9)))))))));
    let s = d_add(s1, s2);
    if (small) { return d_sub(x, d_mul(x, s)); }
    let r0 = ix < 0x3FE60000u;
    let r1 = ix < 0x3FF30000u;
    let r2 = ix < 0x40038000u;
    let hi = select(select(select(D64_ATANHI3, D64_ATANHI2, r2), D64_ATANHI1, r1), D64_ATANHI0, r0);
    let lo = select(select(select(D64_ATANLO3, D64_ATANLO2, r2), D64_ATANLO1, r1), D64_ATANLO0, r0);
    let r = d_sub(hi, d_sub(d_sub(d_mul(x, s), lo), x));
    return select(r, d_neg(r), sign != 0u);
}

// Rust libm 0.2.16 atan2(y, x), bit for bit.
// One call of d64_atan serves both of its uses (x == 1, and |y / x|): the shader compiler copies a
// function's arithmetic into each place it is called.
fn d_atan2(y: vec2<u32>, x: vec2<u32>) -> vec2<u32> {
    if (d_is_nan(x) || d_is_nan(y)) { return d_add(x, y); }
    let unit = ((x.y - 0x3FF00000u) | x.x) == 0u;
    let m = ((y.y >> 31u) & 1u) | ((x.y >> 30u) & 2u);
    let ix = x.y & 0x7FFFFFFFu;
    let iy = y.y & 0x7FFFFFFFu;
    let neg = (m & 1u) != 0u;
    if (!unit && (iy | y.x) == 0u) {
        if (m <= 1u) { return y; }
        return select(D64_PI, D64_NEG_PI, m == 3u);
    }
    if (!unit && (ix | x.x) == 0u) { return select(D64_PI_2, D64_NEG_PI_2, neg); }
    if (!unit && ix == 0x7FF00000u) {
        if (iy == 0x7FF00000u) {
            if (m == 0u) { return D64_PI_4; }
            if (m == 1u) { return D64_NEG_PI_4; }
            if (m == 2u) { return D64_3PI_4; }
            return D64_NEG_3PI_4;
        }
        if (m <= 1u) { return vec2<u32>(0u, select(0u, D64_SIGN, neg)); }
        return select(D64_PI, D64_NEG_PI, m == 3u);
    }
    if (!unit && ((ix + (64u << 20u)) < iy || iy == 0x7FF00000u)) { return select(D64_PI_2, D64_NEG_PI_2, neg); }
    var z = vec2<u32>(0u, 0u);
    if (unit || !((m & 2u) != 0u && (iy + (64u << 20u)) < ix)) {
        z = d64_atan(select(d_abs(d_div(y, x)), y, unit));
    }
    if (unit || m == 0u) { return z; }
    if (m == 1u) { return d_neg(z); }
    if (m == 2u) { return d_sub(D64_PI, d_sub(z, D64_PI_LO)); }
    return d_sub(d_sub(z, D64_PI_LO), D64_PI);
}
