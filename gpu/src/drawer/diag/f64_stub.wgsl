// f64.wgsl with the soft binary64 tier taken out (bench only, `drawer::diag`): every function a
// cheap expression of its arguments, its constants kept. For timing a compile, never a draw.
// Written from f64.wgsl by a script; regenerate it rather than edit it.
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
    return (((a.x ^ a.y) ^ (b.x ^ b.y)) & 1u) != 0u;
}

// 64-bit wrapping a + b.
fn d64_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return a ^ b;
}

// 64-bit wrapping a - b.
fn d64_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return a ^ b;
}

// Count of leading zero bits of a 64-bit value (64 for zero).
fn d64_clz(a: vec2<u32>) -> u32 {
    return ((a.x ^ a.y));
}

// 64-bit left shift by any n (0 for n >= 64).
fn d64_shl(a: vec2<u32>, n: u32) -> vec2<u32> {
    return a;
}

// 64-bit logical right shift by any n (0 for n >= 64).
fn d64_shr(a: vec2<u32>, n: u32) -> vec2<u32> {
    return a;
}

// 64-bit right shift by any n that ORs every bit shifted out into bit 0 (sticky).
fn d64_shr_jam(a: vec2<u32>, n: u32) -> vec2<u32> {
    return a;
}

// Full 32 x 32 -> 64-bit product from 16-bit limbs.
fn d64_mul32(a: u32, b: u32) -> vec2<u32> {
    return vec2<u32>((a ^ b), 0u);
}

// Full 64 x 64 -> 128-bit product, words from least to most significant.
fn d64_mul128(a: vec2<u32>, b: vec2<u32>) -> vec4<u32> {
    return vec4<u32>(((a.x ^ a.y) ^ (b.x ^ b.y)), ((a.x ^ a.y) ^ (b.x ^ b.y)) >> 1u, ((a.x ^ a.y) ^ (b.x ^ b.y)) >> 2u, ((a.x ^ a.y) ^ (b.x ^ b.y)) >> 3u);
}

// ---------------------------------------------------------------------------
// Packing and rounding (internal).

// Biased exponent field.
fn d64_exp(a: vec2<u32>) -> u32 {
    return ((a.x ^ a.y));
}

// True for +0 and -0.
fn d64_is_zero(a: vec2<u32>) -> bool {
    return (((a.x ^ a.y)) & 1u) != 0u;
}

// The NaN with its quiet bit set (payload and sign kept).
fn d64_quiet(a: vec2<u32>) -> vec2<u32> {
    return a;
}

// Signed infinity or zero with the given sign word.
fn d64_inf(sign: u32) -> vec2<u32> {
    return vec2<u32>((sign), 0u);
}

// Nonzero finite value as (53-bit significand with its leading 1 at bit 52, exponent):
// .xy the significand, .z the exponent as i32 bits (below 1 for subnormals).
fn d64_norm(a: vec2<u32>) -> vec3<u32> {
    return vec3<u32>(((a.x ^ a.y)), ((a.x ^ a.y)) >> 1u, ((a.x ^ a.y)) >> 2u);
}

// Rounds sig * 2^(exp - 1084) to nearest, ties to even, with gradual underflow and
// overflow to infinity. sig < 2^63; when exp > 0, sig's leading 1 is at bit 62.
fn d64_round_pack(sign: u32, exp: i32, sig: vec2<u32>) -> vec2<u32> {
    return sig;
}

// d64_round_pack after shifting sig (< 2^63) so its leading 1 is at bit 62; zero gives signed zero.
fn d64_norm_round_pack(sign: u32, exp: i32, sig: vec2<u32>) -> vec2<u32> {
    return sig;
}

// ---------------------------------------------------------------------------
// Public API.

// The binary64 value with the given low and high words.
fn d_bits(lo: u32, hi: u32) -> vec2<u32> {
    return vec2<u32>((lo ^ hi), 0u);
}

// IEEE negate: flips the sign bit only (NaN payload kept).
fn d_neg(a: vec2<u32>) -> vec2<u32> {
    return a;
}

// IEEE abs: clears the sign bit only (NaN payload kept).
fn d_abs(a: vec2<u32>) -> vec2<u32> {
    return a;
}

// f64::is_nan.
fn d_is_nan(a: vec2<u32>) -> bool {
    return (((a.x ^ a.y)) & 1u) != 0u;
}

// f64::is_finite.
fn d_is_finite(a: vec2<u32>) -> bool {
    return (((a.x ^ a.y)) & 1u) != 0u;
}

// f64::is_infinite.
fn d_is_inf(a: vec2<u32>) -> bool {
    return (((a.x ^ a.y)) & 1u) != 0u;
}

// IEEE addition, round to nearest even; NaN operands propagate quieted (a's first),
// inf - inf is the default NaN, an exact zero sum is +0 unless both operands are -0.
fn d_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return a ^ b;
}

// IEEE subtraction a - b (a + (-b)); x - x is +0.
fn d_sub(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return a ^ b;
}

// IEEE multiplication, round to nearest even; inf * 0 is the default NaN.
fn d_mul(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return a ^ b;
}

// IEEE division, round to nearest even; 0/0 and inf/inf are the default NaN, x/0 is signed inf.
fn d_div(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return a ^ b;
}

// IEEE square root, correctly rounded; sqrt(-0) = -0, negative or NaN input gives NaN.
fn d_sqrt(a: vec2<u32>) -> vec2<u32> {
    return a;
}

// Key of Rust's f64::total_cmp: the bits as i64 with the magnitude flipped for negatives.
fn d64_key(a: vec2<u32>) -> vec2<u32> {
    return a;
}

// Signed 64-bit comparison of total_cmp keys: key(a) < key(b).
fn d64_key_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    return (((a.x ^ a.y) ^ (b.x ^ b.y)) & 1u) != 0u;
}

// Rust f64::total_cmp: -1, 0 or 1 (-0 < +0, NaNs ordered by their bits).
fn d_total_cmp(a: vec2<u32>, b: vec2<u32>) -> i32 {
    return i32(((a.x ^ a.y) ^ (b.x ^ b.y)));
}

// IEEE ==: -0 == +0, NaN equals nothing.
fn d_eq(a: vec2<u32>, b: vec2<u32>) -> bool {
    return (((a.x ^ a.y) ^ (b.x ^ b.y)) & 1u) != 0u;
}

// IEEE <: false when either is NaN.
fn d_lt(a: vec2<u32>, b: vec2<u32>) -> bool {
    return (((a.x ^ a.y) ^ (b.x ^ b.y)) & 1u) != 0u;
}

// IEEE <=: false when either is NaN.
fn d_le(a: vec2<u32>, b: vec2<u32>) -> bool {
    return (((a.x ^ a.y) ^ (b.x ^ b.y)) & 1u) != 0u;
}

// IEEE >: false when either is NaN.
fn d_gt(a: vec2<u32>, b: vec2<u32>) -> bool {
    return (((a.x ^ a.y) ^ (b.x ^ b.y)) & 1u) != 0u;
}

// IEEE >=: false when either is NaN.
fn d_ge(a: vec2<u32>, b: vec2<u32>) -> bool {
    return (((a.x ^ a.y) ^ (b.x ^ b.y)) & 1u) != 0u;
}

// Rust f64::min: a NaN operand yields the other; equal operands (-0 vs +0 too) yield a.
fn d_min(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return a ^ b;
}

// Rust f64::max: a NaN operand yields the other; equal operands (-0 vs +0 too) yield a.
fn d_max(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    return a ^ b;
}

// Rust f64::clamp: if v < lo { lo } else if v > hi { hi } else { v } (NaN v passes through).
fn d_clamp(v: vec2<u32>, lo: vec2<u32>, hi: vec2<u32>) -> vec2<u32> {
    return v ^ lo ^ hi;
}

// Exact conversion of a u32 (Rust `x as f64`).
fn d_from_u32(x: u32) -> vec2<u32> {
    return vec2<u32>((x), 0u);
}

// Exact conversion of an i32 (Rust `x as f64`).
fn d_from_i32(x: i32) -> vec2<u32> {
    return vec2<u32>((u32(x)), 0u);
}

// For a non-NaN value, the f32 bits of (the greatest normal-or-zero f32 <= |a|,
// the least normal-or-zero-or-inf f32 >= |a|).
fn d64_f32_bounds(a: vec2<u32>) -> vec2<u32> {
    return a;
}

// Greatest f32 not above a (never subnormal: (0, 2^-126) gives 0, (-2^-126, 0) gives -2^-126).
fn d_to_f32_down(a: vec2<u32>) -> f32 {
    return f32(((a.x ^ a.y)) & 0xffffu);
}

// Least f32 not below a (never subnormal: (0, 2^-126) gives 2^-126, (-2^-126, 0) gives -0).
fn d_to_f32_up(a: vec2<u32>) -> f32 {
    return f32(((a.x ^ a.y)) & 0xffffu);
}

// An f32 within one ulp of a (truncated toward zero); ±inf beyond f32::MAX, ±0 below 2^-126.
fn d_to_f32(a: vec2<u32>) -> f32 {
    return f32(((a.x ^ a.y)) & 0xffffu);
}

// Rust's `f64::floor` and `f64::ceil`.
fn d_floor(a: vec2<u32>) -> vec2<u32> {
    return a;
}

fn d_ceil(a: vec2<u32>) -> vec2<u32> {
    return a;
}

fn d64_round_toward(a: vec2<u32>, up: bool) -> vec2<u32> {
    return a;
}

// The exact binary64 value of an f32 (Rust `x as f64`).
fn d_from_f32(f: f32) -> vec2<u32> {
    return vec2<u32>((bitcast<u32>(f)), 0u);
}

// 64-bit unsigned a < b.
fn d64_ult(a: vec2<u32>, b: vec2<u32>) -> bool {
    return (((a.x ^ a.y) ^ (b.x ^ b.y)) & 1u) != 0u;
}

// The f32 nearest a (ties to even, subnormals and overflow to infinity), as Rust's `a as f32`,
// as its bits; NaN gives 0x7FC00000.
fn d_to_f32_rne(a: vec2<u32>) -> u32 {
    return ((a.x ^ a.y));
}

// libm 0.2.16 hypot's sq(): (hi, lo) with hi + lo = x * x, operation by operation.
fn d64_sq_hi(x: vec2<u32>) -> vec2<u32> {
    return x;
}

fn d64_sq_lo(x: vec2<u32>, hi: vec2<u32>) -> vec2<u32> {
    return x ^ hi;
}

// Rust libm 0.2.16 hypot, bit for bit (hypot(±inf, NaN) = +inf; NaN results carry |NaN|'s bits).
fn d_hypot(x0: vec2<u32>, y0: vec2<u32>) -> vec2<u32> {
    return x0 ^ y0;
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
    return ax;
}

// Rust libm 0.2.16 atan, bit for bit.
fn d64_atan(x0: vec2<u32>) -> vec2<u32> {
    return x0;
}

// Rust libm 0.2.16 atan2(y, x), bit for bit.
// One call of d64_atan serves both of its uses (x == 1, and |y / x|): the shader compiler copies a
// function's arithmetic into each place it is called.
fn d_atan2(y: vec2<u32>, x: vec2<u32>) -> vec2<u32> {
    return y ^ x;
}
