// Wide integers for the exact tests: a signed 64-bit integer as vec2<u32>(low, high), two's
// complement. WebGPU's core has no 64-bit integer; a mesh triangle's edge functions, in 1/256
// pixel on corners up to the core's guard band (65,536 pixels out), reach 2^50.

fn w_from_i32(v: i32) -> vec2<u32> {
    return vec2<u32>(bitcast<u32>(v), select(0u, 0xffffffffu, v < 0));
}

fn w_add(a: vec2<u32>, b: vec2<u32>) -> vec2<u32> {
    let lo = a.x + b.x;
    let carry = select(0u, 1u, lo < a.x);
    return vec2<u32>(lo, a.y + b.y + carry);
}

fn w_neg(a: vec2<u32>) -> vec2<u32> {
    return w_add(vec2<u32>(~a.x, ~a.y), vec2<u32>(1u, 0u));
}

// The 64-bit product of two 32-bit unsigned integers, from their 16-bit halves.
fn w_umul(x: u32, y: u32) -> vec2<u32> {
    let xl = x & 0xffffu;
    let xh = x >> 16u;
    let yl = y & 0xffffu;
    let yh = y >> 16u;
    let p0 = xl * yl;
    let p1 = xl * yh;
    let p2 = xh * yl;
    let p3 = xh * yh;
    let mid = p1 + p2;
    let mid_carry = select(0u, 0x10000u, mid < p1);
    let lo = p0 + (mid << 16u);
    let lo_carry = select(0u, 1u, lo < p0);
    return vec2<u32>(lo, p3 + (mid >> 16u) + mid_carry + lo_carry);
}

fn w_magnitude(v: i32) -> u32 {
    return select(bitcast<u32>(v), ~bitcast<u32>(v) + 1u, v < 0);
}

// The exact product of two signed 32-bit integers.
fn w_mul(a: i32, b: i32) -> vec2<u32> {
    let p = w_umul(w_magnitude(a), w_magnitude(b));
    return select(p, w_neg(p), (a < 0) != (b < 0));
}

fn w_nonneg(a: vec2<u32>) -> bool {
    return (a.y & 0x80000000u) == 0u;
}
