// Colour as the core makes it: Cairo's premultiplication of a solid source, sRGB's encoding,
// pixman's linear gradient (its fetch and its walker, in the walker's own 32-bit floats), and a
// colour lit across a face by its corners' shares of light. The core computes all but the walker
// in 64-bit floats; here they are 32-bit, so a channel may land one level away.

fn pack_rgba(c: vec4<u32>) -> u32 {
    return (c.x & 255u) | ((c.y & 255u) << 8u) | ((c.z & 255u) << 16u) | ((c.w & 255u) << 24u);
}

fn unpack_rgba(v: u32) -> vec4<u32> {
    return vec4<u32>(v & 255u, (v >> 8u) & 255u, (v >> 16u) & 255u, v >> 24u);
}

// `composite::premultiply`: straight RGBA clamped, premultiplied to 16 bits with rounding, then
// truncated to 8.
fn short8(d: f32) -> u32 {
    return u32(clamp(d * 65535.0 + 0.5, 0.0, 65535.0)) >> 8u;
}

fn premultiply(c: vec4<f32>) -> u32 {
    let k = clamp(c, vec4<f32>(0.0), vec4<f32>(1.0));
    return pack_rgba(vec4<u32>(short8(k.x * k.w), short8(k.y * k.w), short8(k.z * k.w), short8(k.w)));
}

// `composite::srgb_encode` (the core reads it from a table within 2e-5 of it: `shade::encode`).
fn srgb_encode(linear: f32) -> f32 {
    let v = clamp(linear, 0.0, 1.0);
    if (v <= 0.0031308) {
        return 12.92 * v;
    }
    return 1.055 * pow(v, 1.0 / 2.4) - 0.055;
}

fn f32_at(i: u32) -> f32 {
    return bitcast<f32>(chunk[i]);
}

fn i32_at(i: u32) -> i32 {
    return bitcast<i32>(chunk[i]);
}

// `gradient::walker`: pixman's gradient walker under pad, at `pos` (16.16), premultiplied. A
// gradient block: the stop count, then per stop its position (16.16) and its colour as 16-bit
// shorts (r | g << 16, b | a << 16).
fn walker(g: u32, pos: i32) -> u32 {
    let count = chunk[g];
    let stops = g + 1u;
    var n = 0u;
    for (var i = 0u; i < count; i++) {
        if (pos >= i32_at(stops + 3u * i)) {
            n = i + 1u;
        } else {
            break;
        }
    }
    let first = stops;
    let last = stops + 3u * (count - 1u);
    var left = first;
    var right = first;
    var pad = false;
    if (n == 0u) {
        pad = true;
    } else if (n == count) {
        left = last;
        right = last;
        pad = true;
    } else {
        left = stops + 3u * (n - 1u);
        right = stops + 3u * n;
    }
    let k = 1.0 / 257.0;
    let l = vec4<f32>(
        f32(chunk[left + 1u] & 0xffffu), f32(chunk[left + 1u] >> 16u),
        f32(chunk[left + 2u] & 0xffffu), f32(chunk[left + 2u] >> 16u)) * k;
    let r = vec4<f32>(
        f32(chunk[right + 1u] & 0xffffu), f32(chunk[right + 1u] >> 16u),
        f32(chunk[right + 2u] & 0xffffu), f32(chunk[right + 2u] >> 16u)) * k;
    let lx = f32(i32_at(left)) * (1.0 / 65536.0);
    let rx = f32(i32_at(right)) * (1.0 / 65536.0);
    let inv255 = 1.0 / 255.0;
    var s = vec4<f32>(0.0);
    var b = (l + r) / 510.0;
    if (!pad && (rx - lx) != 0.0) {
        let w = 1.0 / (rx - lx);
        s = (r - l) * w * inv255;
        b = (l * rx - r * lx) * w * inv255;
    }
    let y = f32(pos) * (1.0 / 65536.0);
    let a = 255.0 * (s.w * y + b.w);
    let rgb = a * (s.xyz * y + b.xyz) + 0.5;
    return pack_rgba(vec4<u32>(
        u32(clamp(rgb.x, 0.0, 255.0)),
        u32(clamp(rgb.y, 0.0, 255.0)),
        u32(clamp(rgb.z, 0.0, 255.0)),
        u32(clamp(a + 0.5, 0.0, 255.0))));
}

// The bits of a nonzero two-word magnitude.
fn bit_length(lo: u32, hi: u32) -> u32 {
    if (hi != 0u) {
        return 33u + firstLeadingBit(hi);
    }
    return 1u + firstLeadingBit(lo);
}

// `gradient::position`'s step `(inc * j as f64) as i64`, exactly, as a wide integer (`wide.wgsl`)
// saturated at 2^62: the run's step `|inc| = m * 2^e` (m below 2^53, its sign in the second word's
// top bit; `upload::step_words`) times |j| as an integer of up to 84 bits, rounded to 53
// significant bits half to even as a 64-bit float's product is, then truncated toward zero.
fn exact_step(m_lo: u32, m_hi_word: u32, e_word: u32, j: i32) -> vec2<u32> {
    let m_hi = m_hi_word & 0x7fffffffu;
    let negative = ((m_hi_word >> 31u) != 0u) != (j < 0);
    let a = w_magnitude(j);
    let p0 = w_umul(m_lo, a);
    let p1 = w_umul(m_hi, a);
    var w0 = p0.x;
    var w1 = p0.y + p1.x;
    let w2 = p1.y + select(0u, 1u, w1 < p0.y);
    if ((w0 | w1 | w2) == 0u) {
        return vec2<u32>(0u);
    }
    var bits = 1u + firstLeadingBit(w0);
    if (w2 != 0u) {
        bits = 65u + firstLeadingBit(w2);
    } else if (w1 != 0u) {
        bits = 33u + firstLeadingBit(w1);
    }
    var e = bitcast<i32>(e_word);
    if (bits > 53u) {
        let d = bits - 53u;
        let rem = w0 & ((1u << d) - 1u);
        let half = 1u << (d - 1u);
        var q0 = (w0 >> d) | (w1 << (32u - d));
        var q1 = (w1 >> d) | (w2 << (32u - d));
        if (rem > half || (rem == half && (q0 & 1u) == 1u)) {
            q0 += 1u;
            q1 += select(0u, 1u, q0 == 0u);
        }
        w0 = q0;
        w1 = q1;
        e += i32(d);
    }
    let length = i32(bit_length(w0, w1));
    var r = vec2<u32>(0u);
    if (e >= 0) {
        if (e + length > 62) {
            r = vec2<u32>(0u, 0x40000000u);
        } else if (e >= 32) {
            r = vec2<u32>(0u, w0 << u32(e - 32));
        } else if (e > 0) {
            r = vec2<u32>(w0 << u32(e), (w1 << u32(e)) | (w0 >> u32(32 - e)));
        } else {
            r = vec2<u32>(w0, w1);
        }
    } else if (e > -64) {
        let sh = u32(-e);
        if (sh >= 32u) {
            r = vec2<u32>(w1 >> (sh - 32u), 0u);
        } else {
            r = vec2<u32>((w0 >> sh) | (w1 << (32u - sh)), w1 >> sh);
        }
    }
    return select(r, w_neg(r), negative);
}

// `gradient::position` for run `run` (its words from its start: start, the parameter there as
// two words, its step's three) at pixel `x`: exactly the core's, then clamped to 32 bits, past
// which every position is past the same end of the stops.
fn run_position(run: u32, x: u32) -> i32 {
    let step = exact_step(chunk[run + 3u], chunk[run + 4u], chunk[run + 5u], i32(x) - i32(chunk[run]));
    let p = w_add(vec2<u32>(chunk[run + 1u], chunk[run + 2u]), step);
    let lo = p.x;
    let hi = bitcast<i32>(p.y);
    if (hi > 0 || (hi == 0 && lo > 0x7fffffffu)) {
        return 2147483647;
    }
    if (hi < -1 || (hi == -1 && lo < 0x80000000u)) {
        return -2147483647 - 1;
    }
    return bitcast<i32>(lo);
}

// `path::Layer::colour` for a linear gradient (`gradient::Linear::at`): pixman's parameter at the
// pixel's composite run's start, its 64-bit fixed-point fetch taken when the frame is packed
// (`GradientRow::parameter`, the core's own), and walked to the pixel exactly as the core walks it
// (`run_position`). Runs block: per row of the layer's box, its first run and count; then per
// run RUN_WORDS (6) words.
fn gradient_colour(g: u32, runs: u32, rows: u32, row: u32, x: u32) -> u32 {
    let first = chunk[runs + 2u * row];
    let count = chunk[runs + 2u * row + 1u];
    // A row with no run is one the core covers nowhere: no colour of its own to read.
    if (count == 0u) {
        return 0u;
    }
    let at = runs + 2u * rows + 6u * first;
    var i = 0u;
    for (; i < count; i++) {
        if (chunk[at + 6u * i] > x) {
            break;
        }
    }
    // Before the row's first run (a pixel the core covers by none) the first run's line is read.
    return walker(g, run_position(at + 6u * max(i, 1u) - 6u, x));
}

// `shade::FaceShares::at` and `path::Lit::colour` at a pixel's centre, `at` in the layer's
// coordinates. A lit block: linear rgb, alpha; per triangle (2) its corner, edges, inverse and
// shares; the diagonal's origin and direction, its side and the side's kind (0 zero, 1 infinite,
// 2 finite).
fn lit_share(l: u32, at: vec2<f32>) -> f32 {
    let origin = vec2<f32>(f32_at(l + 24u), f32_at(l + 25u));
    let along = vec2<f32>(f32_at(l + 26u), f32_at(l + 27u));
    let side = f32_at(l + 28u);
    let kind = chunk[l + 29u];
    let s = along.x * (at.y - origin.y) - along.y * (at.x - origin.x);
    let first = kind != 0u && (kind == 1u || s * side >= 0.0);
    let t = l + 4u + select(10u, 0u, first);
    let corner = vec2<f32>(f32_at(t), f32_at(t + 1u));
    let e1 = vec2<f32>(f32_at(t + 2u), f32_at(t + 3u));
    let e2 = vec2<f32>(f32_at(t + 4u), f32_at(t + 5u));
    let inverse = f32_at(t + 6u);
    let shares = vec3<f32>(f32_at(t + 7u), f32_at(t + 8u), f32_at(t + 9u));
    if (inverse == 0.0) {
        return (shares.x + shares.y + shares.z) / 3.0;
    }
    let d = at - corner;
    let b = (d.x * e2.y - d.y * e2.x) * inverse;
    let c = (e1.x * d.y - e1.y * d.x) * inverse;
    let w = max(vec3<f32>(1.0 - b - c, b, c), vec3<f32>(0.0));
    return dot(w, shares) / (w.x + w.y + w.z);
}

fn lit_colour(l: u32, at: vec2<f32>) -> u32 {
    let share = lit_share(l, at);
    let linear = vec3<f32>(f32_at(l), f32_at(l + 1u), f32_at(l + 2u));
    let c = linear * share;
    return premultiply(vec4<f32>(srgb_encode(c.x), srgb_encode(c.y), srgb_encode(c.z), f32_at(l + 3u)));
}
