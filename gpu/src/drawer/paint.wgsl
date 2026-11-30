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

// `gradient::walker`: pixman's gradient walker under pad, at `pos` (16.16), premultiplied.
// A gradient block: transform (9 floats, 16.16 scaled to 1), offset (2 ints), p1 and p2 - p1 (2
// floats each, scaled to 1, the difference taken exactly before it is rounded), the stop count, then per stop its position (16.16) and its colour as
// 16-bit shorts (r | g << 16, b | a << 16).
fn walker(g: u32, pos: i32) -> u32 {
    let count = chunk[g + 15u];
    let stops = g + 16u;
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

// `gradient::Linear::parameter`: the parameter (16.16, truncated) at pixel (x, y) and its step per
// pixel along a row, in reals rather than pixman's fixed point.
fn gradient_parameter(g: u32, x: i32, y: i32) -> vec2<f32> {
    let px = f32(x + i32_at(g + 9u)) + 0.5;
    let py = f32(y + i32_at(g + 10u)) + 0.5;
    let v0 = f32_at(g) * px + f32_at(g + 1u) * py + f32_at(g + 2u);
    let v1 = f32_at(g + 3u) * px + f32_at(g + 4u) * py + f32_at(g + 5u);
    let v2 = f32_at(g + 6u) * px + f32_at(g + 7u) * py + f32_at(g + 8u);
    let p1 = vec2<f32>(f32_at(g + 11u), f32_at(g + 12u));
    let d = vec2<f32>(f32_at(g + 13u), f32_at(g + 14u));
    let l = d.x * d.x + d.y * d.y;
    let along = d.x * (v0 - p1.x * v2) + d.y * (v1 - p1.y * v2);
    let t = 65536.0 * along / (l * v2);
    let inc = 65536.0 * (d.x * f32_at(g) + d.y * f32_at(g + 3u)) / (l * v2);
    return vec2<f32>(trunc(t), inc);
}

// `path::Layer::colour` for a linear gradient: its colour fetched from its composite run's start.
// Runs block: per row of the layer's box, its first run and count; then the runs' starts.
fn gradient_colour(g: u32, runs: u32, rows: u32, row: u32, x: u32, y: u32) -> u32 {
    let first = chunk[runs + 2u * row];
    let count = chunk[runs + 2u * row + 1u];
    let starts = runs + 2u * rows + first;
    var i = 0u;
    for (; i < count; i++) {
        if (chunk[starts + i] > x) {
            break;
        }
    }
    var start = x;
    if (i > 0u) {
        start = chunk[starts + i - 1u];
    }
    let p = gradient_parameter(g, i32(start), i32(y));
    let step = trunc(p.y * f32(x - start));
    let pos = clamp(p.x + step, -1073741824.0, 1073741824.0);
    return walker(g, i32(pos));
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
