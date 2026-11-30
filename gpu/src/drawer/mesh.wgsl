// A mesh triangle's fragment, as `mesh::Meshes::raster` makes it: its mask at the 16 order points
// from exact integer edge functions on the snapped corners (1/256 pixel), with the core's bias for
// a point on an edge two triangles share, and its colour read at the centroid of the points it
// covers (`shade::TriangleColour::at`).
//
// A triangle's row (TRI_WORDS): its box (x0 | y0 << 16, x1 | y1 << 16); flags (colour kind in bits
// 0..1, `narrow` bit 2); its one colour, packed; per edge `[a, b, c low, c high]`, `c` the edge's
// constant with its bias, moved to the box's corner; its three colour planes (`a, b, c` on the
// pixel plane, moved to the box's corner) and its alpha. `narrow`: every edge function inside the
// box fits 32 bits, and is evaluated so; otherwise in 64.

const TRI_WORDS: u32 = 28u;

// Each order point's place in its pixel, in 1/256 pixel (`composite::sample_fixed`).
var<private> SFX: array<i32, 16> = array<i32, 16>(
    8, 120, 184, 216, 40, 72, 136, 232, 24, 104, 168, 200, 56, 88, 152, 248);
var<private> SFY: array<i32, 16> = array<i32, 16>(
    24, 8, 40, 56, 120, 72, 88, 104, 168, 136, 184, 152, 216, 200, 248, 232);

fn tri_mask(t: u32, x: u32, y: u32) -> u32 {
    let x0 = chunk[t] & 0xffffu;
    let y0 = chunk[t] >> 16u;
    let lx = i32((x - x0) * 256u);
    let ly = i32((y - y0) * 256u);
    var mask = 0u;
    if ((chunk[t + 2u] & 4u) != 0u) {
        var base: array<i32, 3>;
        var ea: array<i32, 3>;
        var eb: array<i32, 3>;
        for (var k = 0u; k < 3u; k++) {
            let e = t + 4u + 4u * k;
            ea[k] = i32_at(e);
            eb[k] = i32_at(e + 1u);
            base[k] = i32_at(e + 2u) + ea[k] * ly + eb[k] * lx;
        }
        for (var s = 0u; s < 16u; s++) {
            var inside = true;
            for (var k = 0u; k < 3u; k++) {
                if (base[k] + ea[k] * SFY[s] + eb[k] * SFX[s] < 0) {
                    inside = false;
                }
            }
            if (inside) {
                mask |= 1u << s;
            }
        }
        return mask;
    }
    var wbase: array<vec2<u32>, 3>;
    var wa: array<i32, 3>;
    var wb: array<i32, 3>;
    for (var k = 0u; k < 3u; k++) {
        let e = t + 4u + 4u * k;
        wa[k] = i32_at(e);
        wb[k] = i32_at(e + 1u);
        let c = vec2<u32>(chunk[e + 2u], chunk[e + 3u]);
        wbase[k] = w_add(w_add(c, w_mul(wa[k], ly)), w_mul(wb[k], lx));
    }
    for (var s = 0u; s < 16u; s++) {
        var inside = true;
        for (var k = 0u; k < 3u; k++) {
            let at = w_add(wbase[k], w_add(w_mul(wa[k], SFY[s]), w_mul(wb[k], SFX[s])));
            if (!w_nonneg(at)) {
                inside = false;
            }
        }
        if (inside) {
            mask |= 1u << s;
        }
    }
    return mask;
}

fn tri_colour(t: u32, x: u32, y: u32, mask: u32) -> u32 {
    let kind = chunk[t + 2u] & 3u;
    if (kind == 0u) {
        return chunk[t + 3u];
    }
    let x0 = chunk[t] & 0xffffu;
    let y0 = chunk[t] >> 16u;
    var at = vec2<f32>(f32(x - x0) + 0.5, f32(y - y0) + 0.5);
    if (mask != 0xffffu) {
        var sum = vec2<f32>(0.0);
        for (var s = 0u; s < 16u; s++) {
            if ((mask & (1u << s)) != 0u) {
                sum += vec2<f32>(f32(SFX[s]), f32(SFY[s])) / 256.0;
            }
        }
        at = vec2<f32>(f32(x - x0), f32(y - y0)) + sum / f32(countOneBits(mask));
    }
    var rgb: array<f32, 3>;
    for (var k = 0u; k < 3u; k++) {
        let p = t + 16u + 3u * k;
        var v = clamp(f32_at(p) + f32_at(p + 1u) * at.x + f32_at(p + 2u) * at.y, 0.0, 1.0);
        if (kind == 2u) {
            v = srgb_encode(v);
        }
        rgb[k] = v;
    }
    return premultiply(vec4<f32>(rgb[0], rgb[1], rgb[2], f32_at(t + 25u)));
}
