// The passes over the geometry: each item drawn as a box of whole pixels (a triangle's box, one
// quad per tile row of a path layer's box, a point's block), its fragment made per pixel, then
// counted (per 64-pixel tile, or per pixel of the tiles being split) or published into the
// fragment lists. One pipeline does both, so what is counted is what is listed.

struct Params {
    width: u32,
    height: u32,
    tiles_x: u32,
    // 0 count per tile, 1 count per pixel of the tiles being split, 2 list.
    mode: u32,
    batch: u32,
    pool: u32,
    // This draw's first instance word, and the row of the chunk's first item.
    inst_base: u32,
    chunk_base: u32,
    // Where the split tiles' recount table starts in `member`, and the frame's tile count.
    recount: u32,
    tiles: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    pad3: u32,
    pad4: u32,
    pad5: u32,
}

@group(0) @binding(0) var<uniform> P: Params;
// One chunk of a producer's rows (meshes' triangles, paths' layers with their outlines and
// paints, or points' blocks).
@group(0) @binding(1) var<storage, read> chunk: array<u32>;
// This batch's instances: per triangle or block its row in the chunk; per path layer its row in
// the chunk and the tile row its quad spans.
@group(0) @binding(2) var<storage, read> inst: array<u32>;
// Per tile its batch, or SPLIT and where its pixels' batches start; then the recount table.
@group(0) @binding(3) var<storage, read> member: array<u32>;
// The counting passes' counters (`count`).
@group(0) @binding(4) var<storage, read_write> counters: array<atomic<u32>>;
// Per pixel, its list's head (record + 1, 0 for none) and its count.
@group(0) @binding(5) var<storage, read_write> pix: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> pool: array<u32>;
// The batch's allocation and overflow, then the frame's error and counts.
@group(0) @binding(7) var<storage, read_write> control: array<atomic<u32>>;

// The exact arm keeps a fragment's area in the pixel and its 16 cells' 8-bit areas (48 bytes); the
// approximate arm keeps only the mask at the order points (28 bytes).
override EXACT: bool = true;

const MODE_COUNT_TILES: u32 = 0u;
const MODE_COUNT_PIXELS: u32 = 1u;
const MODE_LIST: u32 = 2u;
const KIND_TRI: u32 = 0u;
const KIND_LAYER: u32 = 1u;
const KIND_BLOCK: u32 = 2u;
const SPLIT: u32 = 0x80000000u;
const AREA: u32 = 0x10000u;
const FULL: u32 = 0x20000u;
// A layer's record whose coverage may not be the core's (`cells.wgsl`): an area within its margin
// of a decision the core takes on it (listed, whole, its 8-bit coverage), or a pixel past the
// 64-bit port's bounds, read in 32 bits. The resolve flags its pixel `COVERAGE`.
const UNSURE: u32 = 0x40000u;
const LAYER_WORDS: u32 = 12u;
const BLOCK_WORDS: u32 = 8u;
const ERROR_EDGES: u32 = 2u;
const ERROR_BANDS: u32 = 3u;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) local: u32,
}

fn corner_ndc(x: u32, y: u32) -> vec4<f32> {
    return vec4<f32>(f32(x) / f32(P.width) * 2.0 - 1.0, 1.0 - f32(y) / f32(P.height) * 2.0, 0.0, 1.0);
}

// Corner `v` (0..6, two triangles) of the box x0..x1 by y0..y1.
fn quad(v: u32, x0: u32, y0: u32, x1: u32, y1: u32) -> vec4<f32> {
    var corners = array<u32, 6>(0u, 1u, 2u, 2u, 1u, 3u);
    let k = corners[v];
    return corner_ndc(select(x0, x1, (k & 1u) == 1u), select(y0, y1, k >= 2u));
}

fn box_of(at: u32) -> vec4<u32> {
    return vec4<u32>(chunk[at] & 0xffffu, chunk[at] >> 16u, chunk[at + 1u] & 0xffffu, chunk[at + 1u] >> 16u);
}

// Whether this pass makes pixel (x, y)'s fragments: every pixel when counting tiles, the split
// tiles' when counting pixels, the batch's when listing.
fn in_scope(x: u32, y: u32) -> bool {
    let t = (y / 64u) * P.tiles_x + x / 64u;
    if (P.mode == MODE_COUNT_TILES) {
        return true;
    }
    if (P.mode == MODE_COUNT_PIXELS) {
        return member[P.recount + t] != 0u;
    }
    let m = member[t];
    if ((m & SPLIT) == 0u) {
        return m == P.batch;
    }
    return member[(m & ~SPLIT) + (y % 64u) * 64u + x % 64u] == P.batch;
}

fn report(code: u32, x: u32, y: u32, count: u32, item: u32) {
    loop {
        let r = atomicCompareExchangeWeak(&control[2], 0u, code);
        if (r.exchanged) {
            atomicStore(&control[3], y * P.width + x);
            atomicStore(&control[4], count);
            atomicStore(&control[5], item);
            return;
        }
        if (r.old_value != 0u) {
            return;
        }
    }
}

// Counter `i` of a counting pass, 64 bits in two words, low first: the one add that wraps the low
// word carries into the high, so no number of fragments reads as an empty tile or pixel.
fn count(i: u32) {
    if (atomicAdd(&counters[2u * i], 1u) == 0xffffffffu) {
        atomicAdd(&counters[2u * i + 1u], 1u);
    }
}

// Counts or publishes one fragment. A list's place is taken with one atomic add and nothing is
// published unless it lies inside the pool: the bound is tested before the record is written and
// before the pixel's head is exchanged, and a pass that met it marks its batch, which is thrown
// away whole and drawn again split.
fn emit(kind: u32, row: u32, x: u32, y: u32, sub: u32, colour: u32, flags: u32, covered: Covered) {
    let t = (y / 64u) * P.tiles_x + x / 64u;
    if (P.mode == MODE_COUNT_TILES) {
        count(t);
        return;
    }
    if (P.mode == MODE_COUNT_PIXELS) {
        let r = member[P.recount + t];
        count(P.tiles + (r - 1u) * 4096u + (y % 64u) * 64u + x % 64u);
        return;
    }
    let index = atomicAdd(&control[0], 1u);
    if (index >= P.pool) {
        atomicStore(&control[1], 1u);
        return;
    }
    let p = y * P.width + x;
    var stride = 7u;
    if (EXACT) {
        stride = 12u;
    }
    let at = index * stride;
    pool[at + 1u] = (kind << 30u) | row;
    pool[at + 2u] = sub;
    pool[at + 3u] = colour;
    pool[at + 4u] = flags;
    pool[at + 5u] = p;
    pool[at + 6u] = 0u;
    if (EXACT) {
        pool[at + 7u] = bitcast<u32>(covered.area);
        for (var w = 0u; w < 4u; w++) {
            var bytes = 0u;
            for (var b = 0u; b < 4u; b++) {
                let a = coverage_byte(bitcast<u32>(covered.cells[4u * w + b]));
                bytes |= a << (8u * b);
            }
            pool[at + 8u + w] = bytes;
        }
    }
    pool[at] = atomicExchange(&pix[2u * p], index + 1u);
    atomicAdd(&pix[2u * p + 1u], 1u);
}

fn pixel_of(pos: vec4<f32>) -> vec2<u32> {
    return vec2<u32>(u32(pos.x), u32(pos.y));
}

@vertex
fn vs_tri(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> VOut {
    let local = inst[P.inst_base + i];
    let b = box_of(local * TRI_WORDS);
    return VOut(quad(v, b.x, b.y, b.z, b.w), local);
}

@fragment
fn fs_tri(in: VOut) -> @location(0) vec4<u32> {
    let at = pixel_of(in.pos);
    if (!in_scope(at.x, at.y)) {
        discard;
    }
    let t = in.local * TRI_WORDS;
    let mask = tri_mask(t, at.x, at.y);
    if (mask == 0u) {
        discard;
    }
    var covered: Covered;
    covered.area = 1.0;
    emit(KIND_TRI, P.chunk_base + in.local, at.x, at.y, 0u, tri_colour(t, at.x, at.y, mask),
        mask | select(0u, FULL, mask == 0xffffu), covered);
    return vec4<u32>(0u);
}

@vertex
fn vs_block(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> VOut {
    let local = inst[P.inst_base + i];
    let b = box_of(local * BLOCK_WORDS);
    return VOut(quad(v, b.x, b.y, b.z, b.w), local);
}

// A point's block (`points::Blocks::raster`): every pixel of it covered whole, its sub-order its
// write's place in CE's order (`Block::sub`, in 32 bits as the core truncates it).
@fragment
fn fs_block(in: VOut) -> @location(0) vec4<u32> {
    let at = pixel_of(in.pos);
    if (!in_scope(at.x, at.y)) {
        discard;
    }
    let b = in.local * BLOCK_WORDS;
    let a = bitcast<u32>(i32(at.x) - i32_at(b + 2u));
    let c = bitcast<u32>(i32(at.y) - i32_at(b + 3u));
    let sub = (a * chunk[b + 4u] + c) * chunk[b + 5u] + chunk[b + 6u];
    var covered: Covered;
    covered.area = 1.0;
    emit(KIND_BLOCK, P.chunk_base + in.local, at.x, at.y, sub, chunk[b + 7u], 0xffffu | FULL, covered);
    return vec4<u32>(0u);
}

struct LayerOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) @interpolate(flat) local: u32,
}

// A path layer's quad over one tile row of its box: every pixel it may touch there, once.
@vertex
fn vs_layer(@builtin(vertex_index) v: u32, @builtin(instance_index) i: u32) -> LayerOut {
    let local = inst[P.inst_base + 2u * i];
    let row = inst[P.inst_base + 2u * i + 1u];
    let b = box_of(local * LAYER_WORDS);
    let y0 = max(b.y, row * 64u);
    let y1 = min(b.w, row * 64u + 64u);
    return LayerOut(quad(v, b.x, y0, b.z, max(y0, y1)), local);
}

// A layer's header (LAYER_WORDS): its box; its paint's kind (0 one colour, 1 linear gradient, 2
// lit) | opaque << 8; its one colour; its paint's block; its runs' block; its first band and band
// count; its bands' list; its edges; its band lists' entries.
fn layer_colour(h: u32, x: u32, y: u32) -> u32 {
    let kind = chunk[h + 2u] & 255u;
    let b = box_of(h);
    if (kind == 1u) {
        return gradient_colour(chunk[h + 4u], chunk[h + 5u], b.w - b.y, y - b.y, x);
    }
    if (kind == 2u) {
        return lit_colour(chunk[h + 4u], vec2<f32>(f32(x - b.x) + 0.5, f32(y - b.y) + 0.5));
    }
    return chunk[h + 3u];
}

@fragment
fn fs_layer(in: LayerOut) -> @location(0) vec4<u32> {
    let at = pixel_of(in.pos);
    if (!in_scope(at.x, at.y)) {
        discard;
    }
    let h = in.local * LAYER_WORDS;
    let b = box_of(h);
    let origin = vec2<f32>(f32(at.x - b.x), f32(at.y - b.y));
    var covered: Covered;
    var flags = 0u;
    if (EXACT) {
        // The core covers its tile's row of the layer's box (`path`'s `Producer::fragments`):
        // from `lo`, its left side less one, to `hi`, its right side plus one.
        let band = band_of(h, at.y);
        let left = max(at.x / 64u * 64u, b.x);
        let reach = f32(min(at.x / 64u * 64u + 64u, b.z) + 1u - at.x);
        let seen = classify(h, band, origin, reach);
        let rounding = sum_rounding(seen.rows, seen.pairs, at.x + 2u - left);
        if (seen.certain && rounding < 0x1p-30f) {
            // No edge reaches into the pixel: the core's sum there rounds within 2^-30 of the
            // winding's 0 or 1, and its snap (1e-9) takes it there.
            if (seen.winding == 0) {
                discard;
            }
            covered.area = 1.0;
            for (var s = 0u; s < 16u; s++) {
                covered.cells[s] = 1.0;
            }
            flags = 0xffffu | AREA | FULL;
        } else if (exact_cells(h, band, at.x, at.y)) {
            let area = decide_area(rounding);
            if (!area.listed) {
                discard;
            }
            covered.area = bitcast<f32>(area.bits);
            for (var s = 0u; s < 16u; s++) {
                covered.cells[s] = bitcast<f32>(d_to_f32_rne(cells64[s]));
            }
            // The record's mask is the 32-bit winding, which no decision reads: the resolve
            // takes an area's order points from its cells, and the fringe's from 64-bit edges.
            flags = layer_mask(h, band, origin) | AREA | select(0u, FULL, covered.area >= 1.0)
                | select(UNSURE, 0u, area.sure);
        } else {
            covered = cover(h, at.y, origin);
            if (covered.over != 0u) {
                report(ERROR_EDGES, at.x, at.y, covered.over, P.chunk_base + in.local);
                discard;
            }
            if (covered.bands != 0u) {
                report(ERROR_BANDS, at.x, at.y, covered.bands, P.chunk_base + in.local);
                discard;
            }
            flags = covered.mask | AREA | select(0u, FULL, covered.area >= 1.0) | UNSURE;
        }
    } else {
        let mask = layer_mask(h, band_of(h, at.y), origin);
        if (mask == 0u) {
            discard;
        }
        flags = mask | select(0u, FULL, mask == 0xffffu);
    }
    emit(KIND_LAYER, P.chunk_base + in.local, at.x, at.y, 0u, layer_colour(h, at.x, at.y), flags, covered);
    return vec4<u32>(0u);
}
