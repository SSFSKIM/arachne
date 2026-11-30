// The resolve's table (`upload::table` writes it): a header of HEAD_WORDS words, each where one
// part starts, in words, then the parts. Every 64-bit float is two words, low first, read with
// `td`; an index that may be none is `NONE`.
//
// - H_TRI, H_LAYER, H_BLOCK: per item (RES_WORDS): order, sub, surface, flags (T_OPAQUE,
//   T_CURVE, T_PATH); its depth plane a, b, c, err (64-bit); its identities (4 words); its snap
//   and wide shares (64-bit); its flat record's registry handle plus one (0 none); its plane's
//   a, b, c as 32-bit floats.
// - H_BACKGROUND: the frame's background, one pixel a word.
// - H_ENTRIES: per order index its leaf's object, part, the sub-orders each member draws, its
//   first place in H_ENTRY_OBJECTS; H_ENTRY_OBJECTS: the member objects.
// - H_LX: per path layer (LX_WORDS): its curve (NONE for a plane's layer), on_fill | the set
//   identities' bits << 4, body, own, shift (64-bit), its edges [first, end), its flats [first,
//   end), its first band row, its bands [first, end), its first row in H_ON_PLANE.
// - H_ON_PLANE: per set identity of a layer, in identity order, its key's plane a, b, c, err.
// - H_EDGES: per edge x0, y0, x1, y1 (64-bit), dir (i32). H_FLATS: per flat y, x0, x1 (64-bit).
//   H_BANDS: per band [first, end) into H_BAND_EDGES, which holds edge indices.
// - H_CURVES: per curve (CURVE_WORDS): segments [first, end), margin, across, down, tile starts
//   [first, end), joints [first, end), splits [first, end), joined_most, scale.
// - H_SEGMENTS (SEG_WORDS): p0x, p0y, k0, p1x, p1y, k1, error, turn (64-bit), partners[2],
//   cubic. H_JOINTS (JOINT_WORDS): segment, gap, tol, key (64-bit), split. H_SPLITS: 2 x 64-bit.
//   H_CUBICS (CUBIC_WORDS): length, step, chord, far, lateral, along0, along1, low, high, kmax,
//   kends, span, adjacent, slope (64-bit). H_TILE_STARTS, H_TILED: words.
// - H_REGISTRY (REG_WORDS): its own plane's unrounded normal (3 x 64-bit), own_tolerance,
//   points [first, end) into H_REG_POINTS (3 x 64-bit each).
// - H_WIDTH, H_HEIGHT; H_END the table's length.

// One logical array of words split across TABLE_CHUNKS storage bindings at fixed offsets: chunk `k`
// holds words `[k * P.table_chunk, (k + 1) * P.table_chunk)`, each chunk within one binding (the
// last ones may be shorter, or empty). Every read of the table goes through `tw`.
@group(0) @binding(5) var<storage, read> table0: array<u32>;
@group(0) @binding(6) var<storage, read> table1: array<u32>;
@group(0) @binding(7) var<storage, read> table2: array<u32>;
@group(0) @binding(8) var<storage, read> table3: array<u32>;
const TABLE_CHUNKS: u32 = 4u;

const H_TRI: u32 = 0u;
const H_LAYER: u32 = 1u;
const H_BLOCK: u32 = 2u;
const H_BACKGROUND: u32 = 3u;
const H_ENTRIES: u32 = 4u;
const H_ENTRY_OBJECTS: u32 = 5u;
const H_LX: u32 = 6u;
const H_ON_PLANE: u32 = 7u;
const H_EDGES: u32 = 8u;
const H_FLATS: u32 = 9u;
const H_BANDS: u32 = 10u;
const H_BAND_EDGES: u32 = 11u;
const H_CURVES: u32 = 12u;
const H_SEGMENTS: u32 = 13u;
const H_JOINTS: u32 = 14u;
const H_SPLITS: u32 = 15u;
const H_CUBICS: u32 = 16u;
const H_TILE_STARTS: u32 = 17u;
const H_TILED: u32 = 18u;
const H_REGISTRY: u32 = 19u;
const H_REG_POINTS: u32 = 20u;
const H_WIDTH: u32 = 21u;
const H_HEIGHT: u32 = 22u;
const H_END: u32 = 23u;

const RES_WORDS: u32 = 24u;
const LX_WORDS: u32 = 16u;
const EDGE64_WORDS: u32 = 9u;
const FLAT_WORDS: u32 = 6u;
const CURVE_WORDS: u32 = 16u;
const SEG_WORDS: u32 = 20u;
const JOINT_WORDS: u32 = 8u;
const SPLIT_WORDS: u32 = 4u;
const CUBIC_WORDS: u32 = 28u;
const REG_WORDS: u32 = 10u;
const REG_POINT_WORDS: u32 = 6u;

const T_OPAQUE: u32 = 1u;
const T_CURVE: u32 = 2u;
const T_PATH: u32 = 4u;

const NONE: u32 = 0xffffffffu;
// The core's tile, in pixels (`tiles::TILE`).
const TILE: u32 = 64u;

// The table's word `w`, from the chunk that holds it.
fn tw(w: u32) -> u32 {
    let c = P.table_chunk;
    if w < c {
        return table0[w];
    }
    if w < 2u * c {
        return table1[w - c];
    }
    if w < 3u * c {
        return table2[w - 2u * c];
    }
    return table3[w - 3u * c];
}

// The 64-bit float at word `w`.
fn td(w: u32) -> vec2<u32> {
    return vec2<u32>(tw(w), tw(w + 1u));
}

// Where part `h` starts.
fn th(h: u32) -> u32 {
    return tw(h);
}

// Read point `k` of pixel `(x, y)` in 32nds of a pixel past its corner: sub-samples 0..15
// (`composite::sample_point`, `0.5 + (offset + 0.5) / 16`), then 16 its centre.
var<private> SAMPLE_X32: array<u32, 17> = array<u32, 17>(1u, 15u, 23u, 27u, 5u, 9u, 17u, 29u, 3u, 13u, 21u, 25u, 7u, 11u, 19u, 31u, 16u);
var<private> SAMPLE_Y32: array<u32, 17> = array<u32, 17>(3u, 1u, 5u, 7u, 15u, 9u, 11u, 13u, 21u, 17u, 23u, 19u, 27u, 25u, 31u, 29u, 16u);

// The read point's coordinates as 64-bit floats, as the core makes them (each exact:
// `x as f64 + 0.5 + (dx as f64 + 0.5) / 16.0`, the centre `x as f64 + 0.5`).
fn sample_x(x: u32, k: u32) -> vec2<u32> {
    return d_mul(d_from_u32(x * 32u + SAMPLE_X32[k]), D_1_32);
}

fn sample_y(y: u32, k: u32) -> vec2<u32> {
    return d_mul(d_from_u32(y * 32u + SAMPLE_Y32[k]), D_1_32);
}

// 1/32.
const D_1_32: vec2<u32> = vec2<u32>(0u, 0x3fa00000u);
