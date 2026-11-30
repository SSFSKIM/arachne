//! The prepared frame packed into the drawer's tables, straight from the core's arrays
//! ([`PreparedData`]), with no copy of them in between: each producer's rows in chunks of at most
//! one storage binding (the shaders' row layouts are documented beside them: `mesh.wgsl`,
//! `lists.wgsl`, `coverage.wgsl`, `paint.wgsl`), and one table the resolve reads per item.

use arachne_core::prepared::{BlockRow, GradientRow, LayerRow, PreparedData, TriangleRow};

pub(crate) const TRI_WORDS: usize = 28;
pub(crate) const LAYER_WORDS: usize = 12;
pub(crate) const BLOCK_WORDS: usize = 8;
/// Per item of the resolve's table: order, sub, surface, flags, the depth plane's `a, b, c` and
/// error bound as 32-bit floats, the hash of its 64-bit `a, b, c`; three words for the ordering
/// step that replaces this one.
pub(crate) const RES_WORDS: usize = 12;
const EDGE_WORDS: usize = 5;
const LIT_WORDS: usize = 30;
/// Per composite run of a gradient's layer: its start, its anchor, the parameter there, the step.
const RUN_WORDS: usize = 4;

/// The producers, in the order of the core's input sequence within a pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    Triangles = 0,
    Layers = 1,
    Blocks = 2,
}

/// One producer's consecutive rows from `first`, as one storage buffer's words.
pub(crate) struct Chunk {
    pub kind: Kind,
    pub first: u32,
    pub words: Vec<u32>,
    /// Each row's box, `[x0, y0, x1, y1]`.
    pub boxes: Vec<[u32; 4]>,
}

pub(crate) struct Tables {
    pub chunks: Vec<Chunk>,
    pub resolve: Vec<u32>,
    /// Where each producer's rows start in `resolve`, in words.
    pub bases: [u32; 3],
}

fn packed(c: [u8; 4]) -> u32 {
    u32::from_le_bytes(c)
}

fn f(v: f64) -> u32 {
    (v as f32).to_bits()
}

fn corner(b: [u32; 4]) -> [u32; 2] {
    [b[0] | b[1] << 16, b[2] | b[3] << 16]
}

/// The hash of a plane's 64-bit `a, b, c` (a negative zero as zero): planes equal in 64 bits hash
/// equal, which the resolve reads, with their 32-bit coefficients, as one depth.
pub(crate) fn plane_hash(p: [f64; 4]) -> u32 {
    let mut h: u64 = 0x9e37_79b9_7f4a_7c15;
    for v in &p[..3] {
        let bits = (v + 0.0).to_bits();
        h ^= bits;
        h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= h >> 31;
    }
    (h ^ (h >> 32)) as u32
}

/// A triangle's row (`mesh.wgsl`). Its edge constants are moved to its box's corner, in 128 bits,
/// and it is `narrow` where every edge function over its box fits 32 bits.
pub(crate) fn triangle(t: &TriangleRow, out: &mut Vec<u32>) -> Result<(), String> {
    let [x0, y0, x1, y1] = t.bbox;
    let (bx, by) = (i128::from(x0) * 256, i128::from(y0) * 256);
    let (w, h) = (i128::from(x1 - x0) * 256, i128::from(y1 - y0) * 256);
    let mut narrow = true;
    let mut edges = [0u32; 12];
    for (k, e) in t.edges.iter().enumerate() {
        let (a, b) = (
            i32::try_from(e[0])
                .map_err(|_| format!("a mesh triangle's edge step {} passes 32 bits", e[0]))?,
            i32::try_from(e[1])
                .map_err(|_| format!("a mesh triangle's edge step {} passes 32 bits", e[1]))?,
        );
        let c = i128::from(e[2]) + i128::from(e[3]) + i128::from(a) * by + i128::from(b) * bx;
        let c = i64::try_from(c)
            .map_err(|_| "a mesh triangle's edge constant passes 64 bits".to_string())?;
        let reach = i128::from(c).abs() + i128::from(a).abs() * h + i128::from(b).abs() * w;
        if reach > i128::from(i32::MAX) {
            narrow = false;
        }
        edges[4 * k] = a as u32;
        edges[4 * k + 1] = b as u32;
        edges[4 * k + 2] = c as u64 as u32;
        edges[4 * k + 3] = ((c as u64) >> 32) as u32;
    }
    let [c0, c1] = corner(t.bbox);
    out.extend([
        c0,
        c1,
        u32::from(t.colour) | u32::from(narrow) << 2,
        packed(t.flat),
    ]);
    out.extend(edges);
    let (fx, fy) = (f64::from(x0), f64::from(y0));
    for ch in &t.channels {
        out.extend([f(ch[0] + ch[1] * fx + ch[2] * fy), f(ch[1]), f(ch[2])]);
    }
    out.extend([f(t.alpha), 0, 0]);
    debug_assert_eq!(out.len() % TRI_WORDS, 0);
    Ok(())
}

pub(crate) fn block(b: &BlockRow, out: &mut Vec<u32>) {
    let [c0, c1] = corner(b.bbox);
    out.extend([
        c0,
        c1,
        (b.at[0] + b.lo) as i32 as u32,
        (b.at[1] + b.lo) as i32 as u32,
        b.side as u32,
        b.points,
        b.point,
        packed(b.colour),
    ]);
}

/// The words a layer's data takes after its header: its edges, its bands and their lists, its
/// paint and its runs.
fn layer_data_words(data: &PreparedData, l: &LayerRow) -> usize {
    let edges = (l.edges[1] - l.edges[0]) as usize * EDGE_WORDS;
    let bands = (l.bands[1] - l.bands[0]) as usize;
    let list = band_list(data, l).map_or(0, |(lo, hi)| (hi - lo) as usize);
    let paint = match l.paint {
        1 => {
            let g = &data.gradients[l.paint_index as usize];
            let runs = (l.run_rows[0]..l.run_rows[1])
                .map(|r| {
                    let [a, b] = data.run_rows[r as usize];
                    (b - a) as usize
                })
                .sum::<usize>();
            1 + 3 * (g.stops[1] - g.stops[0]) as usize
                + 2 * (l.bbox[3] - l.bbox[1]) as usize
                + RUN_WORDS * runs
        }
        2 => LIT_WORDS,
        _ => 0,
    };
    edges + 2 * bands + list + paint
}

/// The range of `band_edges` a layer's bands list.
fn band_list(data: &PreparedData, l: &LayerRow) -> Option<(u32, u32)> {
    let bands = &data.bands[l.bands[0] as usize..l.bands[1] as usize];
    let lo = bands.iter().map(|b| b[0]).min()?;
    let hi = bands.iter().map(|b| b[1]).max()?;
    Some((lo, hi))
}

/// A layer's header at `h` and its data appended to `out` (`lists.wgsl`, `coverage.wgsl`,
/// `paint.wgsl`). Positions are moved to its box's corner before they are rounded to 32 bits.
fn layer(data: &PreparedData, l: &LayerRow, out: &mut Vec<u32>, h: usize) -> Result<(), String> {
    let (ox, oy) = (f64::from(l.bbox[0]), f64::from(l.bbox[1]));
    let mut head = [0u32; LAYER_WORDS];
    let [c0, c1] = corner(l.bbox);
    head[0] = c0;
    head[1] = c1;
    head[2] = u32::from(l.paint) | u32::from(l.opaque) << 8;
    head[3] = packed(l.solid);
    head[9] = out.len() as u32;
    for e in &data.edges[l.edges[0] as usize..l.edges[1] as usize] {
        out.extend([
            f(e.x0 - ox),
            f(e.y0 - oy),
            f(e.x1 - ox),
            f(e.y1 - oy),
            e.dir as u32,
        ]);
    }
    head[6] = l.band0;
    head[7] = l.bands[1] - l.bands[0];
    head[8] = out.len() as u32;
    let list = band_list(data, l).unwrap_or((0, 0));
    for b in &data.bands[l.bands[0] as usize..l.bands[1] as usize] {
        out.extend([b[0] - list.0, b[1] - b[0]]);
    }
    head[10] = out.len() as u32;
    out.extend(
        data.band_edges[list.0 as usize..list.1 as usize]
            .iter()
            .map(|e| e - l.edges[0]),
    );
    match l.paint {
        1 => {
            let g = &data.gradients[l.paint_index as usize];
            head[4] = out.len() as u32;
            out.push(g.stops[1] - g.stops[0]);
            let stops = &data.gradient_stops[g.stops[0] as usize..g.stops[1] as usize];
            for stop in stops {
                let c = stop.colour.map(u32::from);
                out.extend([
                    stop.position as i32 as u32,
                    c[0] | c[1] << 16,
                    c[2] | c[3] << 16,
                ]);
            }
            head[5] = out.len() as u32;
            let rows = &data.run_rows[l.run_rows[0] as usize..l.run_rows[1] as usize];
            let mut first = 0;
            for r in rows {
                out.extend([first, r[1] - r[0]]);
                first += r[1] - r[0];
            }
            let span = [
                stops.first().map_or(0, |s| s.position),
                stops.last().map_or(0, |s| s.position),
            ];
            for (k, r) in rows.iter().enumerate() {
                let y = i64::from(l.bbox[1]) + k as i64;
                let runs = &data.runs[r[0] as usize..r[1] as usize];
                for (i, run) in runs.iter().enumerate() {
                    let start = i64::from(run[0]);
                    // The pixels whose colour is read from this run's line: from its start to the
                    // next run's, the first run's line also before it (`paint.wgsl`).
                    let lo = if i == 0 {
                        i64::from(l.bbox[0]).min(start)
                    } else {
                        start
                    };
                    let hi = runs
                        .get(i + 1)
                        .map_or(i64::from(l.bbox[2]), |n| i64::from(n[0]))
                        .max(start + 1)
                        - 1;
                    let (t, inc) = gradient_parameter(g, start, y);
                    let [j0, t0, step] = run_line(t, inc, lo - start, hi - start, span)
                        .ok_or_else(|| {
                            format!(
                                "a path layer's gradient on row {y} from x {start} crosses its \
                                 stops in less than 1/4096 of a pixel"
                            )
                        })?;
                    out.extend([run[0], (start + i64::from(j0 as i32)) as u32, t0, step]);
                }
            }
        }
        2 => {
            let lit = &data.lit[l.paint_index as usize];
            head[4] = out.len() as u32;
            out.extend(lit.linear.map(f));
            out.push(f(lit.alpha));
            for k in 0..2 {
                out.extend([f(lit.corner[k][0] - ox), f(lit.corner[k][1] - oy)]);
                out.extend(lit.e1[k].map(f));
                out.extend(lit.e2[k].map(f));
                out.push(f(lit.inverse[k]));
                out.extend(lit.shares[k].map(f));
            }
            out.extend([f(lit.origin[0] - ox), f(lit.origin[1] - oy)]);
            out.extend(lit.along.map(f));
            out.push(f(lit.side));
            out.push(if lit.side == 0.0 {
                0
            } else if lit.side.is_infinite() {
                1
            } else {
                2
            });
        }
        _ => {}
    }
    out[h..h + LAYER_WORDS].copy_from_slice(&head);
    Ok(())
}

/// `gradient::Linear::parameter`, as the core computes it: pixman's 16.16 parameter at pixel
/// `(x, y)` (truncated) and its step per pixel along the row, from the prepared row's own
/// fixed-point numbers, in the core's order of operations.
pub(crate) fn gradient_parameter(g: &GradientRow, x: i64, y: i64) -> (i64, f64) {
    let t = &g.transform;
    let v = point_3d(
        t,
        [
            ((x + g.offset[0]) << 16) + 0x8000,
            ((y + g.offset[1]) << 16) + 0x8000,
            1 << 16,
        ],
    );
    let wide = |v: i64| v as i128;
    let (dx, dy) = (wide(g.p2[0]) - wide(g.p1[0]), wide(g.p2[1]) - wide(g.p1[1]));
    let l = dx * dx + dy * dy;
    let invden = 65536.0 * 65536.0 / (l as f64 * v[2] as f64);
    let v2 = v[2] as f64 * (1.0 / 65536.0);
    let along = (dx * wide(v[0]) + dy * wide(v[1])) as f64
        - (dx * wide(g.p1[0]) + dy * wide(g.p1[1])) as f64 * v2;
    let inc = (dx * wide(t[0][0]) + dy * wide(t[1][0])) as f64 * invden;
    ((along * invden) as i64, inc)
}

/// `pixman_transform_point_31_16_3d`, as `gradient::point_3d`.
fn point_3d(t: &[[i64; 3]; 3], v: [i64; 3]) -> [i64; 3] {
    std::array::from_fn(|i| {
        let hi: i64 = (0..3).map(|j| t[i][j] * (v[j] >> 16)).sum();
        let lo: i64 = (0..3).map(|j| t[i][j] * (v[j] & 0xFFFF)).sum();
        hi + ((lo + 0x8000) >> 16)
    })
}

/// The most a run's step from its anchor is taken as, in the shader's 32 bits (`paint.wgsl`).
const STEP_CLAMP: f64 = (1u64 << 29) as f64;
/// The steepest gradient a run's line is packed for: its stops crossed in 1/4096 of a pixel.
const STEEPEST: f64 = (1u64 << 28) as f64;

/// The core's parameter along a run (`gradient::Linear::at`): `t + trunc(inc * j)` at `j`
/// pixels from its start.
fn position(t: i64, inc: f64, j: i64) -> i64 {
    t + (inc * j as f64) as i64
}

/// A run's line as the shader reads it in 32 bits, for its pixels `j_lo ..= j_hi` from its start,
/// given the core's parameter `t` there and its step `inc`, against the stops' first and last
/// positions `span`: the anchor `j0` (from the start), the core's parameter there, and the step.
/// The shader takes `t0 + trunc(clamp(inc * (j - j0), ±2^29))`:
/// - A run whose every position lies past one end of the stops paints that end's colour
///   wherever it lies, and is held at a position past it with no step.
/// - Otherwise its anchor is the pixel nearest the stops' middle, so `|t0| <= 65536 + |inc|`,
///   below 2^28 + 2^16 for a step below [`STEEPEST`]; a step clamped at 2^29 then leaves the
///   position past the same end of the stops as the core's, and an unclamped one differs from the
///   core's by its 32-bit product's rounding and the truncation taken from the anchor rather than
///   the start: under one 65536th of the gradient for every position inside the stops, a
///   256th of a level.
///
/// `None` for a step of [`STEEPEST`] or more whose run reaches the stops.
pub(crate) fn run_line(t: i64, inc: f64, j_lo: i64, j_hi: i64, span: [i64; 2]) -> Option<[u32; 3]> {
    let ends = [position(t, inc, j_lo), position(t, inc, j_hi)];
    let (least, most) = (ends[0].min(ends[1]), ends[0].max(ends[1]));
    if least >= span[1] {
        return Some([0, span[1] as i32 as u32, 0]);
    }
    if most < span[0] {
        return Some([0, (span[0] - 1) as i32 as u32, 0]);
    }
    if inc.abs() >= STEEPEST {
        return None;
    }
    let mid = (span[0] + span[1]) as f64 / 2.0;
    let j0 = if inc == 0.0 {
        0
    } else {
        (((mid - t as f64) / inc).round() as i64).clamp(j_lo, j_hi)
    };
    let t0 = position(t, inc, j0);
    debug_assert!(t0.unsigned_abs() < (1 << 28) + (1 << 17), "{t0}");
    Some([j0 as i32 as u32, t0 as i32 as u32, (inc as f32).to_bits()])
}

fn resolve_row(
    order: u32,
    sub: u32,
    surface: u32,
    flags: u32,
    plane: [f64; 4],
) -> [u32; RES_WORDS] {
    [
        order,
        sub,
        surface,
        flags,
        f(plane[0]),
        f(plane[1]),
        f(plane[2]),
        f(plane[3]),
        plane_hash(plane),
        0,
        0,
        0,
    ]
}

/// Rows `0..count` of a producer whose rows take `words` words each, in chunks.
fn fixed(
    chunks: &mut Vec<Chunk>,
    kind: Kind,
    count: usize,
    words: usize,
    chunk_words: usize,
    boxes: impl Fn(usize) -> [u32; 4],
    mut put: impl FnMut(usize, &mut Vec<u32>) -> Result<(), String>,
) -> Result<(), String> {
    let per = (chunk_words / words).max(1);
    let mut first = 0;
    while first < count {
        let rows = per.min(count - first);
        let mut out = Vec::with_capacity(rows * words);
        for i in first..first + rows {
            put(i, &mut out)?;
        }
        chunks.push(Chunk {
            kind,
            first: first as u32,
            words: out,
            boxes: (first..first + rows).map(&boxes).collect(),
        });
        first += rows;
    }
    Ok(())
}

/// The tables of `data`, each producer's rows in chunks of at most `chunk_words` words. Refused
/// (the reason) where one row passes a chunk or a table passes `table_words`.
pub(crate) fn pack(
    data: &PreparedData,
    chunk_words: usize,
    table_words: usize,
) -> Result<Tables, String> {
    let mut chunks = Vec::new();
    fixed(
        &mut chunks,
        Kind::Triangles,
        data.triangles.len(),
        TRI_WORDS,
        chunk_words,
        |i| data.triangles[i].bbox,
        |i, out| triangle(&data.triangles[i], out),
    )?;
    let mut first = 0;
    while first < data.layers.len() {
        let mut rows = 0;
        let mut words = 0;
        while first + rows < data.layers.len() {
            let more = LAYER_WORDS + layer_data_words(data, &data.layers[first + rows]);
            if more > chunk_words {
                return Err(format!(
                    "path layer {} takes {} words, past one storage binding's {}",
                    first + rows,
                    more,
                    chunk_words
                ));
            }
            if words + more > chunk_words {
                break;
            }
            words += more;
            rows += 1;
        }
        let mut out = vec![0; rows * LAYER_WORDS];
        out.reserve(words - out.len());
        for k in 0..rows {
            layer(data, &data.layers[first + k], &mut out, k * LAYER_WORDS)?;
        }
        chunks.push(Chunk {
            kind: Kind::Layers,
            first: first as u32,
            words: out,
            boxes: data.layers[first..first + rows]
                .iter()
                .map(|l| l.bbox)
                .collect(),
        });
        first += rows;
    }
    fixed(
        &mut chunks,
        Kind::Blocks,
        data.blocks.len(),
        BLOCK_WORDS,
        chunk_words,
        |i| data.blocks[i].bbox,
        |i, out| {
            block(&data.blocks[i], out);
            Ok(())
        },
    )?;
    let items = data.triangles.len() + data.layers.len() + data.blocks.len();
    if items * RES_WORDS > table_words {
        return Err(format!(
            "the frame holds {items} items, past the {} one storage binding's resolve table holds",
            table_words / RES_WORDS
        ));
    }
    let mut resolve = Vec::with_capacity(items * RES_WORDS);
    for t in &data.triangles {
        resolve.extend(resolve_row(
            t.order,
            t.sub,
            t.surface,
            u32::from(t.opaque),
            t.depth,
        ));
    }
    for l in &data.layers {
        let flags = u32::from(l.opaque) | u32::from(l.depth == 1) << 1;
        resolve.extend(resolve_row(l.order, l.sub, 0, flags, l.plane));
    }
    for b in &data.blocks {
        resolve.extend(resolve_row(
            b.order,
            0,
            0,
            u32::from(b.colour[3] == 255),
            b.depth,
        ));
    }
    let bases = [
        0,
        (data.triangles.len() * RES_WORDS) as u32,
        ((data.triangles.len() + data.layers.len()) * RES_WORDS) as u32,
    ];
    Ok(Tables {
        chunks,
        resolve,
        bases,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The shader's reading of a run's line (`paint.wgsl`'s `gradient_colour`), in its 32 bits.
    fn shader(line: [u32; 3], j: i64) -> i64 {
        let step = (f32::from_bits(line[2]) * (j - line[0] as i32 as i64) as f32)
            .clamp(-STEP_CLAMP as f32, STEP_CLAMP as f32)
            .trunc() as i32;
        i64::from((line[1] as i32).wrapping_add(step))
    }

    /// Which side of the stops, or where inside them, a position lies (what the walker reads).
    fn read(pos: i64, span: [i64; 2]) -> i64 {
        pos.clamp(span[0] - 1, span[1])
    }

    #[test]
    fn a_run_s_line_reads_the_core_s_position_inside_the_stops_and_its_side_outside_them() {
        let span = [0, 65536];
        // Gentle, steep, steeper than the 32-bit step can carry from the run's start, a run far
        // past either end, and the core's 65,537-unit step at a run's start.
        for (t, inc) in [
            (-5_000, 700.0),
            (-900_000, 26_000.5),
            (-3_000_000_000, 7_000_000.25),
            (5_000_000_000, -1.0),
            (-5_000_000_000, 3.0),
            (32_769, 65_537.0 / 2.0),
            (40_000, -12_345.678),
        ] {
            let line = run_line(t, inc, -3, 900, span).unwrap();
            for j in -3..=900 {
                let core = position(t, inc, j);
                let gpu = shader(line, j);
                let (c, g) = (read(core, span), read(gpu, span));
                assert!(
                    (c - g).abs() <= 1,
                    "t {t} inc {inc} j {j}: core {core} ({c}), shader {gpu} ({g})"
                );
            }
        }
        // Stops crossed within 1/4096 of a pixel: refused.
        assert_eq!(run_line(-1 << 40, (1u64 << 30) as f64, 0, 2000, span), None);
    }

    /// The row's edge function at sub-sample point `(px, py)` (1/256 pixel, relative to the box's
    /// corner) as the shader's narrow arm evaluates it, in 32 bits, and as its wide arm does.
    fn shader_edge(row: &[u32], k: usize, px: i32, py: i32) -> (Option<i32>, i64) {
        let a = row[4 + 4 * k] as i32;
        let b = row[5 + 4 * k] as i32;
        let c = (u64::from(row[6 + 4 * k]) | u64::from(row[7 + 4 * k]) << 32) as i64;
        let narrow = (row[2] & 4 != 0).then(|| {
            (c as i32)
                .checked_add(a.checked_mul(py).unwrap())
                .and_then(|v| v.checked_add(b.checked_mul(px).unwrap()))
                .expect("a narrow row's function fits 32 bits")
        });
        (
            narrow,
            c + i64::from(a) * i64::from(py) + i64::from(b) * i64::from(px),
        )
    }

    fn row_of(edges: [[i64; 4]; 3], bbox: [u32; 4]) -> Vec<u32> {
        let t = TriangleRow {
            edges,
            bbox,
            ..TriangleRow::default()
        };
        let mut out = Vec::new();
        triangle(&t, &mut out).unwrap();
        out
    }

    /// The core's test (`mesh::Meshes::raster`): `a p.y + b p.x + c + bias >= 0` at the sample
    /// point `p` in 1/256 pixel of the frame.
    fn core_edge(e: [i64; 4], x: i64, y: i64) -> i128 {
        i128::from(e[0]) * i128::from(y)
            + i128::from(e[1]) * i128::from(x)
            + i128::from(e[2])
            + i128::from(e[3])
    }

    #[test]
    fn a_triangle_row_moves_its_edges_to_its_box_without_changing_their_values() {
        // A small triangle near the frame (narrow) and one with a corner in the guard band
        // (wide): its functions pass 32 bits over its box.
        let cases = [
            (
                [
                    [256, -128, -40_000, 0],
                    [-300, 512, 90_000, -1],
                    [44, -384, 7_000, 0],
                ],
                [10, 20, 14, 26],
                true,
            ),
            (
                [
                    [16_000_000, -3, -12_345_678_901, 0],
                    [-15_999_000, 9_000, 5_000_000_000, -1],
                    [-1_000, -8_997, 2_000_000, 0],
                ],
                [0, 0, 64, 64],
                false,
            ),
        ];
        for (edges, bbox, narrow) in cases {
            let row = row_of(edges, bbox);
            assert_eq!(row.len(), TRI_WORDS);
            assert_eq!(row[2] & 4 != 0, narrow);
            for (px, py) in [
                (8, 24),
                (120, 8),
                (900, 1500),
                (
                    (bbox[2] - bbox[0]) as i32 * 256 - 8,
                    (bbox[3] - bbox[1]) as i32 * 256 - 24,
                ),
            ] {
                for k in 0..3 {
                    let (n, w) = shader_edge(&row, k, px, py);
                    let core = core_edge(
                        edges[k],
                        i64::from(bbox[0]) * 256 + i64::from(px),
                        i64::from(bbox[1]) * 256 + i64::from(py),
                    );
                    assert_eq!(i128::from(w), core);
                    if let Some(n) = n {
                        assert_eq!(i128::from(n), core);
                    }
                }
            }
        }
    }

    #[test]
    fn equal_planes_hash_equal_and_a_negative_zero_is_zero() {
        assert_eq!(
            plane_hash([1.5, 0.0, -2.0, 1e-9]),
            plane_hash([1.5, -0.0, -2.0, 3.0])
        );
        assert_ne!(
            plane_hash([1.5, 0.0, -2.0, 0.0]),
            plane_hash([1.5, 0.0, -2.000001, 0.0])
        );
    }
}
