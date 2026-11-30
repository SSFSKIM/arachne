//! The prepared frame packed into the drawer's tables, straight from the core's arrays
//! ([`PreparedData`]), with no copy of them in between: each producer's rows in chunks of at most
//! one storage binding (the shaders' row layouts are documented beside them: `mesh.wgsl`,
//! `lists.wgsl`, `coverage.wgsl`, `paint.wgsl`), and one table the resolve reads per item.

use arachne_core::prepared::{BlockRow, LayerRow, PreparedData, TriangleRow};

pub(crate) const TRI_WORDS: usize = 28;
pub(crate) const LAYER_WORDS: usize = 12;
pub(crate) const BLOCK_WORDS: usize = 8;
/// Per item of the resolve's table: order, sub, surface, flags, the depth plane's `a, b, c` and
/// error bound as 32-bit floats, the hash of its 64-bit `a, b, c`; three words for the ordering
/// step that replaces this one.
pub(crate) const RES_WORDS: usize = 12;
const EDGE_WORDS: usize = 5;
const LIT_WORDS: usize = 30;
/// Per composite run of a gradient's layer: its start, the parameter there (64 bits), its step
/// ([`step_words`]).
const RUN_WORDS: usize = 6;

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
fn layer(data: &PreparedData, l: &LayerRow, out: &mut Vec<u32>, h: usize) {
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
            for (k, r) in rows.iter().enumerate() {
                let y = i64::from(l.bbox[1]) + k as i64;
                for run in &data.runs[r[0] as usize..r[1] as usize] {
                    let (t, inc) = g.parameter(i64::from(run[0]), y);
                    let [m_lo, m_hi, e] = step_words(inc);
                    out.extend([run[0], t as u32, (t >> 32) as u32, m_lo, m_hi, e]);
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
}

/// A run's step per pixel `inc` as the shader reads it to take the core's step
/// `(inc * j as f64) as i64` exactly (`gradient::position`; `paint.wgsl`'s `exact_step`): its
/// magnitude as `m * 2^e` with `m` below 2^53 (two words, the sign in the second's top bit) and
/// `e`. A step that is not a number takes none (as `as i64` makes it 0); an infinite one is a huge
/// `m * 2^e`, saturating as the core's does at every pixel but its start.
pub(crate) fn step_words(inc: f64) -> [u32; 3] {
    let bits = inc.to_bits();
    let negative = (bits >> 63) as u32;
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let fraction = bits & ((1 << 52) - 1);
    let (m, e) = if inc.is_nan() {
        (0, 0)
    } else if inc.is_infinite() {
        (1, 1000)
    } else if exponent == 0 {
        (fraction, -1074)
    } else {
        (fraction | 1 << 52, exponent - 1075)
    };
    [m as u32, (m >> 32) as u32 | negative << 31, e as u32]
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
            layer(data, &data.layers[first + k], &mut out, k * LAYER_WORDS);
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

    /// `wide.wgsl`'s `w_umul`, word for word.
    fn w_umul(x: u32, y: u32) -> [u32; 2] {
        let (xl, xh, yl, yh) = (x & 0xffff, x >> 16, y & 0xffff, y >> 16);
        let (p0, p1, p2, p3) = (xl * yl, xl * yh, xh * yl, xh * yh);
        let mid = p1.wrapping_add(p2);
        let mid_carry = if mid < p1 { 0x10000 } else { 0 };
        let lo = p0.wrapping_add(mid << 16);
        let lo_carry = u32::from(lo < p0);
        [lo, p3 + (mid >> 16) + mid_carry + lo_carry]
    }

    /// WGSL's `firstLeadingBit` of a nonzero u32.
    fn lead(v: u32) -> u32 {
        31 - v.leading_zeros()
    }

    /// `paint.wgsl`'s `exact_step` and `run_position` (with `wide.wgsl`'s helpers), word for word
    /// in u32 and i32 (wrapping where WGSL wraps): the run's parameter `j` pixels from its start, clamped to 32 bits.
    fn shader(run: [u32; 5], j: i32) -> i32 {
        let [t_lo, t_hi, m_lo, m_hi_word, e_word] = run;
        let m_hi = m_hi_word & 0x7fff_ffff;
        let negative = ((m_hi_word >> 31) != 0) != (j < 0);
        let a = j.unsigned_abs();
        let mut r = [0u32; 2];
        let p0 = w_umul(m_lo, a);
        let p1 = w_umul(m_hi, a);
        let (mut w0, mut w1) = (p0[0], p0[1].wrapping_add(p1[0]));
        let w2 = p1[1] + u32::from(w1 < p0[1]);
        if w0 | w1 | w2 != 0 {
            let bits = if w2 != 0 {
                65 + lead(w2)
            } else if w1 != 0 {
                33 + lead(w1)
            } else {
                1 + lead(w0)
            };
            let mut e = e_word as i32;
            if bits > 53 {
                let d = bits - 53;
                let rem = w0 & ((1u32 << d) - 1);
                let half = 1u32 << (d - 1);
                let mut q0 = (w0 >> d) | (w1 << (32 - d));
                let mut q1 = (w1 >> d) | (w2 << (32 - d));
                if rem > half || (rem == half && (q0 & 1) == 1) {
                    q0 = q0.wrapping_add(1);
                    q1 += u32::from(q0 == 0);
                }
                (w0, w1) = (q0, q1);
                e += d as i32;
            }
            let length = (if w1 != 0 { 33 + lead(w1) } else { 1 + lead(w0) }) as i32;
            if e >= 0 {
                if e + length > 62 {
                    r = [0, 0x4000_0000];
                } else if e >= 32 {
                    r = [0, w0 << (e - 32)];
                } else if e > 0 {
                    r = [w0 << e, (w1 << e) | (w0 >> (32 - e))];
                } else {
                    r = [w0, w1];
                }
            } else if e > -64 {
                let sh = -e;
                if sh >= 32 {
                    r = [w1 >> (sh - 32), 0];
                } else {
                    r = [(w0 >> sh) | (w1 << (32 - sh)), w1 >> sh];
                }
            }
            if negative {
                let lo = (!r[0]).wrapping_add(1);
                r = [lo, (!r[1]).wrapping_add(u32::from(lo == 0))];
            }
        }
        let lo = t_lo.wrapping_add(r[0]);
        let hi = t_hi.wrapping_add(r[1]).wrapping_add(u32::from(lo < t_lo)) as i32;
        if hi > 0 || (hi == 0 && lo > 0x7fff_ffff) {
            i32::MAX
        } else if hi < -1 || (hi == -1 && lo < 0x8000_0000) {
            i32::MIN
        } else {
            lo as i32
        }
    }

    #[test]
    fn the_shader_s_run_position_is_the_core_s_exactly() {
        use arachne_core::gradient::position;
        // Steps that are exact, inexact, halfway in their last bit, tiny, subnormal, huge,
        // infinite and not a number; parameters at a run's start near zero, past 32 bits, and
        // near the 64-bit products' edge.
        let mut steps = vec![
            0.0,
            -0.0,
            1.5,
            -1.5,
            65_537.0 / 2.0,
            26_000.5,
            -12_345.678,
            0.1,
            1.0 / 3.0,
            7_000_000.25,
            1e-300,
            5e-324,
            4.5e15,
            -9.0e15,
            1.0 + f64::EPSILON,
            (1u64 << 52) as f64 + 1.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
        ];
        let mut x = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..400 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let scale = f64::from((x >> 40) as u32 % 40) - 10.0;
            steps.push(f64::from_bits((x >> 12) | 0x3ff0_0000_0000_0000) * 2f64.powf(scale) - 1.0);
        }
        let starts = [
            0i64,
            32_702,
            -32_769,
            65_536,
            -3_000_000_000,
            5_000_000_000,
            -(1 << 40),
        ];
        let mut checked = 0u64;
        for &inc in &steps {
            let [m_lo, m_hi, e] = step_words(inc);
            for &t in &starts {
                let run = [t as u32, (t >> 32) as u32, m_lo, m_hi, e];
                for j in (-300..=300).chain([-16_384, -9_999, 4_097, 16_383, 16_384]) {
                    // The core's own sum, where it does not pass 64 bits (past them it is not
                    // defined; its side is).
                    let step = (inc * j as f64) as i64;
                    let core = match t.checked_add(step) {
                        Some(_) => position(t, inc, j),
                        None if step > 0 => i64::MAX,
                        None => i64::MIN,
                    }
                    .clamp(i64::from(i32::MIN), i64::from(i32::MAX));
                    assert_eq!(
                        i64::from(shader(run, j as i32)),
                        core,
                        "inc {inc:e} t {t} j {j}"
                    );
                    checked += 1;
                }
            }
        }
        println!("RUN POSITION: {checked} positions equal to the core's");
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
