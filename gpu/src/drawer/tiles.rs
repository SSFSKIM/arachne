//! Counted tiles and batches: the frame's 64-pixel tiles, each split into square regions down to
//! one pixel where its fragments would not fit the pool, the regions packed in order into batches
//! whose lists fit it, the table that tells a shader each pixel's batch, and each batch's
//! instances.

use super::upload::{Chunk, Kind};

pub(crate) const TILE: u32 = 64;
/// No batch of this round.
pub(crate) const NONE: u32 = 0x7fff_ffff;
/// A tile split into regions of several batches: its pixels' batches follow, at the offset in the
/// low bits.
pub(crate) const SPLIT: u32 = 0x8000_0000;
const TILE_PIXELS: usize = (TILE * TILE) as usize;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Grid {
    pub width: u32,
    pub height: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
}

/// A square of `size` pixels (a power of two, at most a tile) at `(x, y)`, inside one tile, its
/// part inside the frame being what it holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Region {
    pub x: u32,
    pub y: u32,
    pub size: u32,
}

impl Grid {
    pub fn new(width: u32, height: u32) -> Grid {
        Grid {
            width,
            height,
            tiles_x: width.div_ceil(TILE),
            tiles_y: height.div_ceil(TILE),
        }
    }

    pub fn tiles(&self) -> usize {
        (self.tiles_x * self.tiles_y) as usize
    }

    pub fn tile(&self, t: usize) -> Region {
        let t = t as u32;
        Region {
            x: (t % self.tiles_x) * TILE,
            y: (t / self.tiles_x) * TILE,
            size: TILE,
        }
    }

    pub fn tile_of(&self, r: Region) -> usize {
        ((r.y / TILE) * self.tiles_x + r.x / TILE) as usize
    }

    /// The pixels of `r` inside the frame.
    pub fn pixels(&self, r: Region) -> impl Iterator<Item = (u32, u32)> + use<> {
        let (x1, y1) = (
            (r.x + r.size).min(self.width),
            (r.y + r.size).min(self.height),
        );
        let x0 = r.x;
        (r.y..y1).flat_map(move |y| (x0..x1).map(move |x| (x, y)))
    }

    pub fn inside(&self, r: Region) -> bool {
        r.x < self.width && r.y < self.height
    }
}

/// Region `r`'s four quarters inside the frame.
pub(crate) fn quarters(grid: &Grid, r: Region) -> Vec<Region> {
    let h = r.size / 2;
    [(0, 0), (h, 0), (0, h), (h, h)]
        .into_iter()
        .map(|(dx, dy)| Region {
            x: r.x + dx,
            y: r.y + dy,
            size: h,
        })
        .filter(|q| grid.inside(*q))
        .collect()
}

/// A tile of more fragments than the pool holds, cut into quarters until each part's count fits
/// it, from its pixels' counts (`counts[(y % 64) * 64 + x % 64]`). A pixel past the pool alone is
/// refused: its place and count.
pub(crate) fn split(
    grid: &Grid,
    tile: Region,
    counts: &[u32],
    pool: u64,
) -> Result<Vec<(Region, u64)>, (u32, u32, u64)> {
    let sum = |r: Region| -> u64 {
        grid.pixels(r)
            .map(|(x, y)| u64::from(counts[((y % TILE) * TILE + x % TILE) as usize]))
            .sum()
    };
    let mut out = Vec::new();
    let mut todo = vec![tile];
    while let Some(r) = todo.pop() {
        let n = sum(r);
        if n <= pool {
            out.push((r, n));
        } else if r.size == 1 {
            return Err((r.x, r.y, n));
        } else {
            // Pushed in reverse so that the quarters come out in order.
            todo.extend(quarters(grid, r).into_iter().rev());
        }
    }
    Ok(out)
}

/// Regions packed in order into batches whose counts sum to at most `pool` (each region's count
/// fits it alone).
pub(crate) fn batches(regions: &[(Region, u64)], pool: u64) -> Vec<Vec<Region>> {
    let mut out: Vec<Vec<Region>> = Vec::new();
    let mut held = u64::MAX;
    for &(r, n) in regions {
        if held.saturating_add(n) > pool || out.is_empty() {
            out.push(Vec::new());
            held = 0;
        }
        out.last_mut().expect("a batch").push(r);
        held += n;
    }
    out
}

/// A batch whose lists passed the pool, drawn again as smaller batches: its regions halved, or
/// one region's quarters.
pub(crate) fn redo(grid: &Grid, batch: &[Region]) -> Vec<Vec<Region>> {
    if batch.len() > 1 {
        let (a, b) = batch.split_at(batch.len() / 2);
        return vec![a.to_vec(), b.to_vec()];
    }
    quarters(grid, batch[0])
        .into_iter()
        .map(|q| vec![q])
        .collect()
}

/// Each pixel's batch, as the shaders read it (`member`): per tile its batch, or SPLIT and the
/// offset of its pixels' batches; and per tile the batches it holds.
pub(crate) struct Membership {
    pub words: Vec<u32>,
    pub in_tile: Vec<Vec<u32>>,
}

pub(crate) fn membership(grid: &Grid, batches: &[Vec<Region>]) -> Membership {
    let mut words = vec![NONE; grid.tiles()];
    let mut in_tile = vec![Vec::new(); grid.tiles()];
    for (b, regions) in batches.iter().enumerate() {
        let b = b as u32;
        for &r in regions {
            let t = grid.tile_of(r);
            if in_tile[t].last() != Some(&b) {
                in_tile[t].push(b);
            }
            if r.size == TILE {
                words[t] = b;
                continue;
            }
            if words[t] & SPLIT == 0 {
                let at = words.len() as u32;
                words[t] = SPLIT | at;
                words.resize(words.len() + TILE_PIXELS, NONE);
            }
            let at = (words[t] & !SPLIT) as usize;
            for (x, y) in grid.pixels(r) {
                words[at + ((y % TILE) * TILE + x % TILE) as usize] = b;
            }
        }
    }
    for t in &mut in_tile {
        t.sort_unstable();
        t.dedup();
    }
    Membership { words, in_tile }
}

/// The tiles a box `[x0, y0, x1, y1]` touches: its columns and rows, or None for an empty box.
fn tile_span(b: [u32; 4]) -> Option<([u32; 2], [u32; 2])> {
    (b[0] < b[2] && b[1] < b[3]).then(|| {
        (
            [b[0] / TILE, (b[2] - 1) / TILE],
            [b[1] / TILE, (b[3] - 1) / TILE],
        )
    })
}

/// A chunk's instances: per triangle or block its row in the chunk; per path layer its row and
/// one tile row of its box. Every instance of the chunk (`batch` None), or those touching
/// a tile holding `batch`, in order or (a test's) reversed.
pub(crate) fn instances(
    grid: &Grid,
    chunk: &Chunk,
    membership: Option<&Membership>,
    batches: usize,
    reverse: bool,
) -> Vec<Vec<u32>> {
    let mut out = vec![Vec::new(); batches.max(1)];
    let mut seen: Vec<u32> = Vec::new();
    for (local, b) in chunk.boxes.iter().enumerate() {
        let Some(([c0, c1], [r0, r1])) = tile_span(*b) else {
            continue;
        };
        let local = local as u32;
        let per_row = chunk.kind == Kind::Layers;
        if !per_row {
            seen.clear();
        }
        for row in r0..=r1.min(grid.tiles_y - 1) {
            if per_row {
                seen.clear();
            }
            match membership {
                None => {
                    if seen.is_empty() {
                        seen.push(0);
                    }
                }
                Some(m) => {
                    for col in c0..=c1.min(grid.tiles_x - 1) {
                        seen.extend(&m.in_tile[(row * grid.tiles_x + col) as usize]);
                    }
                }
            }
            if per_row {
                seen.sort_unstable();
                seen.dedup();
                for &batch in &seen {
                    out[batch as usize].extend([local, row]);
                }
            }
        }
        if !per_row {
            seen.sort_unstable();
            seen.dedup();
            for &batch in &seen {
                out[batch as usize].push(local);
            }
        }
    }
    if reverse {
        let width = if chunk.kind == Kind::Layers { 2 } else { 1 };
        for list in &mut out {
            let reversed: Vec<u32> = list.chunks(width).rev().flatten().copied().collect();
            *list = reversed;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tile_is_cut_where_its_count_passes_the_pool_and_a_pixel_alone_past_it_is_refused() {
        let grid = Grid::new(100, 70);
        let tile = grid.tile(0);
        let mut counts = vec![1u32; TILE_PIXELS];
        counts[0] = 40;
        // 4095 + 40 fragments over a pool of 2000: the quarter holding the heavy pixel is cut
        // further, the others are not.
        let parts = split(&grid, tile, &counts, 2000).unwrap();
        assert!(parts.iter().all(|(_, n)| *n <= 2000));
        assert_eq!(parts.iter().map(|(_, n)| n).sum::<u64>(), 4095 + 40);
        let covered: usize = parts.iter().map(|(r, _)| grid.pixels(*r).count()).sum();
        assert_eq!(covered, TILE_PIXELS);
        assert_eq!(split(&grid, tile, &counts, 39), Err((0, 0, 40)));
        // An edge tile's regions hold only its pixels inside the frame.
        let edge = grid.tile(1);
        let parts = split(&grid, edge, &vec![1; TILE_PIXELS], 100).unwrap();
        let covered: usize = parts.iter().map(|(r, _)| grid.pixels(*r).count()).sum();
        assert_eq!(covered, 36 * 64);
    }

    #[test]
    fn batches_fill_the_pool_in_order_and_membership_names_each_pixel_s_batch() {
        let grid = Grid::new(128, 64);
        let regions = [
            (
                Region {
                    x: 0,
                    y: 0,
                    size: 32,
                },
                5,
            ),
            (
                Region {
                    x: 32,
                    y: 0,
                    size: 32,
                },
                5,
            ),
            (
                Region {
                    x: 0,
                    y: 32,
                    size: 32,
                },
                1,
            ),
            (
                Region {
                    x: 32,
                    y: 32,
                    size: 32,
                },
                9,
            ),
            (grid.tile(1), 3),
        ];
        let packed = batches(&regions, 10);
        assert_eq!(packed.len(), 3);
        let m = membership(&grid, &packed);
        assert_eq!(m.words[1], 2);
        assert_eq!(m.words[0] & SPLIT, SPLIT);
        let at = (m.words[0] & !SPLIT) as usize;
        assert_eq!(m.words[at], 0);
        assert_eq!(m.words[at + 40], 0);
        assert_eq!(m.words[at + 40 * 64], 1);
        assert_eq!(m.words[at + 40 * 64 + 40], 1);
        assert_eq!(m.in_tile[0], vec![0, 1]);
        assert_eq!(m.in_tile[1], vec![2]);
        assert_eq!(redo(&grid, &packed[0]).len(), 2);
        assert_eq!(
            redo(
                &grid,
                &[Region {
                    x: 0,
                    y: 0,
                    size: 32
                }]
            )
            .len(),
            4
        );
    }
}
