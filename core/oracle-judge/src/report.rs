//! The core's own report of a frame: what its resolve composited at each pixel, read through its
//! diagnostics (`Stream::resolve_trace`) in tiles, from the frame it draws without its overlay.

use std::collections::BTreeMap;

use arachne_core::diagnostics::{Layer, Pixel};
use arachne_core::stream::{DrawError, Stream};

use crate::judge::{Entry, Reported};

/// The trace's tile: a pixel's report is heavy, so a frame is read in boxes of at most this side.
pub const TILE: u32 = 64;

/// One pixel as the core reports it.
#[derive(Clone, Debug, PartialEq)]
pub struct ReportedPixel {
    /// Its fragments, their cell bytes and, at each sample, every one covering it front first
    /// before any cull: what the judge reads.
    pub rep: Reported,
    /// Each entry's premultiplied colour, as the resolve composites it.
    pub colours: Vec<[u8; 4]>,
    /// What the order read of each entry: its depths and their bound.
    pub reads: Option<Reads>,
}

/// An entry's depths as the order reads them (`diagnostics::Reads`), indexed as the entries are.
#[derive(Clone, Debug, PartialEq)]
pub struct Reads {
    pub depths: Vec<[f64; 16]>,
    pub err: Vec<f64>,
    /// Each read of an entry against another that is not its own depths.
    pub against: Vec<Against>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Against {
    pub entry: usize,
    pub other: usize,
    pub depths: [f64; 16],
    pub err: f64,
}

/// A frame's report, by pixel `(x, y)`: the pixels that hold a fragment.
pub type Report = BTreeMap<(u32, u32), ReportedPixel>;

/// The layer code `FORMAT.md`'s identities use.
pub fn layer_code(l: &Layer) -> u8 {
    match l {
        Layer::BackgroundStroke => 0,
        Layer::Fill => 1,
        Layer::Stroke => 2,
        Layer::Surface => 3,
        Layer::Mask => 4,
    }
}

/// One traced pixel as the judge reads it.
pub fn of_pixel(x: u32, y: u32, p: &Pixel) -> ReportedPixel {
    let order = p
        .reads
        .as_ref()
        .map_or_else(|| p.samples.clone(), |r| r.samples_all.clone());
    ReportedPixel {
        rep: Reported {
            x,
            y,
            entries: p
                .entries
                .iter()
                .map(|e| Entry {
                    identity: (e.leaf.0, e.leaf.1, layer_code(&e.layer), e.sub),
                    cells: e.coverage,
                })
                .collect(),
            order,
        },
        colours: p.entries.iter().map(|e| e.colour).collect(),
        reads: p.reads.as_ref().map(|r| Reads {
            depths: r.depths.clone(),
            err: r.err.clone(),
            against: r
                .against
                .iter()
                .map(|a| Against {
                    entry: a.entry,
                    other: a.other,
                    depths: a.depths,
                    err: a.err,
                })
                .collect(),
        }),
    }
}

/// The core's report of the frame it holds, `width x height` pixels, read in tiles.
pub fn report(core: &Stream, width: u32, height: u32) -> Result<Report, DrawError> {
    let mut out = Report::new();
    for y0 in (0..height).step_by(TILE as usize) {
        for x0 in (0..width).step_by(TILE as usize) {
            let tile = core.resolve_trace(
                x0,
                y0,
                (x0 + TILE).min(width),
                (y0 + TILE).min(height),
                true,
            )?;
            out.extend(tile.iter().map(|(&(x, y), p)| ((x, y), of_pixel(x, y, p))));
        }
    }
    Ok(out)
}
