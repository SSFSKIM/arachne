//! What the drawer's tests share: the core's own fixture streams (`core/tests/common`, by path, so
//! that the drawer is compared on the frames the core's tests draw), the drawer on the testing
//! door, and comparisons of a drawn frame with the core's frame of the same prepared frame, both
//! drawn in the same run. The drawer's tests draw on a software adapter only.

#![allow(dead_code)]

#[path = "../../../core/tests/common/mod.rs"]
pub mod core_common;

use std::sync::Once;

use arachne_core::prepared::PreparedData;
use arachne_core::scanline::Edge;
use arachne_core::stream::Stream;
use arachne_gpu::drawer::{COVERAGE, Drawer, Drawn, Listed};

static REPORTED: Once = Once::new();

/// A drawer of `width` by `height` on the software adapter; the device's report printed once per
/// test binary.
pub fn drawer(width: u32, height: u32) -> Drawer {
    let drawer = arachne_gpu::testing::software_drawer(width, height)
        .unwrap_or_else(|e| panic!("a drawer on the software adapter: {e}"));
    assert!(drawer.software());
    REPORTED.call_once(|| eprintln!("DRAWER DEVICE:\n{}", drawer.report()));
    drawer
}

/// The core's frame of `stream` at `width` by `height`: its prepared frame, exported, and the
/// core's own draw of that prepared frame.
pub struct CoreFrame {
    pub data: PreparedData,
    pub rgba: Vec<u8>,
    pub resolves: Vec<u8>,
}

pub fn core_frame(stream: &Stream, width: u32, height: u32) -> Option<CoreFrame> {
    let prepared = stream.prepared(width, height).ok()?;
    let rendered = prepared
        .rasterize(1)
        .expect("the core draws what it prepared");
    Some(CoreFrame {
        data: prepared.export(),
        rgba: rendered.rgba,
        resolves: rendered.resolves,
    })
}

/// How a drawn frame differs from the core's: the widest gap of any byte, the pixels with a byte
/// more than one level away, and the pixels whose resolve differs; pixels flagged by the drawer
/// (`flags & skip`) are left out and counted apart.
#[derive(Debug, Default, PartialEq)]
pub struct Gap {
    pub widest: u8,
    pub past_one: u64,
    pub resolve: u64,
    pub flagged: u64,
    pub first_past_one: Option<(u32, u32, [u8; 4], [u8; 4])>,
}

pub fn gap(core: &CoreFrame, drawn: &Drawn, width: u32, skip: u8) -> Gap {
    let mut g = Gap::default();
    for p in 0..core.resolves.len() {
        if drawn.flags[p] & skip != 0 {
            g.flagged += 1;
            continue;
        }
        let (a, b) = (&core.rgba[4 * p..4 * p + 4], &drawn.rgba[4 * p..4 * p + 4]);
        let widest = (0..4).map(|k| a[k].abs_diff(b[k])).max().unwrap();
        g.widest = g.widest.max(widest);
        if widest > 1 {
            g.past_one += 1;
            if g.first_past_one.is_none() {
                let p = p as u32;
                g.first_past_one = Some((
                    p % width,
                    p / width,
                    a.try_into().unwrap(),
                    b.try_into().unwrap(),
                ));
            }
        }
        if core.resolves[p] != drawn.resolves[p] {
            g.resolve += 1;
        }
    }
    g
}

/// A path layer's edges as the core's rasterizer reads them.
pub fn layer_edges(data: &PreparedData, row: u32) -> Vec<Edge> {
    let l = &data.layers[row as usize];
    data.edges[l.edges[0] as usize..l.edges[1] as usize]
        .iter()
        .map(|e| Edge {
            x0: e.x0,
            y0: e.y0,
            x1: e.x1,
            y1: e.y1,
            dir: e.dir,
        })
        .collect()
}

/// What a record flagged unsure means: its area (the mean of its cells' 64-bit sums, as an f32)
/// lies at a threshold of a decision the core takes on its own area (within 1e-8 of its snap to
/// empty, 1e-9; within 1e-6, past the f32's rounding, of 1, where `as f32` rounds to whole, or of a
/// step of its 8-bit coverage), or its pixel
/// holds more of its layer's edges (`edges`) than the exact port reads (24 near it, or a row of
/// more than 8 that may cross past its 32 crossings or 96 entries).
pub fn unsure_is_meant(g: &Listed, edges: &[Edge], x: u32, y: u32) -> bool {
    let a = f64::from(g.area.unwrap_or(0.0));
    let near = |t: f64| (a - t).abs() < 1e-6;
    let (top, bottom) = (f64::from(y), f64::from(y) + 1.0);
    let row = edges.iter().filter(|e| e.y0 < bottom && e.y1 > top);
    let local = row.clone().filter(|e| e.x_min() < f64::from(x) + 1.0).count();
    (a - 1e-9).abs() < 1e-8
        || near(1.0)
        || (0..255).any(|k| near((f64::from(k) + 0.5) / 255.0))
        || local > 24
        || row.count() > 8
}

/// Every pixel of `drawn` flagged `COVERAGE` holds a path layer's record flagged unsure for what
/// [`unsure_is_meant`] says, and every pixel holding such a record is flagged (the lists are the
/// drawer's own of the same frame); returns the flagged pixels.
pub fn coverage_flags_are_meant(
    name: &str,
    data: &PreparedData,
    drawer: &mut Drawer,
    drawn: &Drawn,
    width: u32,
    height: u32,
) -> u64 {
    let flagged = drawn.flags.iter().filter(|&&f| f & COVERAGE != 0).count() as u64;
    assert_eq!(drawn.stats.coverage, flagged, "{name}: the coverage flags counted");
    if flagged == 0 {
        return 0;
    }
    let (_, lists) = drawer
        .draw_traced(data, [0, 0, width, height])
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    for y in 0..height {
        for x in 0..width {
            let list = lists.get(&(x, y)).map_or(&[][..], |l| &l[..]);
            let unsure: Vec<&Listed> = list.iter().filter(|g| g.unsure).collect();
            let flag = drawn.flags[(y * width + x) as usize] & COVERAGE != 0;
            assert_eq!(flag, !unsure.is_empty(), "{name}: pixel {x},{y}'s coverage flag and its records");
            for g in unsure {
                assert_eq!(g.kind, 1, "{name}: pixel {x},{y}: an unsure record not a path layer's");
                assert!(
                    unsure_is_meant(g, &layer_edges(data, g.row), x, y),
                    "{name}: pixel {x},{y} flagged at area {:?}, far from every threshold",
                    g.area
                );
            }
        }
    }
    flagged
}
