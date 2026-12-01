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
use arachne_gpu::drawer::{COVERAGE, Drawer, Drawn};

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

/// No pixel of `drawn` is flagged `COVERAGE`, and none is counted: the exact arm replays the
/// core's coverage, so it never meets a coverage it cannot decide.
pub fn no_coverage_flags(name: &str, drawn: &Drawn) {
    assert_eq!(drawn.stats.coverage, 0, "{name}: pixels counted flagged for their coverage");
    assert!(
        drawn.flags.iter().all(|f| f & COVERAGE == 0),
        "{name}: a pixel flagged for its coverage"
    );
}
