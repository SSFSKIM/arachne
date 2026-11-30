//! The resolve's order against the core's, both from one prepared frame drawn in this run, on
//! small streams built to stress it: two see-through sheets crossing; a sheet passing through the
//! eye's plane; a line lying on a mesh, and the same line a tenth of a unit off it; two faces 2
//! and 200 steps of the plane grid apart; a cycle of three; three sheets crossing in one pixel; a
//! stroke over its own fill seen nearly edge-on; two meshes sharing a face; a surface's inner
//! edges over a bright background; two strokes crossing on no identity, which `lines` ties; a
//! see-through triangle fanned past the guard band. In each, the frame lies within one level of the core's and
//! takes its resolves outside the pixels the drawer flags, and those are fewer than 0.02% of the
//! frame; at named pixels (where the core decided a pair by majority, by depth, the deepest pixel,
//! one resolved sample by sample) and the pixels around them, each fragment's depths and bound
//! are the core's bit for bit, each order point's rank and each pair's order are the core's; and
//! every pixel's leaves are the core's contributor report's. Every state of the core's fixtures
//! without labels is drawn whole the same way. Fragments of one `(order, sub)` keep the core's
//! input sequence whichever order their lists arrive in. With no core reference, two linked
//! see-through tori whose triangles are listed from another start draw the same frame and leaves.

mod drawer_support;

use std::collections::BTreeMap;

use arachne_core::depth::PLANE_GRID;
use arachne_core::diagnostics::Pixel;
use arachne_core::order::Decided;
use arachne_core::probes;
use arachne_core::stream::Stream;
use arachne_core::xf::*;
use arachne_gpu::drawer::{Drawer, ReportedLeaf, Tuning, UNDECIDED};
use drawer_support::core_common::flat_view;
use drawer_support::core_common::streams::every_state;
use drawer_support::{CoreFrame, core_frame, drawer, gap};

const W: u32 = 160;
const H: u32 = 90;

fn view() -> View {
    probes::view(W, H, 70f64.to_radians(), -40f64.to_radians())
}

fn stream_of(view: View, items: &[(Shape, Record)]) -> Stream {
    let order: Vec<u32> = items.iter().map(|(_, r)| r.slot).collect();
    let mut s = Stream::new();
    s.apply(&probes::first_delta(view, items, &order))
        .expect("the delta applies");
    s
}

fn sheet(slot: u32, corners: [[f64; 3]; 4], n: usize, rgba: [f64; 4]) -> (Shape, Record) {
    let shape = probes::sheet(corners, n, n);
    let record = probes::mesh_record(slot, &shape, rgba, false);
    (shape, record)
}

fn line(slot: u32, points: &[[f64; 3]], rgba: [f64; 4], width: f64) -> (Shape, Record) {
    let shape = probes::polyline(points);
    let record = probes::stroke_record(slot, &shape, rgba, width);
    (shape, record)
}

const RED: [f64; 4] = [0.9, 0.2, 0.15, 0.55];
const BLUE: [f64; 4] = [0.15, 0.3, 0.9, 0.55];
const GREEN: [f64; 4] = [0.2, 0.75, 0.3, 0.55];

/// The streams, by name, with their frame's size.
fn scenes() -> Vec<(String, u32, u32, Stream)> {
    let mut out: Vec<(String, u32, u32, Stream)> = Vec::new();
    let mut add = |name: &str, items: Vec<(Shape, Record)>| {
        out.push((name.to_string(), W, H, stream_of(view(), &items)));
    };
    add(
        "crossing-sheets",
        vec![
            sheet(1, [[-3.0, -2.0, -1.0], [3.0, -2.0, 1.0], [3.0, 2.0, 1.0], [-3.0, 2.0, -1.0]], 3, RED),
            sheet(2, [[-3.0, -2.0, 1.0], [3.0, -2.0, -1.0], [3.0, 2.0, -1.0], [-3.0, 2.0, 1.0]], 3, BLUE),
        ],
    );
    // A ground far wider than the frame, reaching behind the eye, and a sheet crossing it.
    add(
        "through-the-eye",
        vec![
            sheet(1, [[-80.0, -80.0, 0.0], [80.0, -80.0, 0.0], [80.0, 80.0, 0.0], [-80.0, 80.0, 0.0]], 1, [0.6, 0.6, 0.6, 1.0]),
            sheet(2, [[-2.0, 0.0, -1.5], [2.0, 0.0, -1.5], [2.0, 0.0, 1.5], [-2.0, 0.0, 1.5]], 2, BLUE),
        ],
    );
    for (name, lift) in [("line-on-mesh", 0.0), ("line-off-mesh", 0.1)] {
        add(
            name,
            vec![
                sheet(1, [[-3.0, -2.0, 0.0], [3.0, -2.0, 0.0], [3.0, 2.0, 0.0], [-3.0, 2.0, 0.0]], 2, [0.2, 0.6, 0.3, 1.0]),
                line(2, &[[-2.5, -1.5, lift], [0.0, 0.4, lift], [2.5, 1.5, lift]], [1.0, 1.0, 1.0, 1.0], 4.0),
            ],
        );
    }
    for steps in [2.0, 200.0] {
        let z = steps * PLANE_GRID;
        add(
            &format!("faces-{steps}-steps-apart"),
            vec![
                sheet(1, [[-2.0, -1.5, z], [2.0, -1.5, z], [2.0, 1.5, z], [-2.0, 1.5, z]], 2, RED),
                sheet(2, [[-1.5, -2.0, 0.0], [2.5, -2.0, 0.0], [2.5, 1.0, 0.0], [-1.5, 1.0, 0.0]], 2, BLUE),
            ],
        );
    }
    // Three bands, each passing over the next and under the one before.
    let band = |slot: u32, turn: f64, rgba: [f64; 4]| {
        let (c, s) = (libm::cos(turn), libm::sin(turn));
        let at = |u: f64, v: f64, z: f64| [c * u - s * v, s * u + c * v, z];
        sheet(slot, [at(-2.6, 0.5, -0.6), at(2.6, 0.5, 0.6), at(2.6, 1.3, 0.6), at(-2.6, 1.3, -0.6)], 4, rgba)
    };
    let third = std::f64::consts::TAU / 3.0;
    add(
        "cycle-of-three",
        vec![band(1, 0.0, RED), band(2, third, BLUE), band(3, 2.0 * third, GREEN)],
    );
    // Three sheets through one upright axis, turned apart: they cross each other in the pixels
    // along it.
    let fan = |slot: u32, turn: f64, rgba: [f64; 4]| {
        let (c, s) = (libm::cos(turn), libm::sin(turn));
        sheet(slot, [[-2.0 * c, -2.0 * s, -1.5], [2.0 * c, 2.0 * s, -1.5], [2.0 * c, 2.0 * s, 1.5], [-2.0 * c, -2.0 * s, 1.5]], 2, rgba)
    };
    add(
        "fan-of-three",
        vec![fan(1, 0.3, RED), fan(2, 0.3 + third / 2.0, BLUE), fan(3, 0.3 + third, GREEN)],
    );
    // Two meshes sharing a face.
    let shared = [[-1.5, -1.0, 0.2], [1.5, -1.2, -0.1], [1.4, 1.3, 0.3], [-1.6, 1.1, 0.0]];
    let a = Shape::new(ShapeData::Mesh {
        positions: shared.to_vec(),
        triangles: vec![[0, 1, 2], [0, 2, 3]],
        normals: None,
    });
    let mut b_points = shared.to_vec();
    b_points.push([2.8, 0.2, 1.0]);
    let b = Shape::new(ShapeData::Mesh {
        positions: b_points,
        triangles: vec![[0, 1, 2], [0, 2, 3], [1, 4, 2]],
        normals: None,
    });
    let ra = probes::mesh_record(1, &a, RED, false);
    let rb = probes::mesh_record(2, &b, BLUE, false);
    add("meshes-sharing-a-face", vec![(a, ra), (b, rb)]);
    // A surface's inner edges over white.
    let ball = probes::sphere([0.2, -0.1, 0.3], 2.0, 10, 20);
    let rec = probes::mesh_record(1, &ball, [0.1, 0.2, 0.5, 1.0], true);
    let mut white = view();
    white.background = Background::Color([1.0, 1.0, 1.0, 1.0]);
    out.push(("inner-edges-over-white".into(), W, H, stream_of(white, &[(ball, rec)])));
    let (w, h, s) = grazing();
    out.push(("stroke-over-own-fill-edge-on".into(), w, h, s));
    // Two strokes crossing at a point on no identity, each rising along itself by its own fraction
    // of the input grid, seen from straight above (the core's `crossing_lines`, one frame): their
    // keys part only by what the snap does to them, and `lines` ties them within their shares.
    // At three times the side: the flags its thin strokes' rounded areas leave are a count of
    // pixels along their edges, which a small frame makes a large share of.
    out.push(("lines-crossing-on-no-identity".into(), 3 * W, 3 * H, crossing_lines(3)));
    // A see-through triangle from the frame's centre reaching far past the guard band: the core
    // clips it there and fans the rest from its first corner, so the rows of the fan, sharing one
    // `(order, sub)`, meet along lines from the centre across the frame.
    let fan = Shape::new(ShapeData::Mesh {
        positions: vec![[0.0, 0.0, 0.0], [1.0e5, -3.0e4, 0.0], [2.0e4, 1.0e5, 0.0]],
        triangles: vec![[0, 1, 2]],
        normals: None,
    });
    let rec = probes::mesh_record(1, &fan, GREEN, false);
    let flat = flat_view(W, H, [0.0, 0.0, 0.0, 1.0]);
    out.push(("fan-past-the-guard-band".into(), W, H, stream_of(flat, &[(fan, rec)])));
    out
}

/// The core's `crossing_lines` at `frame`: two curve strokes through `(0, 0, lift)`, B square to
/// A, each rising along itself (A by 0.71 grid steps a unit, B falling by 0.53), on the input grid
/// of 2^-14, coded on no plane, drawn A then B.
fn crossing_lines(frame: u32) -> Stream {
    const GRID: f64 = 1.0 / 16384.0;
    let mut view = probes::view(3 * W, 3 * H, 0.0, -90f64.to_radians());
    view.input_grid = GRID;
    let turn = 0.3 + 0.07 * f64::from(frame);
    let lift = 0.3 + 0.37 * GRID * f64::from(frame);
    let (c, sn) = (libm::cos(turn), libm::sin(turn));
    let line = |dir: [f64; 2], rise: f64| -> Vec<[f64; 3]> {
        let at = |t: f64| [t * dir[0], t * dir[1], lift + rise * GRID * t];
        [at(-2.0), at(-2.0 / 3.0), at(2.0 / 3.0), at(2.0)]
            .iter()
            .map(|p| p.map(|v| (v / GRID).round() * GRID + 0.0))
            .collect()
    };
    let items: Vec<(Shape, Record)> = [(line([c, sn], 0.71), 1u32, RED), (line([-sn, c], -0.53), 2, BLUE)]
        .into_iter()
        .map(|(points, slot, rgba)| {
            let shape = Shape::new(ShapeData::Path { points });
            let mut r = probes::stroke_record(slot, &shape, [rgba[0], rgba[1], rgba[2], 1.0], 20.0);
            r.planes = Some(vec![arachne_core::depth::Planarity::Curve.code()]);
            (shape, r)
        })
        .collect();
    stream_of(view, &items)
}

/// A face of a regular octahedron seen two degrees from edge-on, filled and stroked at CE's width
/// for its faces, its points on the engine's grid (the core's own grazing case, `path.rs`).
fn grazing() -> (u32, u32, Stream) {
    let view = View {
        camera: Camera::ThreeD(ThreeDCamera {
            phi: 1.3089969158172607,
            theta: 0.5235987901687622,
            gamma: 0.0,
            focal_distance: 20.0,
            zoom: 1.0,
            exponential_projection: false,
            light_source: [-7.0, -9.0, 10.0],
            shading_factor: 0.2,
            should_apply_shading: false,
        }),
        frame_width: 14.233333587646484,
        input_grid: 6.103515625e-05,
        ..flat_view(854, 480, [0.0, 0.0, 0.0, 1.0])
    };
    let grid = 6.103515625e-05;
    let octa = 0.70709228515625;
    let corners = [[0.0, -octa, 0.0], [0.0, 0.0, -octa], [octa, 0.0, 0.0]];
    let mut ring = corners.to_vec();
    ring.push(corners[0]);
    let mut points = Vec::new();
    for w in ring.windows(2) {
        let (a, b) = (w[0], w[1]);
        let at = |t: f64| std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t);
        points.extend([a, at(1.0 / 3.0), at(2.0 / 3.0), b]);
    }
    let decided = arachne_core::depth::WorldPlane::decide(&points, false).code();
    let shape = Shape::new(ShapeData::Path {
        points: points
            .iter()
            .map(|p| p.map(|v| (v / grid).round_ties_even() * grid + 0.0))
            .collect(),
    });
    let mut r = probes::stroke_record(7, &shape, [0.1, 0.2, 0.9, 1.0], 4.0);
    r.paint.fill = Paint::One([0.9, 0.1, 0.1, 1.0]);
    r.planes = Some(vec![decided]);
    (854, 480, stream_of(view, &[(shape, r)]))
}

/// Up to four pixels the core's trace names: one where a pair was decided by majority, one where
/// by depth among the most fragments, the deepest, one resolved sample by sample.
fn named(report: &BTreeMap<(u32, u32), Pixel>) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let mut push = |p: Option<(u32, u32)>| {
        if let Some(p) = p
            && !out.contains(&p)
        {
            out.push(p);
        }
    };
    push(
        report
            .iter()
            .find(|(_, p)| p.pairs.iter().any(|q| q.how == Decided::Majority))
            .map(|(k, _)| *k),
    );
    push(
        report
            .iter()
            .filter(|(_, p)| p.pairs.iter().any(|q| q.how == Decided::Depth))
            .max_by_key(|(k, p)| (p.entries.len(), std::cmp::Reverse(**k)))
            .map(|(k, _)| *k),
    );
    push(
        report
            .iter()
            .max_by_key(|(k, p)| (p.entries.len(), std::cmp::Reverse(**k)))
            .map(|(k, _)| *k),
    );
    push(
        report
            .iter()
            .find(|(_, p)| p.resolve as u8 == 3)
            .map(|(k, _)| *k),
    );
    out
}

/// The drawer's trace of one pixel against the core's: entries, resolve, and where the core read
/// them, each fragment's depths and bound bit for bit, each order point's rank, each pair's order.
fn same_trace(what: &str, core: &Pixel, ours: &arachne_gpu::drawer::TracedPixel) {
    let entries: Vec<(u32, u32, [u8; 4], u16)> = core
        .entries
        .iter()
        .map(|e| {
            let mask = (0..16)
                .filter(|&k| e.coverage[k] != 0)
                .fold(0u16, |m, k| m | 1 << k);
            (e.order, e.sub, e.colour, mask)
        })
        .collect();
    assert_eq!(ours.entries, entries, "{what}: the entries");
    if let Some(reads) = &core.reads {
        for i in 0..entries.len() {
            assert_eq!(
                ours.err[i].to_bits(),
                reads.err[i].to_bits(),
                "{what}: entry {i}'s bound, ours {:e} the core's {:e}",
                ours.err[i],
                reads.err[i]
            );
            for k in 0..16 {
                assert_eq!(
                    ours.depths[i][k].to_bits(),
                    reads.depths[i][k].to_bits(),
                    "{what}: entry {i}'s depth at {k}, ours {:e} the core's {:e}",
                    ours.depths[i][k],
                    reads.depths[i][k]
                );
            }
        }
        if entries.len() > 1 {
            assert_eq!(ours.flat, reads.flat, "{what}: flat");
        }
        assert_eq!(ours.samples, reads.samples_all, "{what}: each order point's rank");
    }
    let pairs: Vec<(usize, usize, Option<usize>, bool)> = core
        .pairs
        .iter()
        .map(|p| (p.a, p.b, p.front, p.how.is_strong()))
        .collect();
    assert_eq!(ours.pairs, pairs, "{what}: the pairwise orders");
    assert_eq!(
        ours.resolve,
        core.resolve as u8,
        "{what}: the resolve, all else read alike; the core's pixel {core:?}, ours {ours:?}"
    );
}

/// What the object map reads of a pixel's leaves: `(object, part, shown, a leaf of another object
/// above, crossing)`, bottom first.
type Seen = (u32, u32, bool, bool, bool);

/// The leaves of every pixel the drawer did not flag (`flags`).
fn same_leaves(name: &str, stream: &Stream, w: u32, h: u32, ours: &[ReportedLeaf], flags: &[u8]) -> usize {
    let core = stream
        .contributors(0, 0, w, h)
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    let mut by_pixel: BTreeMap<(u32, u32), Vec<Seen>> = BTreeMap::new();
    let flagged = |x: u32, y: u32| flags[(y * w + x) as usize] & UNDECIDED != 0;
    for l in ours {
        if flagged(l.x, l.y) {
            continue;
        }
        by_pixel
            .entry((l.x, l.y))
            .or_default()
            .push((l.object, l.part, l.shown, l.above, l.crossing));
    }
    let mut leaves = 0;
    for ((x, y), pixel) in &core {
        if flagged(*x, *y) {
            continue;
        }
        let want: Vec<Seen> = pixel
            .leaves
            .iter()
            .enumerate()
            .map(|(i, l)| {
                let above = pixel.leaves[i + 1..].iter().any(|o| o.object != l.object);
                (l.object, l.part, l.shown, above, pixel.crossing)
            })
            .collect();
        let got = by_pixel.remove(&(*x, *y)).unwrap_or_default();
        assert_eq!(got, want, "{name}: pixel {x},{y}'s leaves");
        leaves += want.len();
    }
    assert!(
        by_pixel.is_empty(),
        "{name}: leaves at pixels the core lists none: {:?}",
        by_pixel.keys().take(4).collect::<Vec<_>>()
    );
    leaves
}

/// The frame within one level of the core's and its resolves the core's outside the flagged
/// pixels, fewer than 0.02% of the frame; the trace at `windows` the core's; the leaves the
/// core's. Returns the core's frame.
fn same_as_core(name: &str, stream: &Stream, w: u32, h: u32, traced: usize) -> CoreFrame {
    let core = core_frame(stream, w, h).unwrap_or_else(|| panic!("{name}: no prepared frame"));
    assert!(core.data.labels.is_none(), "{name}: a labels table");
    let mut d: Drawer = drawer(w, h);
    let reported = d
        .draw_reported(&core.data)
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    let drawn = &reported.drawn;
    let g = gap(&core, drawn, w, UNDECIDED);
    // A pixel whose resolve or bytes are not the core's is traced alone first, so a failure names
    // what the drawer read there apart from the core.
    let apart: Vec<(u32, u32)> = (0..w * h)
        .filter(|&p| {
            let p = p as usize;
            drawn.flags[p] & UNDECIDED == 0
                && (core.resolves[p] != drawn.resolves[p]
                    || (0..4).any(|k| core.rgba[4 * p + k].abs_diff(drawn.rgba[4 * p + k]) > 1))
        })
        .map(|p| (p % w, p / w))
        .take(3)
        .collect();
    if !apart.is_empty() {
        let report = stream
            .resolve_trace(0, 0, w, h, true)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        for (x, y) in apart {
            let (_, ours) = d
                .draw_resolve_traced(&core.data, [x, y, x + 1, y + 1])
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let what = format!("{name}: pixel {x},{y}, apart from the core's");
            let core_pixel = report
                .get(&(x, y))
                .unwrap_or_else(|| panic!("{what}: the core lists no fragment there"));
            let t = ours
                .get(&(x, y))
                .unwrap_or_else(|| panic!("{what}: the drawer drew no fragment there; the core's {core_pixel:?}"));
            same_trace(&what, core_pixel, t);
        }
    }
    let leaves = same_leaves(name, stream, w, h, &reported.leaves, &drawn.flags);
    println!(
        "{name}: widest {} past-one {} resolves-differ {} flagged {} undecided {} deepest {} \
         batches {} leaves {leaves} draw {:?}",
        g.widest,
        g.past_one,
        g.resolve,
        g.flagged,
        drawn.stats.undecided,
        drawn.stats.deepest,
        drawn.stats.batches,
        drawn.stats.draw
    );
    assert_eq!(g.past_one, 0, "{name}: {g:?}");
    assert_eq!(g.resolve, 0, "{name}: {g:?}");
    assert!(
        g.flagged * 5000 < u64::from(w * h),
        "{name}: {} flagged pixels, 0.02% of the frame or more",
        g.flagged
    );
    let plain = d.draw_data(&core.data).unwrap();
    assert!(plain.rgba == drawn.rgba, "{name}: the reported draw's frame differs");
    if traced > 0 {
        let report = stream
            .resolve_trace(0, 0, w, h, true)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        for (x, y) in named(&report).into_iter().take(traced) {
            let window = [x.saturating_sub(3), y.saturating_sub(3), (x + 5).min(w), (y + 5).min(h)];
            let (traced, ours) = d
                .draw_resolve_traced(&core.data, window)
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let mut pixels = 0;
            for (at, pixel) in &report {
                if at.0 < window[0] || at.0 >= window[2] || at.1 < window[1] || at.1 >= window[3] {
                    continue;
                }
                if pixel.entries.is_empty() || traced.flags[(at.1 * w + at.0) as usize] & UNDECIDED != 0 {
                    continue;
                }
                let what = format!("{name}: pixel {},{} (named {x},{y})", at.0, at.1);
                let t = ours.get(at).unwrap_or_else(|| panic!("{what}: not traced"));
                same_trace(&what, pixel, t);
                pixels += 1;
            }
            println!("{name}: named pixel {x},{y}: {pixels} pixels around it traced as the core's");
        }
    }
    core
}

#[test]
fn the_stress_streams_order_as_the_core_orders_them() {
    for (name, w, h, stream) in scenes() {
        let core = same_as_core(&name, &stream, w, h, 4);
        let fragments = core.data.triangles.len() + core.data.layers.len();
        assert!(fragments > 0, "{name}: nothing drawn");
    }
}

#[test]
fn every_state_without_labels_draws_whole_as_the_core_draws_it() {
    let mut drawn = 0;
    for (name, w, h, stream) in every_state() {
        let Some(core) = core_frame(&stream, w, h) else {
            continue;
        };
        if core.data.labels.is_some() || !core.data.needs.is_empty() {
            println!("{name}: not drawn (labels or a need)");
            continue;
        }
        same_as_core(&name, &stream, w, h, 1);
        drawn += 1;
    }
    assert!(drawn >= 10, "{drawn} states drawn");
}

/// The core's entries at `(x, y)` holding two fragments of one `(order, sub)`.
fn repeated(pixel: &Pixel) -> bool {
    let mut seen: Vec<(u32, u32)> = pixel.entries.iter().map(|e| (e.order, e.sub)).collect();
    seen.sort_unstable();
    seen.windows(2).any(|p| p[0] == p[1])
}

#[test]
fn fragments_of_one_order_and_sub_keep_the_core_s_input_sequence_however_their_lists_arrive() {
    let mut checked = 0;
    for (name, w, h, stream) in scenes() {
        let report = stream.resolve_trace(0, 0, w, h, true).unwrap();
        let Some((&(x, y), _)) = report.iter().find(|(_, p)| repeated(p)) else {
            continue;
        };
        let core = core_frame(&stream, w, h).unwrap();
        let window = [x.saturating_sub(3), y.saturating_sub(3), (x + 5).min(w), (y + 5).min(h)];
        for reverse in [false, true] {
            let mut d = drawer(w, h);
            d.tune(Tuning {
                reverse,
                ..Tuning::default()
            });
            let (traced, ours) = d.draw_resolve_traced(&core.data, window).unwrap();
            for (at, pixel) in &report {
                if at.0 < window[0] || at.0 >= window[2] || at.1 < window[1] || at.1 >= window[3] {
                    continue;
                }
                if pixel.entries.is_empty() || traced.flags[(at.1 * w + at.0) as usize] & UNDECIDED != 0 {
                    continue;
                }
                let what = format!("{name} reverse {reverse}: pixel {},{}", at.0, at.1);
                same_trace(&what, pixel, ours.get(at).unwrap_or_else(|| panic!("{what}: not traced")));
            }
        }
        println!("{name}: pixel {x},{y} holds two fragments of one (order, sub)");
        checked += 1;
    }
    assert!(checked > 0, "no stream holds two fragments of one (order, sub) in a pixel");
}

/// A torus of `around` steps about its axis and `tube` about its tube, the steps about its axis
/// counted from `start`: every vertex lies where the same vertex of another start lies, bit for
/// bit, and the triangles are the same triangles, listed and indexed from another place. `upright`
/// stands it in the x-z plane.
fn torus(centre: [f64; 3], upright: bool, around: usize, tube: usize, start: usize) -> Shape {
    let (big, small) = (1.3, 0.45);
    let mut positions = Vec::new();
    for a in 0..around {
        let theta = std::f64::consts::TAU * ((a + start) % around) as f64 / around as f64;
        for b in 0..tube {
            let phi = std::f64::consts::TAU * b as f64 / tube as f64;
            let ring = big + small * libm::cos(phi);
            let (x, y, z) = (ring * libm::cos(theta), ring * libm::sin(theta), small * libm::sin(phi));
            let (y, z) = if upright { (z, y) } else { (y, z) };
            positions.push([centre[0] + x, centre[1] + y, centre[2] + z]);
        }
    }
    let at = |a: usize, b: usize| ((a % around) * tube + b % tube) as u32;
    let mut triangles = Vec::new();
    for a in 0..around {
        for b in 0..tube {
            triangles.push([at(a, b), at(a, b + 1), at(a + 1, b + 1)]);
            triangles.push([at(a, b), at(a + 1, b + 1), at(a + 1, b)]);
        }
    }
    Shape::new(ShapeData::Mesh {
        positions,
        triangles,
        normals: None,
    })
}

/// Two see-through tori linked through each other, both wound from `start`.
fn linked_tori(start: usize) -> Stream {
    let a = torus([-0.65, 0.0, 0.0], false, 24, 12, start);
    let b = torus([0.65, 0.0, 0.0], true, 24, 12, start);
    let ra = probes::mesh_record(1, &a, RED, false);
    let rb = probes::mesh_record(2, &b, BLUE, false);
    stream_of(view(), &[(a, ra), (b, rb)])
}

/// A pixel's bytes, resolve and flags as drawn, and its leaves as reported.
type Drawn1 = ([u8; 4], u8, u8, Vec<Seen>);

fn per_pixel(r: &arachne_gpu::drawer::Reported) -> Vec<Drawn1> {
    let mut out: Vec<Drawn1> = (0..(W * H) as usize)
        .map(|p| {
            let c = &r.drawn.rgba[4 * p..4 * p + 4];
            (c.try_into().unwrap(), r.drawn.resolves[p], r.drawn.flags[p], Vec::new())
        })
        .collect();
    for l in &r.leaves {
        out[(l.y * W + l.x) as usize]
            .3
            .push((l.object, l.part, l.shown, l.above, l.crossing));
    }
    out
}

/// Without the core as a reference: one closed see-through surface, its triangles listed from
/// another start, draws the same bytes, resolves and flags and reports the same leaves at every
/// pixel, so nothing the drawer decides follows the sequence fragments arrive in past what the
/// core's own order makes of it. Where the core's own frame or report moves with the start (a
/// tie its paint order breaks: a triangle's `sub` is its place in the list), the pixel is
/// counted and left out.
#[test]
fn a_closed_surface_wound_from_another_start_draws_the_same_frame_and_leaves() {
    let (first, second) = (linked_tori(0), linked_tori(7));
    let (ca, cb) = (
        core_frame(&first, W, H).expect("a prepared frame"),
        core_frame(&second, W, H).expect("a prepared frame"),
    );
    let core_leaves = |s: &Stream| {
        let mut by: BTreeMap<(u32, u32), Vec<Seen>> = BTreeMap::new();
        for ((x, y), pixel) in s.contributors(0, 0, W, H).unwrap() {
            let seen = pixel
                .leaves
                .iter()
                .enumerate()
                .map(|(i, l)| {
                    let above = pixel.leaves[i + 1..].iter().any(|o| o.object != l.object);
                    (l.object, l.part, l.shown, above, pixel.crossing)
                })
                .collect();
            by.insert((x, y), seen);
        }
        by
    };
    let (la, lb) = (core_leaves(&first), core_leaves(&second));
    let mut d = drawer(W, H);
    let ours_a = per_pixel(&d.draw_reported(&ca.data).unwrap());
    let ours_b = per_pixel(&d.draw_reported(&cb.data).unwrap());
    let (mut moved_core, mut moved, mut seen, mut overlapping) = (0, 0, 0, 0);
    let mut first_moved = None;
    for p in 0..(W * H) as usize {
        let at = (p as u32 % W, p as u32 / W);
        let still = ca.rgba[4 * p..4 * p + 4] == cb.rgba[4 * p..4 * p + 4]
            && ca.resolves[p] == cb.resolves[p]
            && la.get(&at) == lb.get(&at);
        if !still {
            moved_core += 1;
            continue;
        }
        if !ours_a[p].3.is_empty() {
            seen += 1;
        }
        if ours_a[p].3.len() > 1 {
            overlapping += 1;
        }
        if ours_a[p] != ours_b[p] {
            moved += 1;
            first_moved.get_or_insert((at, ours_a[p].clone(), ours_b[p].clone()));
        }
    }
    println!(
        "linked tori: {seen} pixels drawn, {overlapping} holding both tori, {moved_core} where the \
         core's own frame or leaves move with the start, {moved} where only the drawer's do"
    );
    assert!(
        overlapping >= 100,
        "{overlapping} pixels hold both tori where the core holds still: the scene tests too little"
    );
    assert_eq!(moved, 0, "the drawer moves with the start: first {first_moved:?}");
}
