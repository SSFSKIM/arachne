//! Path layers, paints and point blocks drawn by the drawer against the core, both from the same
//! prepared frame in this run. For a stream of one layer over a clear background the frame's
//! alpha is the layer's coverage: the exact arm's lies within one level of the core's at every
//! pixel, on outlines made to break a port, each again after the view has turned. The approximate
//! arm (masks only) is drawn on the same outlines and its numbers printed, not asserted.

mod drawer_support;

use arachne_core::composite::{SAMPLES, area_coverage, sample_point};
use arachne_core::scanline::{self, Edge};
use arachne_core::stream::Stream;
use arachne_core::xf::*;
use arachne_gpu::drawer::{Arm, UNDECIDED, UNPORTED};
use drawer_support::core_common::streams::every_state;
use drawer_support::core_common::{flat_view, three_d_view};
use drawer_support::{core_frame, drawer, gap};

const W: u32 = 240;
const H: u32 = 135;
const CLEAR: [f64; 4] = [0.0, 0.0, 0.0, 0.0];
const WHITE: [f64; 4] = [1.0, 1.0, 1.0, 1.0];

/// Straight segments through `points` in CE's cubic layout.
fn lines(points: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let mut out = Vec::new();
    for w in points.windows(2) {
        let (a, b) = (w[0], w[1]);
        let at = |t: f64| std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t);
        out.extend([a, at(1.0 / 3.0), at(2.0 / 3.0), b]);
    }
    out
}

/// A closed polygon's outline in CE's cubic layout.
fn ring(points: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let mut closed = points.to_vec();
    closed.push(points[0]);
    lines(&closed)
}

fn record(slot: u32, points: Vec<[f64; 3]>, stroke: Option<f64>) -> (Shape, Record) {
    let shape = Shape::new(ShapeData::Path { points });
    let mut r = Record::new(RecordKind::Path, slot, 100 + slot);
    r.geometry.shape_a = Some(shape.key());
    match stroke {
        Some(width) => {
            r.paint.stroke = Paint::One(WHITE);
            r.paint.stroke_width = width;
        }
        None => r.paint.fill = Paint::One(WHITE),
    }
    (shape, r)
}

/// The outlines, by name: a fill with a hole; a fill wound the other way; a stroke crossing
/// itself; a stroke along a curve revealed up to the middle of one of its curves; a stroke
/// thinner than a cell; a stroke collapsed to a point.
fn outlines() -> Vec<(&'static str, Shape, Record)> {
    let outer = [
        [-2.5, -1.8, 0.0],
        [2.6, -1.9, 0.0],
        [2.4, 2.0, 0.0],
        [-2.7, 1.7, 0.0],
    ];
    let inner = [
        [-1.1, -0.7, 0.0],
        [-1.0, 0.9, 0.0],
        [1.2, 1.0, 0.0],
        [1.0, -0.8, 0.0],
    ];
    let mut holed = ring(&outer);
    holed.extend(ring(&inner));
    let wound: Vec<[f64; 3]> = [
        [-2.0, -1.5, 0.0],
        [-2.6, 1.1, 0.0],
        [0.3, 2.3, 0.0],
        [2.7, 0.6, 0.0],
        [1.9, -2.1, 0.0],
    ]
    .to_vec();
    let star: Vec<[f64; 3]> = (0..6)
        .map(|i| {
            let a = std::f64::consts::FRAC_PI_2 + (i * 2 % 5) as f64 * std::f64::consts::TAU / 5.0;
            [2.3 * libm::cos(a), 2.3 * libm::sin(a), 0.0]
        })
        .collect();
    let curve = vec![
        [-3.0, -1.0, 0.0],
        [-1.5, 2.5, 0.0],
        [-0.5, -2.5, 0.0],
        [0.8, 0.4, 0.0],
        [0.8, 0.4, 0.0],
        [2.0, 3.0, 0.0],
        [2.6, -2.2, 0.0],
        [3.2, 0.9, 0.0],
    ];
    let mut out = Vec::new();
    let (s, r) = record(1, holed, None);
    out.push(("hole", s, r));
    let (s, r) = record(1, ring(&wound), None);
    out.push(("reversed", s, r));
    let (s, r) = record(1, lines(&star), Some(24.0));
    out.push(("self-overlapping", s, r));
    let (s, mut r) = record(1, curve, Some(16.0));
    r.geometry.reveal = Some((0.0, 0.37));
    out.push(("reveal-mid-curve", s, r));
    let (s, r) = record(
        1,
        lines(&[[-3.0, -1.7, 0.0], [3.1, 1.4, 0.0], [-2.0, 1.9, 0.0]]),
        Some(0.6),
    );
    out.push(("thinner-than-a-cell", s, r));
    let (s, r) = record(1, vec![[0.4, -0.3, 0.0]; 4], Some(12.0));
    out.push(("collapsed", s, r));
    out
}

fn turned_view() -> View {
    let mut view = three_d_view(W, H);
    view.background = Background::Color(CLEAR);
    view.camera = Camera::ThreeD(ThreeDCamera {
        phi: 1.05,
        theta: -0.6,
        gamma: 0.35,
        focal_distance: 20.0,
        zoom: 1.0,
        exponential_projection: false,
        light_source: [-7.0, -9.0, 10.0],
        shading_factor: 0.2,
        should_apply_shading: false,
    });
    view
}

fn stream_of(view: View, shape: Shape, record: Record) -> Stream {
    let d = arachne_core::probes::first_delta(view, &[(shape, record)], &[1]);
    let mut s = Stream::new();
    s.apply(&d).expect("the outline's delta applies");
    s
}

#[test]
fn one_layer_s_coverage_lies_within_one_level_of_the_core_s_on_outlines_made_to_break_a_port() {
    for turned in [false, true] {
        for (name, shape, mut record) in outlines() {
            let view = if turned {
                record.depth.space = Space::World;
                turned_view()
            } else {
                flat_view(W, H, CLEAR)
            };
            let name = format!("{name}{}", if turned { " (turned)" } else { "" });
            let stream = stream_of(view, shape, record);
            let core =
                core_frame(&stream, W, H).unwrap_or_else(|| panic!("{name}: the core refused it"));
            assert!(
                core.data.layers.len() <= 1,
                "{name}: {} layers",
                core.data.layers.len()
            );
            let partial = (0..(W * H) as usize)
                .filter(|p| core.rgba[4 * p + 3] != 0 && core.rgba[4 * p + 3] != 255)
                .count();
            for arm in [Arm::Exact, Arm::Approximate] {
                let mut d = drawer(W, H);
                d.set_arm(arm);
                let drawn = d
                    .draw_data(&core.data)
                    .unwrap_or_else(|e| panic!("{name} {arm:?}: {e}"));
                let g = gap(&core, &drawn, W, 0);
                println!(
                    "{name} {arm:?}: partial pixels {partial}, widest {} past-one {} resolves-differ {} \
                     fragments {} record {} B",
                    g.widest,
                    g.past_one,
                    g.resolve,
                    drawn.stats.fragments,
                    drawn.stats.record_bytes
                );
                if arm == Arm::Exact {
                    assert_eq!(g.past_one, 0, "{name}: {g:?}");
                }
            }
            if !name.starts_with("collapsed") {
                assert!(partial > 20, "{name}: {partial} partial pixels");
            }
        }
    }
}

#[test]
fn a_gradient_s_colour_lies_within_one_level_of_the_core_s() {
    let (_, w, h, stream) = every_state()
        .into_iter()
        .find(|(n, ..)| n == "gradient")
        .expect("the gradient state");
    let core = core_frame(&stream, w, h).unwrap();
    assert!(
        core.data.layers.iter().any(|l| l.paint == 1),
        "a gradient layer"
    );
    let drawn = drawer(w, h).draw_data(&core.data).unwrap();
    let g = gap(&core, &drawn, w, 0);
    println!(
        "gradient: widest {} past-one {} resolves-differ {}",
        g.widest, g.past_one, g.resolve
    );
    assert_eq!(g.past_one, 0, "{g:?}");
}

#[test]
fn a_lit_face_s_colour_lies_within_one_level_of_the_core_s() {
    let (_, w, h, stream) = every_state()
        .into_iter()
        .find(|(n, ..)| n == "soft-sphere")
        .expect("the soft sphere");
    let core = core_frame(&stream, w, h).unwrap();
    assert!(core.data.layers.iter().any(|l| l.paint == 2), "a lit layer");
    let drawn = drawer(w, h).draw_data(&core.data).unwrap();
    // A pixel inside a face is the face's colour alone, the face in front opaque and covering it
    // (the fast resolve); the others are the resolve's, whose ordering step is the core's own only
    // in part, and flagged where the 32-bit reading could not decide.
    let fast = core.resolves.iter().filter(|r| **r == 1).count();
    let g = gap(&core, &drawn, w, UNDECIDED | UNPORTED);
    println!(
        "soft sphere: {fast} pixels of one face in front; widest {} past-one {} resolves-differ {} flagged {}",
        g.widest, g.past_one, g.resolve, g.flagged
    );
    assert!(fast > 200, "{fast} fast pixels");
    assert_eq!(g.past_one, 0, "{g:?}");
}

#[test]
fn point_blocks_lie_within_one_level_of_the_core_and_coincident_points_draw_as_the_core_draws_them()
{
    // Points along a line in one colour or another, some opaque, some not, and five drawn at one
    // place (the opaque pass keeps the later of coincident opaque blocks).
    let mut points: Vec<[f64; 3]> = (0..24)
        .map(|i| [-3.0 + 0.25 * i as f64, -1.0 + 0.08 * (i % 5) as f64, 0.0])
        .collect();
    points.extend([[0.5, 1.2, 0.0]; 5]);
    let n = points.len();
    let palette = [
        [0.9, 0.2, 0.1, 1.0],
        [0.1, 0.6, 0.9, 0.6],
        [0.2, 0.9, 0.3, 1.0],
    ];
    let colours = Stops::new((0..n).map(|i| palette[i % 3]).collect());
    let cloud = Shape::new(ShapeData::Path { points });
    let mut r = Record::new(RecordKind::Points, 1, 101);
    r.geometry.shape_a = Some(cloud.key());
    r.body = Body::Points(Points {
        colors: colours.key(),
        radius: 6.0,
    });
    let mut d = arachne_core::probes::first_delta(
        flat_view(W, H, [0.05, 0.05, 0.1, 1.0]),
        &[(cloud, r)],
        &[1],
    );
    d.upload_paints = vec![colours];
    let mut stream = Stream::new();
    stream.apply(&d).expect("the points' delta applies");
    let core = core_frame(&stream, W, H).unwrap();
    assert!(
        core.data.blocks.len() >= n,
        "{} blocks",
        core.data.blocks.len()
    );
    let drawn = drawer(W, H).draw_data(&core.data).unwrap();
    let g = gap(&core, &drawn, W, UNDECIDED);
    println!(
        "points: widest {} past-one {} resolves-differ {} undecided {}",
        g.widest, g.past_one, g.resolve, g.flagged
    );
    assert_eq!(g.past_one, 0, "{g:?}");
    assert_eq!(g.resolve, 0, "{g:?}");
}

/// A long sliver whose two long edges lean apart (its pixels covered on one side of each cell
/// row more than the other), and a horizontal stroke thinner than the rows of order points,
/// between two of them: coverage at every pixel it crosses and no order point inside.
fn cell_outlines() -> Vec<(&'static str, Shape, Record)> {
    let mut out = outlines();
    let (s, r) = record(
        1,
        ring(&[[-3.4, -0.62, 0.0], [3.3, -0.31, 0.0], [-2.9, -0.47, 0.0]]),
        None,
    );
    out.push(("sliver", s, r));
    // Rows of order points lie at (k + 0.5) / 16 of a pixel; 0.178 is 0.03 px wide at this size,
    // centred 2/16 into pixel row 60.
    let y = 4.0 - 60.125 * 8.0 / f64::from(H);
    let (s, r) = record(1, lines(&[[-3.0, y, 0.0], [3.0, y, 0.0]]), Some(0.178));
    out.push(("between-order-points", s, r));
    out
}

/// Whether order point `s` of pixel `(x, y)` lies within `near` of an edge: where a 32-bit
/// reading of its winding may go either way.
fn on_an_edge(edges: &[Edge], x: u32, y: u32, s: usize, near: f64) -> bool {
    let [px, py] = sample_point(x, y, s);
    edges
        .iter()
        .any(|e| e.y0 <= py + near && py - near <= e.y1 && (e.x_at(py) - px).abs() < near)
}

#[test]
fn a_path_s_traced_cells_area_and_mask_lie_within_one_level_of_the_core_s_diagnostics() {
    for (name, shape, record) in cell_outlines() {
        let stream = stream_of(flat_view(W, H, CLEAR), shape, record);
        let core = core_frame(&stream, W, H).unwrap_or_else(|| panic!("{name}: refused"));
        let trace = stream
            .resolve_trace(0, 0, W, H, false)
            .unwrap_or_else(|e| panic!("{name}: the core's trace: {e:?}"));
        let (_, lists) = drawer(W, H)
            .draw_traced(&core.data, [0, 0, W, H])
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let edges: Vec<Edge> = core
            .data
            .edges
            .iter()
            .map(|e| Edge {
                x0: e.x0,
                y0: e.y0,
                x1: e.x1,
                y1: e.y1,
                dir: e.dir,
            })
            .collect();
        let every: Vec<u32> = (0..edges.len() as u32).collect();
        let (mut both, mut core_only, mut gpu_only, mut no_point) = (0, 0, 0, 0);
        let (mut widest_cell, mut widest_area, mut masks_off_edge) = (0u8, 0u8, 0);
        let pixels: std::collections::BTreeSet<(u32, u32)> =
            trace.keys().chain(lists.keys()).copied().collect();
        for (x, y) in pixels {
            let c = trace
                .get(&(x, y))
                .and_then(|p| Some((p.entries.first()?, p.reads.as_ref()?.coverage8[0])));
            let g = lists.get(&(x, y)).and_then(|l| l.first());
            match (c, g) {
                (Some((entry, area8)), Some(g)) => {
                    both += 1;
                    let cells = g.cells.expect("the exact arm's cells");
                    for s in 0..SAMPLES {
                        let gap = cells[s].abs_diff(entry.coverage[s]);
                        widest_cell = widest_cell.max(gap);
                        assert!(
                            gap <= 1,
                            "{name} ({x}, {y}) cell {s}: drawer {:?}, core {:?}",
                            cells,
                            entry.coverage
                        );
                    }
                    let a8 = area_coverage(g.area.expect("the exact arm's area"));
                    widest_area = widest_area.max(a8.abs_diff(area8));
                    assert!(
                        a8.abs_diff(area8) <= 1,
                        "{name} ({x}, {y}): area drawer {a8}, core {area8}"
                    );
                    let mask = scanline::mask(&edges, &every, x, y);
                    if mask == 0 && area8 > 0 {
                        no_point += 1;
                    }
                    for s in 0..SAMPLES {
                        if (g.mask ^ mask) & (1 << s) != 0 {
                            assert!(
                                on_an_edge(&edges, x, y, s, 1e-4),
                                "{name} ({x}, {y}) point {s}: drawer mask {:016b}, core {mask:016b}",
                                g.mask
                            );
                            masks_off_edge += 1;
                        }
                    }
                }
                // A pixel only one side holds: its coverage at most one level on the other.
                (Some((entry, area8)), None) => {
                    core_only += 1;
                    assert!(
                        area8 <= 1 && entry.coverage.iter().all(|&b| b <= 1),
                        "{name} ({x}, {y}): the core covers it ({area8}, {:?}), the drawer not",
                        entry.coverage
                    );
                }
                (None, Some(g)) => {
                    gpu_only += 1;
                    let a8 = area_coverage(g.area.unwrap_or(0.0));
                    assert!(
                        a8 <= 1 && g.cells.is_some_and(|c| c.iter().all(|&b| b <= 1)),
                        "{name} ({x}, {y}): the drawer covers it ({a8}, {:?}), the core not",
                        g.cells
                    );
                }
                (None, None) => {}
            }
        }
        println!(
            "{name}: {both} pixels both, {core_only} core only, {gpu_only} drawer only; widest cell \
             {widest_cell}, widest area {widest_area}; {no_point} covered with no order point; \
             {masks_off_edge} mask bits apart on an edge"
        );
        // The collapsed stroke covers nothing on either side (the existing test's own case).
        if name != "collapsed" {
            assert!(both > 20, "{name}: {both} pixels");
        }
        if name == "between-order-points" {
            assert!(
                no_point > 50,
                "{name}: {no_point} pixels with no order point"
            );
        }
    }
}

/// A rectangle filled black to white over `along` of a CE unit, in direction `dir`.
fn steep(dir: [f64; 2], along: f64) -> Stream {
    let (shape, mut r) = record(
        1,
        ring(&[
            [-3.0, -2.5, 0.0],
            [3.0, -2.5, 0.0],
            [3.0, 2.5, 0.0],
            [-3.0, 2.5, 0.0],
        ]),
        None,
    );
    r.paint.fill = Paint::Two([[0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]]);
    let half = [dir[0] * along / 2.0, dir[1] * along / 2.0];
    r.paint.gradient = Some([
        [0.3 - half[0], 0.2 - half[1], 0.0],
        [0.3 + half[0], 0.2 + half[1], 0.0],
    ]);
    stream_of(flat_view(W, H, CLEAR), shape, r)
}

#[test]
fn a_steep_gradient_s_colour_lies_within_one_level_of_the_core_s() {
    // Black to white over about three pixels, across and on a diagonal, and over a hundredth of
    // one.
    let d = std::f64::consts::FRAC_1_SQRT_2;
    for (name, dir, along) in [
        ("across", [1.0, 0.0], 0.18),
        ("diagonal", [d, d], 0.18),
        ("vertical", [0.0, 1.0], 0.18),
        ("within a pixel", [d, -d], 0.0006),
    ] {
        let core = core_frame(&steep(dir, along), W, H).unwrap();
        assert!(
            core.data.layers.iter().any(|l| l.paint == 1),
            "{name}: a gradient layer"
        );
        let drawn = drawer(W, H).draw_data(&core.data).unwrap();
        let g = gap(&core, &drawn, W, 0);
        let between = (0..(W * H) as usize)
            .filter(|p| (16..240).contains(&core.rgba[4 * p]))
            .count();
        println!(
            "steep gradient {name}: {between} pixels between its ends; widest {} past-one {} \
             resolves-differ {}",
            g.widest, g.past_one, g.resolve
        );
        assert_eq!(g.past_one, 0, "{name}: {g:?}");
        if along > 0.01 {
            assert!(between > 100, "{name}: {between} pixels between the ends");
        }
    }
}

#[test]
fn a_gradient_of_many_stops_lies_within_one_level_of_the_core_s() {
    // 1,025 stops 64 units apart, black and white in turn: one unit of the parameter moves a
    // pixel by about four levels, so the walk to each pixel must be the core's to the unit.
    let colours = Stops::new(
        (0..1025)
            .map(|i| {
                if i % 2 == 0 {
                    [0.0, 0.0, 0.0, 1.0]
                } else {
                    [1.0, 1.0, 1.0, 1.0]
                }
            })
            .collect(),
    );
    for (name, ends) in [
        ("over the rectangle", [[-3.0, -0.4, 0.0], [3.0, 0.4, 0.0]]),
        ("far past it", [[-31.0, -2.0, 0.0], [29.0, 2.0, 0.0]]),
        ("down it", [[0.2, -2.6, 0.0], [-0.1, 2.4, 0.0]]),
    ] {
        let (shape, mut r) = record(
            1,
            ring(&[
                [-3.0, -2.5, 0.0],
                [3.0, -2.5, 0.0],
                [3.0, 2.5, 0.0],
                [-3.0, 2.5, 0.0],
            ]),
            None,
        );
        r.paint.fill = Paint::Table(colours.key());
        r.paint.gradient = Some(ends);
        let mut d = arachne_core::probes::first_delta(flat_view(W, H, CLEAR), &[(shape, r)], &[1]);
        d.upload_paints = vec![colours.clone()];
        let mut stream = Stream::new();
        stream.apply(&d).expect("the gradient's delta applies");
        let core = core_frame(&stream, W, H).unwrap();
        let stops: u32 = core
            .data
            .gradients
            .iter()
            .map(|g| g.stops[1] - g.stops[0])
            .max()
            .unwrap_or(0);
        assert_eq!(stops, 1025, "{name}: the gradient's stops");
        let drawn = drawer(W, H).draw_data(&core.data).unwrap();
        let g = gap(&core, &drawn, W, 0);
        let levels: std::collections::BTreeSet<u8> =
            (0..(W * H) as usize).map(|p| core.rgba[4 * p]).collect();
        println!(
            "many stops {name}: {} distinct levels; widest {} past-one {} resolves-differ {}",
            levels.len(),
            g.widest,
            g.past_one,
            g.resolve
        );
        assert_eq!(g.past_one, 0, "{name}: {g:?}");
        assert!(levels.len() > 10, "{name}: {} levels", levels.len());
    }
}
