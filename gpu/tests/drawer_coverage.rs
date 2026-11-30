//! Path layers, paints and point blocks drawn by the drawer against the core, both from the same
//! prepared frame in this run. For a stream of one layer over a clear background the frame's
//! alpha is the layer's coverage: the exact arm's lies within one level of the core's at every
//! pixel, on outlines made to break a port, each again after the view has turned. The approximate
//! arm (masks only) is drawn on the same outlines and its numbers printed, not asserted.

mod drawer_support;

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
    let report = stream.diagnostic_resolves(0, 0, w, h, false).unwrap();
    // Pixels of one fragment: the colour alone. Pixels of several fragments are the resolve's
    // (whose ordering step is the core's own only in part); their gap is printed.
    let (mut single, mut several_past_one, mut widest) = (0, 0, 0u8);
    for y in 0..h {
        for x in 0..w {
            let p = (y * w + x) as usize;
            let gap = (0..4)
                .map(|k| core.rgba[4 * p + k].abs_diff(drawn.rgba[4 * p + k]))
                .max()
                .unwrap();
            match report.get(&(x, y)).map_or(0, |px| px.entries.len()) {
                1 => {
                    single += 1;
                    widest = widest.max(gap);
                    assert!(gap <= 1, "pixel {x},{y}: {gap}");
                }
                0 => assert_eq!(gap, 0, "pixel {x},{y}: the background"),
                _ => several_past_one += u32::from(gap > 1),
            }
        }
    }
    println!(
        "soft sphere: {single} pixels of one face, widest {widest}; pixels of several past one level: \
         {several_past_one} (flagged {})",
        drawn
            .flags
            .iter()
            .filter(|f| **f & (UNDECIDED | UNPORTED) != 0)
            .count()
    );
    assert!(single > 1000);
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
