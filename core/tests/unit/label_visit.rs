//! The label plan's lazy visit held to `visit_pixels` ([`BY_VISIT_PIXELS`]).
//!
//! The plan reads, at each pixel of a label's box, the order points the label's records hold and
//! the depths of the sheets' fills there. Its label-only visit builds no coverage rows, leaves each
//! stroke's own share as the raster left it, and makes a fragment's depths on first read. On
//! scenes with labels over sheets, over an instanced batch and over a pair of strokes whose
//! shares a resolve would fill, the plan it makes equals the plan made through `visit_pixels`,
//! and the frames are equal; and it makes no share and fewer depth rows.
//!
//! Unit tests of the core (`label_plan.rs` includes them): the reference is a test build's alone.
//! Every draw is on one thread, the calling one, which the switches are set on.

use super::{BY_VISIT_PIXELS, LabelPlan, Outcome};
use crate::composite::{LABEL_DEPTHS_ASKEW, OWN_FILLS, Rendered, VISIT_DEPTH_ROWS};
use crate::depth::Planarity;
use crate::stream::Stream;
use crate::xf::{
    Affine, Body, Camera, FEATURE_MEMBERS, Instances, Paint, PaintBlock, Part, Record, RecordKind,
    Shape, ShapeData, SourceNode, Space, Stops, View,
};

const W: u32 = 320;
const H: u32 = 180;
const WHITE: [f64; 4] = [1.0, 1.0, 1.0, 1.0];
const BLUE: [f64; 4] = [0.2, 0.3, 0.9, 1.0];
const SQUARE: &str = "arachne.mobject.geometry.polygram.Square";
const CUBE: &str = "arachne.mobject.three_d.three_dimensions.Cube";
const GLYPH: &str = "arachne.mobject.svg.svg_mobject.VMobjectFromSVGPath";
const TEX: &str = "arachne.mobject.text.tex_mobject.MathTex";

/// A view from `phi` and `theta` (degrees), unshaded.
fn view(phi: f64, theta: f64) -> View {
    let mut v = crate::probes::view(W, H, phi.to_radians(), theta.to_radians());
    if let Camera::ThreeD(c) = &mut v.camera {
        c.should_apply_shading = false;
    }
    v
}

/// The views each scene is drawn under: straight down the z axis, and turned off it.
fn views() -> [View; 2] {
    [view(0.0, -90.0), view(40.0, -70.0)]
}

/// The straight path from `a` to `b` in CE's cubic layout.
fn segment(a: [f64; 3], b: [f64; 3]) -> Vec<[f64; 3]> {
    [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]
        .map(|t| std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t))
        .to_vec()
}

/// A closed polygon through `corners` in CE's cubic layout.
fn polygon(corners: &[[f64; 3]]) -> Vec<[f64; 3]> {
    (0..corners.len())
        .flat_map(|i| segment(corners[i], corners[(i + 1) % corners.len()]))
        .collect()
}

/// The rectangle `x` by `y`, wound counter-clockwise in the world, each corner at the depth `z`
/// gives it.
fn rect(x: [f64; 2], y: [f64; 2], z: impl Fn(f64, f64) -> f64) -> Vec<[f64; 3]> {
    vec![
        [x[0], y[0], z(x[0], y[0])],
        [x[1], y[0], z(x[1], y[0])],
        [x[1], y[1], z(x[1], y[1])],
        [x[0], y[1], z(x[0], y[1])],
    ]
}

/// A path record of object `100 + slot` in world space through `points`, drawn from `source`.
fn path(slot: u32, points: Vec<[f64; 3]>, source: &[(u32, &str)]) -> (Shape, Record) {
    let shape = Shape::new(ShapeData::Path { points });
    let mut r = Record::new(RecordKind::Path, slot, 100 + slot);
    r.geometry.shape_a = Some(shape.key());
    r.depth.space = Space::World;
    if !source.is_empty() {
        r.source = vec![
            source
                .iter()
                .map(|(token, class)| SourceNode {
                    token: *token,
                    class: (*class).into(),
                })
                .collect(),
        ];
    }
    (shape, r)
}

/// A face of a cube of object `owner`, a sheet: `corners` filled with `rgba`.
fn face(slot: u32, corners: &[[f64; 3]], rgba: [f64; 4], owner: u32) -> (Shape, Record) {
    let (shape, mut r) = path(
        slot,
        polygon(corners),
        &[(10 + slot, SQUARE), (owner, CUBE)],
    );
    r.paint.fill = Paint::One(rgba);
    (shape, r)
}

/// A one-glyph label of facing group 7 at `centre`: a white rectangle of half extents `half`
/// about it, at its fixed orientation.
fn label(slot: u32, centre: [f64; 3], half: [f64; 2]) -> (Shape, Record) {
    label_of(slot, 7, centre, half)
}

/// [`label`], of facing group `group`.
fn label_of(slot: u32, group: u32, centre: [f64; 3], half: [f64; 2]) -> (Shape, Record) {
    let corners = rect(
        [centre[0] - half[0], centre[0] + half[0]],
        [centre[1] - half[1], centre[1] + half[1]],
        |_, _| centre[2],
    );
    let (shape, mut r) = path(
        slot,
        polygon(&corners),
        &[(50 + slot, GLYPH), (90 + group, TEX)],
    );
    r.paint.fill = Paint::One(WHITE);
    r.depth.fixed_orientation_centre = Some(centre);
    r.facing_group = group;
    (shape, r)
}

/// A label over one flat sheet at `z` that overlaps its glyph but misses its centre (`x` from
/// 0.2 to 1.2, the glyph from -0.5 to 0.5): the centre ray decides nothing, so the depths read
/// over the overlap decide the pair, the sheet qualifying in front of the label (`z` above 0)
/// and not behind it.
fn label_beside_a_sheet(z: f64) -> Scene {
    Scene {
        items: vec![
            label(1, [0.0, 0.0, 0.0], [0.5, 0.3]),
            face(
                2,
                &rect([0.2, 1.2], [-1.0, 1.0], |_, _| z),
                [0.2, 0.3, 0.9, 0.5],
                1,
            ),
        ],
        ..Scene::default()
    }
}

/// Twelve labels, their glyphs overlapping one another in a cluster, under and between three
/// translucent sheets covering the whole frame (one in front of them, one crossing their depths,
/// one behind): many label and sheet pairs read at each pixel.
fn dense_labels() -> Scene {
    let mut items: Vec<(Shape, Record)> = (0..12u32)
        .map(|i| {
            let t = f64::from(i);
            let centre = [0.08 * t - 0.45, 0.05 * (t % 4.0) - 0.08, 0.04 * t - 0.2];
            label_of(1 + i, 10 + i, centre, [0.6, 0.35])
        })
        .collect();
    let wide = [-8.0, 8.0];
    for (k, z) in [(0u32, 1.5), (1, 0.0), (2, -1.5)] {
        let depth = move |x: f64, _: f64| if k == 1 { z + 0.02 * x } else { z };
        items.push(face(
            13 + k,
            &rect(wide, [-5.0, 5.0], depth),
            [0.2 + 0.3 * f64::from(k), 0.3, 0.9, 0.4],
            2 + k,
        ));
    }
    Scene {
        items,
        ..Scene::default()
    }
}

/// A stroke of `rgba`, `width` wide, along `points`, on no plane of its own.
fn line(slot: u32, points: Vec<[f64; 3]>, rgba: [f64; 4], width: f64) -> (Shape, Record) {
    let (shape, mut r) = path(slot, points, &[]);
    r.planes = Some(vec![Planarity::Curve.code()]);
    r.paint.stroke = Paint::One(rgba);
    r.paint.stroke_width = width;
    (shape, r)
}

/// What a scene draws: its records in order, and what an `instances` record among them names
/// beyond its own shape: its paint tables and its parts' prototypes.
#[derive(Default)]
struct Scene {
    items: Vec<(Shape, Record)>,
    paints: Vec<Stops>,
    parts: Vec<Shape>,
}

/// A stream of what `scene` draws under `view`.
fn stream(view: &View, scene: &Scene) -> Stream {
    let order: Vec<u32> = scene.items.iter().map(|(_, r)| r.slot).collect();
    let mut d = crate::probes::first_delta(view.clone(), &scene.items, &order);
    for shape in &scene.parts {
        if !d.upload.iter().any(|s| s.key() == shape.key()) {
            d.upload.push(shape.clone());
        }
    }
    d.upload_paints = scene.paints.clone();
    let mut s = Stream::new();
    s.apply(&d).expect("the delta applies");
    s
}

/// A label inside a translucent cube: its front face nearer, its rear face farther, and a side
/// face crossing the label's depth beside it.
fn label_in_a_cube() -> Scene {
    let translucent = [0.2, 0.3, 0.9, 0.5];
    Scene {
        items: vec![
            label(1, [0.0, 0.0, 0.0], [0.5, 0.3]),
            face(
                2,
                &rect([-1.0, 1.0], [-1.0, 1.0], |_, _| 1.0),
                translucent,
                1,
            ),
            face(
                3,
                &rect([-1.0, 1.0], [-1.0, 1.0], |_, _| -1.0),
                translucent,
                1,
            ),
            face(
                4,
                &rect([0.2, 1.2], [-1.0, 1.0], |x, _| 2.0 * x - 1.0),
                [0.9, 0.5, 0.2, 0.6],
                1,
            ),
        ],
        ..Scene::default()
    }
}

/// A label under a sheet, with a batch of arrows as one `instances` record between them (a run
/// of groups of a shaft, a line, and a tip, a filled triangle), the shafts crossing the label's
/// box and each other.
fn label_over_an_instanced_batch() -> Scene {
    let shaft = Shape::new(ShapeData::Path {
        points: segment([0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),
    });
    let tip = Shape::new(ShapeData::Path {
        points: polygon(&[[1.0, -0.1, 0.0], [1.25, 0.0, 0.0], [1.0, 0.1, 0.0]]),
    });
    let placements: Vec<Affine> = (0..6u32)
        .flat_map(|g| {
            let turn = 0.5 + 0.45 * f64::from(g);
            let (c, s) = (libm::cos(turn), libm::sin(turn));
            let length = 1.6 + 0.2 * f64::from(g);
            let place = [
                [length * c, -length * s, 0.0, -0.8 * c],
                [length * s, length * c, 0.0, -0.8 * s],
                [0.0, 0.0, length, 0.2 + 0.05 * f64::from(g)],
            ];
            // The shaft and the tip of one arrow share its placement.
            [place, place]
        })
        .collect();
    let colours = [[0.9, 0.2, 0.15, 1.0], BLUE, [0.2, 0.8, 0.3, 0.6]];
    let rows = Stops::new(
        (0..placements.len())
            .map(|i| colours[(i / 2) % 3])
            .collect(),
    );
    let mut r = Record::new(RecordKind::Instances, 3, 103);
    r.geometry.shape_a = Some(shaft.key());
    r.paint = PaintBlock {
        stroke: Paint::One(WHITE),
        stroke_width: 6.0,
        ..PaintBlock::default()
    };
    r.depth.space = Space::World;
    r.features |= FEATURE_MEMBERS;
    // Each shaft on no plane of its own, each tip flat.
    r.planes = Some(
        (0..placements.len())
            .map(|i| {
                if i % 2 == 0 {
                    Planarity::Curve.code()
                } else {
                    Planarity::Newell.code()
                }
            })
            .collect(),
    );
    r.body = Body::Instances(Instances {
        objects: (0..placements.len() as u32).map(|i| 1000 + i).collect(),
        placements,
        fill: rows.key(),
        stroke: rows.key(),
        parts: vec![Part {
            shape: tip.key(),
            paint: PaintBlock {
                fill: Paint::One(WHITE),
                stroke: Paint::One(WHITE),
                stroke_width: 2.0,
                ..PaintBlock::default()
            },
        }],
        widths: Vec::new(),
    });
    Scene {
        items: vec![
            label(1, [0.0, 0.0, 0.0], [0.5, 0.3]),
            face(
                2,
                &rect([-1.0, 1.0], [-1.0, 1.0], |_, _| 1.0),
                [0.2, 0.3, 0.9, 0.5],
                1,
            ),
            (shaft, r),
        ],
        paints: vec![rows],
        parts: vec![tip],
    }
}

/// A label under a sheet crossing its depth, with two strokes on no plane of their own crossing
/// each other in the label's box, each rising through it: a pair whose shares a resolve fills.
fn label_over_a_stroke_pair() -> Scene {
    Scene {
        items: vec![
            label(1, [0.0, 0.0, 0.0], [0.5, 0.3]),
            face(
                2,
                &rect([-1.0, 1.0], [-1.0, 1.0], |x, _| 0.5 * x),
                [0.2, 0.3, 0.9, 0.5],
                1,
            ),
            line(
                3,
                segment([-1.5, -0.4, -0.3], [1.5, 0.4, 0.6]),
                [0.9, 0.2, 0.15, 1.0],
                5.0,
            ),
            line(
                4,
                segment([-1.5, 0.5, 0.5], [1.5, -0.5, -0.2]),
                [0.9, 0.8, 0.2, 0.7],
                5.0,
            ),
        ],
        ..Scene::default()
    }
}

/// A scene by name, and whether strokes carrying an own share cross its label's box.
type Named = (&'static str, fn() -> Scene, bool);

/// The scenes.
fn scenes() -> [Named; 6] {
    [
        ("a label in a cube", label_in_a_cube, false),
        (
            "a label beside a sheet in front of it",
            || label_beside_a_sheet(0.5),
            false,
        ),
        (
            "a label beside a sheet behind it",
            || label_beside_a_sheet(-0.5),
            false,
        ),
        ("dense labels", dense_labels, false),
        (
            "a label over an instanced batch",
            label_over_an_instanced_batch,
            true,
        ),
        ("a label over a stroke pair", label_over_a_stroke_pair, true),
    ]
}

/// `draw`'s result, the plan read through `visit_pixels` when `reference`.
fn under<T>(reference: bool, draw: impl FnOnce() -> T) -> T {
    let before = BY_VISIT_PIXELS.replace(reference);
    let out = draw();
    BY_VISIT_PIXELS.set(before);
    out
}

/// The plan `s` makes, through the reference when `reference`, with the shares the passes made
/// the pixel's and the depth rows the visits made while it was made.
fn plan(s: &Stream, reference: bool) -> (LabelPlan, usize, usize) {
    let (fills, rows) = (OWN_FILLS.get(), VISIT_DEPTH_ROWS.get());
    let plan = under(reference, || s.label_plan(W, H))
        .expect("the frame draws")
        .expect("the frame draws a label");
    (plan, OWN_FILLS.get() - fills, VISIT_DEPTH_ROWS.get() - rows)
}

/// The frame `s` draws on one thread, its plan read through the reference when `reference`.
fn frame(s: &Stream, reference: bool) -> Rendered {
    under(reference, || s.render(W, H, 1).expect("the frame draws"))
}

/// That two plans are one, part by part.
fn assert_same_plan(case: &str, got: &LabelPlan, want: &LabelPlan) {
    assert_eq!(got.groups, want.groups, "{case}: the groups");
    assert_eq!(got.label_of, want.label_of, "{case}: each entry's label");
    assert_eq!(got.overlay, want.overlay, "{case}: the overlay");
    assert_eq!(got.sheet_of, want.sheet_of, "{case}: each fill's sheet");
    assert_eq!(
        got.behind, want.behind,
        "{case}: the sheets each label goes behind"
    );
    assert_eq!(got.pairs, want.pairs, "{case}: the pairs");
}

/// On every scene, under two cameras, the plan made through the label-only visit is the plan
/// made through `visit_pixels`, and the frames it places the labels in are equal.
#[test]
fn the_label_only_visit_makes_the_plan_visit_pixels_makes() {
    for view in views() {
        for (name, scene, _) in scenes() {
            let Camera::ThreeD(c) = &view.camera else {
                unreachable!("a 3D view")
            };
            let case = format!("{name}, phi {:.3} theta {:.3}", c.phi, c.theta);
            let s = stream(&view, &scene());
            let (want, _, _) = plan(&s, true);
            assert!(!want.pairs.is_empty(), "{case}: the label meets no sheet");
            let (got, _, _) = plan(&s, false);
            assert_same_plan(&case, &got, &want);
            let (got, want) = (frame(&s, false), frame(&s, true));
            let differ = got
                .rgba
                .chunks(4)
                .zip(want.rgba.chunks(4))
                .filter(|(a, b)| a != b)
                .count();
            assert!(got == want, "{case}: the frames differ at {differ} pixels");
        }
    }
}

/// The label-only visit makes no stroke's own share, where `visit_pixels` makes every one on
/// the tiles it reads, and makes a depth row only where the plan reads one: fewer than
/// `visit_pixels` makes, one for every fragment.
#[test]
fn the_label_only_visit_makes_no_share_and_only_the_depths_the_plan_reads() {
    let view = views()[0].clone();
    for (name, scene, strokes) in scenes() {
        let s = stream(&view, &scene());
        let (_, reference_fills, reference_rows) = plan(&s, true);
        let (_, fills, rows) = plan(&s, false);
        assert_eq!(fills, 0, "{name}: the label-only visit made {fills} shares");
        assert_eq!(
            reference_fills > 0,
            strokes,
            "{name}: visit_pixels made {reference_fills} shares"
        );
        assert!(
            rows > 0 && rows < reference_rows,
            "{name}: the label-only visit made {rows} depth rows, visit_pixels {reference_rows}"
        );
    }
}

/// A sheet overlapping a label's glyph but missing its centre is decided by the depths the visit
/// reads over the overlap alone: in front of the label it qualifies, behind it it does not,
/// through the label-only visit as through `visit_pixels`. A wrong read (each fragment given the
/// next one's depths) changes both outcomes, so the equality above fails on it.
#[test]
fn a_sheet_missing_the_label_s_centre_is_decided_by_the_depths_the_visit_reads() {
    let view = views()[0].clone();
    for (z, want) in [(0.5, Outcome::Qualifies), (-0.5, Outcome::NotNearer)] {
        let s = stream(&view, &label_beside_a_sheet(z));
        let (reference, _, _) = plan(&s, true);
        let (got, _, _) = plan(&s, false);
        let outcomes = |p: &LabelPlan| -> Vec<(Outcome, bool)> {
            p.pairs.iter().map(|q| (q.outcome, q.centre)).collect()
        };
        assert_eq!(
            outcomes(&reference),
            vec![(want, false)],
            "z {z}: the reference"
        );
        assert_eq!(
            outcomes(&got),
            vec![(want, false)],
            "z {z}: the label-only visit"
        );
        let before = LABEL_DEPTHS_ASKEW.replace(true);
        let (askew, _, _) = plan(&s, false);
        LABEL_DEPTHS_ASKEW.set(before);
        assert_ne!(
            outcomes(&askew),
            outcomes(&reference),
            "z {z}: a wrong read leaves the plan"
        );
    }
}

/// Many labels overlapping over sheets covering the frame: the label-only visit makes each
/// fragment's depth row at most once a pixel, however many labels read it there, and keeps no
/// row, so it makes no more rows than `visit_pixels`, which makes every fragment's.
#[test]
fn many_overlapping_labels_cost_the_label_only_visit_no_more_than_visit_pixels() {
    let view = views()[0].clone();
    let s = stream(&view, &dense_labels());
    let (want, _, reference_rows) = plan(&s, true);
    let (got, _, rows) = plan(&s, false);
    assert_same_plan("dense labels", &got, &want);
    assert!(
        want.pairs.len() >= 24,
        "{} pairs of label and sheet",
        want.pairs.len()
    );
    assert!(
        rows > 0 && rows <= reference_rows,
        "the label-only visit made {rows} depth rows, visit_pixels {reference_rows}"
    );
}
