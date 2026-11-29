//! Lighting: CE's per-face model against values Arachne's own ThreeDCamera computed
//! (`tests/data/shading.txt`, written by `tests/data/gen_shading.py`), and the soft diffuse model,
//! which lights in linear light; and the stops a stream's drawer paints its shaded paths with,
//! read without drawing (`Stream::face_stops`).

mod common;

use arachne_core::shade::{
    SoftDiffuse, ce_face_stops, ce_face_stops_decided, ce_shaded_rgb, decided_normals,
};
use arachne_core::stream::Stream;
use arachne_core::xf::wire::{decode_delta, encode_delta};
use arachne_core::xf::*;

/// NumPy takes `** 3` and the norms from the platform and BLAS; the core multiplies and takes the
/// square root itself, so the last bits may differ.
const REL: f64 = 1e-12;

fn nums(tokens: &[&str]) -> Vec<f64> {
    tokens
        .iter()
        .map(|t| t.parse::<f64>().unwrap_or_else(|_| panic!("number: {t}")))
        .collect()
}

#[test]
fn ces_two_stops_match_arachnes_three_d_camera() {
    let text = include_str!("data/shading.txt");
    let mut faces = 0;
    for line in text.lines().filter(|l| l.starts_with("face ")) {
        let t: Vec<&str> = line.split_whitespace().collect();
        let n: usize = t[1].parse().unwrap();
        let points: Vec<[f64; 3]> = nums(&t[2..2 + 3 * n])
            .chunks(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect();
        let k: usize = t[2 + 3 * n].parse().unwrap();
        let at = 3 + 3 * n;
        let rgbas: Vec<[f64; 4]> = nums(&t[at..at + 4 * k])
            .chunks(4)
            .map(|c| [c[0], c[1], c[2], c[3]])
            .collect();
        let light = nums(&t[at + 4 * k..at + 4 * k + 3]);
        assert_eq!(t[at + 4 * k + 3], "->");
        let want = nums(&t[at + 4 * k + 4..]);
        assert_eq!(want.len(), 8, "{line}");
        let got = ce_face_stops(&points, &rgbas, [light[0], light[1], light[2]]);
        for (g, w) in got.iter().flatten().zip(&want) {
            let err = (g - w).abs() / w.abs().max(1.0);
            assert!(err <= REL, "face {faces}: got {got:?}, want {want:?}");
        }
        faces += 1;
    }
    assert!(faces >= 48, "{faces} faces");
}

#[test]
fn soft_diffuse_lights_in_linear_light() {
    let soft = SoftDiffuse {
        ambient: 0.2,
        wrap: 0.5,
    };
    let point = [0.0, 0.0, 0.0];
    let eye = [0.0, 0.0, 10.0];
    let up = [0.0, 0.0, 1.0];
    let base = [0.5, 0.25, 0.1];
    // Facing the light: full light.
    let lit = soft.lit(base, point, up, [0.0, 0.0, 100.0], eye);
    for k in 0..3 {
        assert!((lit[k] - base[k]).abs() < 1e-15);
    }
    // At the terminator the light wraps: (0 + wrap) / (1 + wrap) of the light past the ambient.
    let side = soft.lit(base, point, up, [100.0, 0.0, 0.0], eye);
    let share = 0.2 + 0.8 * (0.5 / 1.5);
    for k in 0..3 {
        assert!((side[k] - base[k] * share).abs() < 1e-15, "{side:?}");
    }
    // Facing away from the light: the ambient floor.
    let away = soft.lit(base, point, up, [0.0, 0.0, -100.0], eye);
    for k in 0..3 {
        assert!((away[k] - base[k] * 0.2).abs() < 1e-15, "{away:?}");
    }
    // A normal turned away from the eye is lit as the side the eye sees.
    let down = [0.0, 0.0, -1.0];
    assert_eq!(soft.lit(base, point, down, [0.0, 0.0, 100.0], eye), lit);
}

/// A grid the engine snaps geometry to: 2^-14, a frame 14.2 wide on 854 pixels.
const GRID: f64 = 1.0 / 16384.0;

fn snapped(points: &[[f64; 3]]) -> Vec<[f64; 3]> {
    points
        .iter()
        .map(|p| p.map(|v| (v / GRID).round_ties_even() * GRID + 0.0))
        .collect()
}

/// A helix as `ParametricFunction` lays it (cubics through samples `step` apart, handles a third
/// of the way along the chord's tangent), around `turns` turns.
fn helix(step: f64, samples: usize) -> Vec<[f64; 3]> {
    let at = |u: f64| [1.2 * libm::cos(u), 1.2 * libm::sin(u), 0.05 * u];
    let tangent = |u: f64| [-1.2 * libm::sin(u), 1.2 * libm::cos(u), 0.05];
    let mut out = Vec::new();
    for i in 0..samples {
        let (u0, u1) = (-3.0 + step * i as f64, -3.0 + step * (i + 1) as f64);
        let (a, b, ta, tb) = (at(u0), at(u1), tangent(u0), tangent(u1));
        out.push(a);
        out.push(std::array::from_fn(|k| a[k] + ta[k] * step / 3.0));
        out.push(std::array::from_fn(|k| b[k] - tb[k] * step / 3.0));
        out.push(b);
    }
    out
}

const LIGHT: [f64; 3] = [-7.0, -9.0, 10.0];
const RED: [[f64; 4]; 1] = [[0.8, 0.2, 0.15, 1.0]];

/// A smooth curve's lit corners, decided on its points as made, light its snapped points as its
/// points as made are lit: CE's normal at a corner of a curve sampled finely is the cross product
/// of two nearly opposite chords, which the snap turns by tens of degrees.
#[test]
fn a_smooth_curve_is_lit_by_the_normals_of_its_points_as_made() {
    let raw = helix(0.01, 400);
    let drawn = snapped(&raw);
    let decided = decided_normals(&raw, GRID);
    assert!(decided.iter().all(|n| *n != [0.0; 3]), "{decided:?}");
    let want = ce_face_stops(&raw, &RED, LIGHT);
    let got = ce_face_stops_decided(&drawn, &RED, LIGHT, decided);
    let unguided = ce_face_stops(&drawn, &RED, LIGHT);
    let off = |a: &[[f64; 4]; 2]| {
        a.iter()
            .flatten()
            .zip(want.iter().flatten())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f64::max)
    };
    // The light's direction moves with the snapped corner only.
    assert!(off(&got) < 1e-5, "decided: {got:?} against {want:?}");
    assert!(
        off(&unguided) > 0.05,
        "the snap no longer moves it: {unguided:?}"
    );
}

/// A sphere's pole face as `Surface` lays it: two corners at the pole, `cos(pi / 2)` apart (about
/// 1e-16), and two on the next latitude.
fn pole_face() -> Vec<[f64; 3]> {
    let point = |u: f64, v: f64| {
        [
            1.5 * libm::cos(u) * libm::cos(v),
            1.5 * libm::cos(u) * libm::sin(v),
            1.5 * libm::sin(u),
        ]
    };
    let (top, below) = (
        std::f64::consts::FRAC_PI_2,
        std::f64::consts::FRAC_PI_2 - 0.21,
    );
    let corners = [
        point(below, 0.0),
        point(top, 0.0),
        point(top, 0.2),
        point(below, 0.2),
    ];
    let mut out = Vec::new();
    for i in 0..4 {
        let (a, b) = (corners[i], corners[(i + 1) % 4]);
        let at = |t: f64| -> [f64; 3] { std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t) };
        out.extend([a, at(1.0 / 3.0), at(2.0 / 3.0), b]);
    }
    out
}

/// At a corner whose neighbour lies a float's noise off it, CE's normal is the noise's direction:
/// the corner is decided degenerate (the zero vector) and lit by the face's Newell normal over
/// the points drawn, oriented as CE's corner normal on the face's other corners.
#[test]
fn a_corner_a_floats_noise_from_its_neighbour_is_lit_by_the_faces_normal() {
    let raw = pole_face();
    let drawn = snapped(&raw);
    let decided = decided_normals(&raw, GRID);
    let end = (raw.len() - 1) / 6 * 3;
    // Corner 0 is on the latitude below; the end corner (point 6, a handle of the edge along the
    // pole) is within the noise of the pole's other corner.
    assert_ne!(decided[0], [0.0; 3], "{decided:?}");
    assert_eq!(decided[1], [0.0; 3], "point {end}: {decided:?}");
    let got = ce_face_stops_decided(&drawn, &RED, LIGHT, decided);
    // The face's normal: Newell's over the drawn points, normalised; it points the way CE's
    // normal at the well-found corner does.
    let mut n = [0.0f64; 3];
    for i in 0..drawn.len() {
        let (a, b) = (drawn[i], drawn[(i + 1) % drawn.len()]);
        n[0] += (a[1] - b[1]) * (a[2] + b[2]);
        n[1] += (a[2] - b[2]) * (a[0] + b[0]);
        n[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    let n = n.map(|v| v / len);
    assert!(n[0] * decided[0][0] + n[1] * decided[0][1] + n[2] * decided[0][2] > 0.9);
    let rgb = ce_shaded_rgb([0.8, 0.2, 0.15], drawn[end], n, LIGHT);
    for k in 0..3 {
        assert!(
            (got[1][k] - rgb[k]).abs() < 1e-12,
            "{got:?} against {rgb:?}"
        );
    }
    // Not snapped (grid 0): never degenerate.
    assert!(decided_normals(&raw, 0.0).iter().all(|n| *n != [0.0; 3]));
}

/// A pole whose points coincide exactly lies on the same side of the boundary as one whose
/// points a float's noise keeps apart: both corners are degenerate and lit by the face's normal,
/// so a pole lights the same whichever way the machine that made it rounded.
#[test]
fn a_pole_of_coincident_points_is_lit_as_one_a_floats_noise_apart() {
    let noise = pole_face();
    let mut exact = noise.clone();
    for p in &mut exact {
        if p[2] > 1.49 {
            *p = [0.0, 0.0, 1.5];
        }
    }
    assert_ne!(exact, noise);
    let (drawn, drawn_exact) = (snapped(&noise), snapped(&exact));
    assert_eq!(drawn, drawn_exact, "the snap takes both to one pole");
    // The end corner is the pole's; corner 0, on the latitude below, is found from chords that
    // reach the pole, so it moves by the noise alone.
    let (decided, decided_exact) = (decided_normals(&noise, GRID), decided_normals(&exact, GRID));
    assert_eq!(decided[1], [0.0; 3], "{decided:?}");
    assert_eq!(decided_exact[1], [0.0; 3], "{decided_exact:?}");
    let lit = ce_face_stops_decided(&drawn, &RED, LIGHT, decided);
    let lit_exact = ce_face_stops_decided(&drawn_exact, &RED, LIGHT, decided_exact);
    for (a, b) in lit.iter().flatten().zip(lit_exact.iter().flatten()) {
        assert!((a - b).abs() < 1e-12, "{lit:?} against {lit_exact:?}");
    }
}

const STROKE: [[f64; 4]; 2] = [[0.1, 0.2, 0.3, 1.0], [0.4, 0.5, 0.6, 0.8]];
const OPACITY: f64 = 0.5;

/// The test's 3D view (lit from `LIGHT`), shading or not.
fn shading_view(shading: bool) -> View {
    let mut view = common::three_d_view(64, 36);
    let Camera::ThreeD(c) = &mut view.camera else {
        unreachable!()
    };
    assert_eq!(c.light_source, LIGHT);
    c.should_apply_shading = shading;
    view
}

/// A shaded path of `points` in world space: a one-row fill, a two-row stroke, group opacity
/// `OPACITY`, no background stroke, carrying `normals` when given.
fn shaded_path(points: &[[f64; 3]], normals: Option<[[f64; 3]; 2]>) -> (Shape, Record) {
    let shape = Shape::new(ShapeData::Path {
        points: points.to_vec(),
    });
    let mut r = Record::new(RecordKind::Path, 1, 101);
    r.geometry.shape_a = Some(shape.key());
    r.depth.space = Space::World;
    r.depth.shade_in_3d = true;
    r.paint.fill = Paint::One(RED[0]);
    r.paint.stroke = Paint::Two(STROKE);
    r.paint.stroke_width = 2.0;
    r.opacity = OPACITY;
    r.normals = normals.map(|n| n.to_vec());
    (shape, r)
}

/// A stream holding `view` and `record`, every part of it in the order.
fn stream_with(view: View, shapes: Vec<Shape>, paints: Vec<Stops>, record: Record) -> Stream {
    let mut s = Stream::new();
    s.apply(&delta_with(view, shapes, paints, record))
        .expect("a valid scene");
    s
}

/// The delta [`stream_with`] applies.
fn delta_with(view: View, shapes: Vec<Shape>, paints: Vec<Stops>, record: Record) -> Delta {
    let parts = match &record.body {
        Body::FaceGroup(f) => f.uv.len() as u32,
        _ => 1,
    };
    let mut d = Delta::new(Time { num: 0, den: 1 }, 0);
    d.view = Some(view);
    d.upload = shapes;
    d.upload_paints = paints;
    d.order = Some(
        (0..parts)
            .map(|part| OrderEntry {
                layer: Layer::Moving,
                slot: record.slot,
                part,
            })
            .collect(),
    );
    d.set = vec![record];
    d
}

fn with_opacity(stops: [[f64; 4]; 2]) -> [[f64; 4]; 2] {
    stops.map(|c| [c[0], c[1], c[2], c[3] * OPACITY])
}

/// A face's Newell normal over its points, normalised.
fn newell_unit(points: &[[f64; 3]]) -> [f64; 3] {
    let mut n = [0.0f64; 3];
    for i in 0..points.len() {
        let (a, b) = (points[i], points[(i + 1) % points.len()]);
        n[0] += (a[1] - b[1]) * (a[2] + b[2]);
        n[1] += (a[2] - b[2]) * (a[0] + b[0]);
        n[2] += (a[0] - b[0]) * (a[1] + b[1]);
    }
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    n.map(|v| v / len)
}

/// Each layer's two stops are the ones its writer's normals light it by (`ce_face_stops_decided`
/// on the points drawn), the record's opacity applied; a layer without paint has none. The pole
/// face's end corner is decided degenerate, so it is lit by the face's Newell normal, the corner
/// `newell_corners` names.
#[test]
fn a_shaded_paths_stops_are_its_decided_stops_with_its_opacity() {
    let raw = pole_face();
    let drawn = snapped(&raw);
    let decided = decided_normals(&raw, GRID);
    let (shape, record) = shaded_path(&drawn, Some(decided));
    let s = stream_with(shading_view(true), vec![shape], Vec::new(), record);
    let found = s.face_stops(&[1, 2]).unwrap();
    let fill = with_opacity(ce_face_stops_decided(&drawn, &RED, LIGHT, decided));
    let stroke = with_opacity(ce_face_stops_decided(&drawn, &STROKE, LIGHT, decided));
    assert_eq!(found.len(), 1, "{found:?}");
    assert_eq!(found[&1], vec![Some([None, Some(fill), Some(stroke)])]);

    // The Newell corner: the end stop is lit by the face's normal, not by CE's at that corner.
    assert_eq!(s.newell_corners(&[1]).unwrap()[&1], vec![[false, true]]);
    let end = (drawn.len() - 1) / 6 * 3;
    let newell = ce_shaded_rgb([0.8, 0.2, 0.15], drawn[end], newell_unit(&drawn), LIGHT);
    for k in 0..3 {
        assert!(
            (fill[1][k] - newell[k]).abs() < 1e-12,
            "{fill:?} against {newell:?}"
        );
    }
    let ce = ce_face_stops(&drawn, &RED, LIGHT);
    assert!(
        (ce[1][0] - fill[1][0]).abs() > 1e-3,
        "{ce:?} against {fill:?}"
    );
    // The start corner is lit by its normal as decided.
    let start = ce_shaded_rgb([0.8, 0.2, 0.15], drawn[0], decided[0], LIGHT);
    assert_eq!(fill[0][..3], start, "its decided normal");
}

/// Without its writer's normals a path is lit by CE's normals at its points as drawn.
#[test]
fn a_path_without_normals_is_lit_by_ces_normals_at_its_points() {
    let drawn = snapped(&helix(0.01, 40));
    let (shape, record) = shaded_path(&drawn, None);
    let s = stream_with(shading_view(true), vec![shape], Vec::new(), record);
    let fill = with_opacity(ce_face_stops(&drawn, &RED, LIGHT));
    let stroke = with_opacity(ce_face_stops(&drawn, &STROKE, LIGHT));
    assert_eq!(
        s.face_stops(&[1]).unwrap()[&1],
        vec![Some([None, Some(fill), Some(stroke)])]
    );
}

/// A face group's faces, in its order of `planes`, each lit with its own row.
#[test]
fn a_face_groups_faces_have_their_own_stops_in_order() {
    let left = common::square_points(0.5);
    let right: Vec<[f64; 3]> = left.iter().map(|p| [p[0] + 1.0, p[1], 0.3]).collect();
    let shape = Shape::new(ShapeData::Path {
        points: [left.clone(), right.clone()].concat(),
    });
    let fills = Stops::new(vec![[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.75]]);
    let mut r = Record::new(RecordKind::FaceGroup, 1, 101);
    r.geometry.shape_a = Some(shape.key());
    r.depth.space = Space::World;
    r.depth.shade_in_3d = true;
    r.body = Body::FaceGroup(FaceGroup {
        uv: vec![[0, 0], [1, 0]],
        grid: [2, 1],
        fill: fills.key(),
        stroke: None,
        face_ends: Vec::new(),
        face_widths: Vec::new(),
    });
    let s = stream_with(shading_view(true), vec![shape], vec![fills.clone()], r);
    let want: Vec<_> = [(&left, 0), (&right, 1)]
        .into_iter()
        .map(|(face, row)| {
            let stops = ce_face_stops(face, &fills.rows()[row..row + 1], LIGHT);
            Some([None, Some(stops), None])
        })
        .collect();
    assert_eq!(s.face_stops(&[1]).unwrap()[&1], want);
}

/// A path CE's lighting does not shade has no stops: not `shade_in_3d`, a camera that does not
/// shade, a flat camera, or a pre-projected path (its own camera lit it).
#[test]
fn an_unshaded_or_pre_projected_path_has_no_entry() {
    let drawn = snapped(&pole_face());
    let (shape, r) = shaded_path(&drawn, None);
    let mut plain = r.clone();
    plain.depth.shade_in_3d = false;
    let unshaded = stream_with(shading_view(true), vec![shape.clone()], Vec::new(), plain);
    assert!(unshaded.face_stops(&[1]).unwrap().is_empty());
    let off = stream_with(
        shading_view(false),
        vec![shape.clone()],
        Vec::new(),
        r.clone(),
    );
    assert!(off.face_stops(&[1]).unwrap().is_empty());
    let flat = common::flat_view(64, 36, [0.0, 0.0, 0.0, 1.0]);
    let flat = stream_with(flat, vec![shape.clone()], Vec::new(), r.clone());
    assert!(flat.face_stops(&[1]).unwrap().is_empty());

    let placed = Shape::new(ShapeData::Path {
        points: drawn
            .iter()
            .map(|p| [p[0] * 0.5, p[1] * 0.5, 0.0])
            .collect(),
    });
    let mut produced = r;
    produced.features = FEATURE_PRE_PROJECTED;
    produced.pre_projected = Some(PreProjected {
        points: placed.key(),
        gradient: None,
        fill: Paint::One(RED[0]),
        stroke: Paint::None,
        background_stroke: Paint::None,
    });
    let pre = stream_with(
        shading_view(true),
        vec![shape, placed],
        Vec::new(),
        produced,
    );
    assert!(pre.face_stops(&[1]).unwrap().is_empty());
    // A slot the stream holds no record for has none either.
    assert!(pre.face_stops(&[7]).unwrap().is_empty());
}

// A path's lit corner whose chord is exactly zero: CE's own normal there, carried by the writer.

type V3 = [f64; 3];

/// A straight cubic from `a` to `b` as `Text` closes a contour (`add_line_to`): its handles a
/// third and two thirds of the way.
fn line(a: V3, b: V3) -> [V3; 4] {
    [
        a,
        std::array::from_fn(|k| (a[k] + a[k] + b[k]) / 3.0),
        std::array::from_fn(|k| (a[k] + b[k] + b[k]) / 3.0),
        b,
    ]
}

/// A contour of straight cubics through `corners`, back to the first, then the cubic of no length
/// `Text` closes each contour with.
fn contour(corners: &[V3]) -> Vec<V3> {
    let mut out = Vec::new();
    for (i, a) in corners.iter().enumerate() {
        out.extend(line(*a, corners[(i + 1) % corners.len()]));
    }
    out.extend(line(corners[0], corners[0]));
    out
}

/// A glyph of one contour, wound clockwise in the xy-plane (its Newell normal faces away from
/// the light): an `l` with a slanted first edge. Its first corner's chord three back is exactly
/// zero (the closing cubic).
fn glyph_one_contour() -> Vec<V3> {
    contour(&[
        [0.0, 0.0, 0.0],
        [0.25, 2.0, 0.0],
        [0.75, 2.0, 0.0],
        [0.5, 0.0, 0.0],
    ])
}

/// A glyph of two contours: a clockwise triangle and a counter-clockwise lens inside it, each
/// closed as `Text` closes it. With 28 points its end corner is point 12, the start of the
/// triangle's closing cubic: the chord three on is exactly zero.
fn glyph_two_contours() -> Vec<V3> {
    let (b0, b1) = ([0.4, 0.7, 0.0], [0.4, 1.3, 0.0]);
    let mut out = contour(&[[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1.5, 1.0, 0.0]]);
    out.extend([b0, [0.8, 0.8, 0.0], [0.8, 1.2, 0.0], b1]);
    out.extend([b1, [0.3, 1.2, 0.0], [0.3, 0.8, 0.0], b0]);
    out.extend(line(b0, b0));
    out
}

/// `points` stood up as text placed in space is: turned a quarter about the x-axis (y to z).
fn stood(points: &[V3]) -> Vec<V3> {
    points.iter().map(|p| [p[0], -p[2], p[1]]).collect()
}

/// CE 0.20.1's `Polygon((0,0,0), (0,1,0), (1,1,0.5), (1,0,0.5), (0,0,0))`: a tilted quad given its
/// first vertex again, so its last cubic has no length. Its points as CE makes them.
fn polygon_repeating_its_first_vertex() -> Vec<V3> {
    let third = 0.3333333333333333;
    let two_thirds = 0.6666666666666666;
    vec![
        [0.0, 0.0, 0.0],
        [0.0, third, 0.0],
        [0.0, two_thirds, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [third, 1.0, 0.16666666666666666],
        [two_thirds, 1.0, third],
        [1.0, 1.0, 0.5],
        [1.0, 1.0, 0.5],
        [1.0, 0.6666666666666667, 0.5],
        [1.0, 0.33333333333333337, 0.5],
        [1.0, 0.0, 0.5],
        [1.0, 0.0, 0.5],
        [0.6666666666666667, 0.0, 0.33333333333333337],
        [0.33333333333333337, 0.0, 0.16666666666666669],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ]
}

/// CE 0.20.1's colours at the two lit corners of each case, `RED`'s colour lit from `LIGHT`:
/// `get_shaded_rgb(RED, points[i], get_3d_vmob_unit_normal(m, i), LIGHT)` for `i` its start and
/// end corner, computed by CE 0.20.1 itself on the points above.
const CE_ONE_CONTOUR: [V3; 2] = [
    [0.9433435811729972, 0.3433435811729972, 0.2933435811729972],
    [0.7422293942398298, 0.14222939423982975, 0.09222939423982973],
];
const CE_ONE_CONTOUR_STOOD: [V3; 2] = [
    [0.8786393693438829, 0.27863936934388284, 0.2286393693438828],
    [0.7421442408490706, 0.14214424084907057, 0.09214424084907055],
];
const CE_TWO_CONTOURS: [V3; 2] = [
    [0.7283282094135015, 0.12832820941350143, 0.07832820941350141],
    [0.9433435811729972, 0.3433435811729972, 0.2933435811729972],
];
const CE_TWO_CONTOURS_STOOD: [V3; 2] = [
    [0.7477512646624426, 0.14775126466244254, 0.09775126466244252],
    [1.0605081119416815, 0.46050811194168145, 0.41050811194168146],
];
const CE_POLYGON: [V3; 2] = [
    [0.9433435811729972, 0.3433435811729972, 0.2933435811729972],
    [0.687097932268335, 0.08709793226833495, 0.03709793226833494],
];

/// The normals the stream decides for a shaded path of `points` in CE's light (what its writer
/// carries), and the fill's two stops the drawer paints it with when they are carried.
fn carried(points: &[V3]) -> (Vec<V3>, [[f64; 4]; 2]) {
    let (shape, record) = shaded_path(points, None);
    let s = stream_with(shading_view(true), vec![shape], Vec::new(), record);
    let normals = s.normals(&[1], GRID).unwrap()[&1].clone();
    assert_eq!(normals.len(), 2, "{normals:?}");
    let (shape, record) = shaded_path(points, Some([normals[0], normals[1]]));
    let s = stream_with(shading_view(true), vec![shape], Vec::new(), record);
    let found = s.face_stops(&[1]).unwrap()[&1].clone();
    let [Some([_, Some(fill), _])] = found.as_slice() else {
        panic!("{found:?}")
    };
    (normals, *fill)
}

/// A shaded glyph of one contour or two, flat or stood up in space, and a polygon given its first
/// vertex again, are drawn with CE 0.20.1's colours at both lit corners: where a chord is exactly
/// zero (`Text`'s closing cubic, the repeated vertex) the writer carries CE's own normal there,
/// the other chord turned toward +z, not the zero vector the face's Newell normal would light.
#[test]
fn a_paths_corner_whose_chord_is_exactly_zero_is_lit_as_ce_lights_it() {
    let cases: [(&str, Vec<V3>, [V3; 2]); 5] = [
        ("one contour", glyph_one_contour(), CE_ONE_CONTOUR),
        (
            "one contour, stood",
            stood(&glyph_one_contour()),
            CE_ONE_CONTOUR_STOOD,
        ),
        ("two contours", glyph_two_contours(), CE_TWO_CONTOURS),
        (
            "two contours, stood",
            stood(&glyph_two_contours()),
            CE_TWO_CONTOURS_STOOD,
        ),
        ("polygon", polygon_repeating_its_first_vertex(), CE_POLYGON),
    ];
    for (name, points, want) in cases {
        let (normals, fill) = carried(&points);
        assert!(
            normals.iter().all(|n| *n != [0.0; 3]),
            "{name}: {normals:?}"
        );
        for (k, corner) in want.iter().enumerate() {
            assert_eq!(fill[k][3], OPACITY, "{name}");
            for c in 0..3 {
                let err = (fill[k][c] - corner[c]).abs();
                assert!(
                    err <= REL,
                    "{name}, corner {k}: {fill:?} against CE's {want:?}"
                );
            }
        }
    }
}

/// The exactly-zero chord is CE's, not the snap's: a corner a float's noise off its neighbour (a
/// sphere's pole drawn as a path) keeps the degenerate rule and its face's light, as does a corner
/// whose two chords are both zero.
#[test]
fn a_corner_only_a_floats_noise_or_nothing_from_both_neighbours_keeps_the_faces_light() {
    let (normals, _) = carried(&pole_face());
    assert_eq!(normals, decided_normals(&pole_face(), GRID).to_vec());
    assert_eq!(normals[1], [0.0; 3]);
    // A cubic of no length, then a contour from and back to its point: corner 0's chords, three
    // on and three back, are both exactly zero (CE's `DOWN`).
    let p = [0.5, 0.5, 0.0];
    let both = [
        line(p, p).to_vec(),
        contour(&[p, [1.5, 0.5, 0.0], [0.5, 1.5, 0.0]]),
    ]
    .concat();
    let (normals, _) = carried(&both);
    assert_eq!(normals[0], [0.0; 3]);
    assert_eq!(normals, decided_normals(&both, GRID).to_vec());
}

/// A cone's apex face, laid as `Surface` lays it: its two apex corners exactly one point.
fn apex_faces(nu: usize) -> Vec<V3> {
    let apex = [0.0, 0.0, 1.6];
    let base = |i: usize| {
        let u = std::f64::consts::TAU * i as f64 / nu as f64;
        [0.8 * libm::cos(u), 0.8 * libm::sin(u), 0.0]
    };
    let mut out = Vec::new();
    for i in 0..nu {
        let corners = [apex, apex, base(i + 1), base(i)];
        for (k, a) in corners.iter().enumerate() {
            out.extend(line(*a, corners[(k + 1) % 4]));
        }
    }
    out
}

/// A face group's faces keep the degenerate rule where a chord is exactly zero: a cone's apex
/// and a sphere's pole are lit by the face's own normal, never CE's star of chord-turned normals.
#[test]
fn a_face_groups_apex_keeps_the_faces_light() {
    let nu = 8;
    let points = apex_faces(nu);
    let shape = Shape::new(ShapeData::Path {
        points: points.clone(),
    });
    let fills = Stops::new(vec![[1.0, 0.5, 0.0, 1.0]; nu]);
    let mut r = Record::new(RecordKind::FaceGroup, 1, 101);
    r.geometry.shape_a = Some(shape.key());
    r.depth.space = Space::World;
    r.depth.shade_in_3d = true;
    r.body = Body::FaceGroup(FaceGroup {
        uv: (0..nu as u32).map(|i| [i, 0]).collect(),
        grid: [nu as u32, 1],
        fill: fills.key(),
        stroke: None,
        face_ends: Vec::new(),
        face_widths: Vec::new(),
    });
    let s = stream_with(shading_view(true), vec![shape], vec![fills], r);
    let normals = s.normals(&[1], GRID).unwrap()[&1].clone();
    let want: Vec<V3> = points
        .chunks(16)
        .flat_map(|face| decided_normals(face, GRID))
        .collect();
    assert_eq!(normals, want);
    // Corner 0 of every face is at the apex, its chord three on exactly zero: kept degenerate.
    assert!(
        normals.iter().step_by(2).all(|n| *n == [0.0; 3]),
        "{normals:?}"
    );
}

/// A stream with no shaded path whose lit-corner chord is exactly zero is written as before:
/// the same normals, the same bytes, the same minor (XF 1.2, which first carried `normals`).
#[test]
fn a_stream_without_an_exactly_zero_chord_is_written_as_before() {
    let paths = [
        helix(0.01, 40),
        pole_face(),
        common::square_points(0.5),
        snapped(&helix(0.01, 400)),
    ];
    for points in paths {
        let (shape, record) = shaded_path(&points, None);
        let s = stream_with(shading_view(true), vec![shape], Vec::new(), record);
        let normals = s.normals(&[1], GRID).unwrap()[&1].clone();
        let before = decided_normals(&points, GRID);
        assert_eq!(normals, before.to_vec());
        let written = |n: [V3; 2]| {
            let (shape, record) = shaded_path(&points, Some(n));
            encode_delta(&delta_with(
                shading_view(true),
                vec![shape],
                Vec::new(),
                record,
            ))
        };
        let bytes = written([normals[0], normals[1]]);
        assert_eq!(bytes, written(before));
        assert_eq!(decode_delta(&bytes).unwrap().version, (1, 2));
    }
}

/// A shaded glyph's record carries CE's normal in the field it always had: the same minor and the
/// same length as with the zero vector there, only the value differs.
#[test]
fn a_shaded_glyph_carries_ces_normal_in_the_existing_field() {
    let points = glyph_one_contour();
    let (normals, _) = carried(&points);
    let before = decided_normals(&points, GRID);
    assert_eq!(
        before[0], [0.0; 3],
        "the closing cubic's corner, decided degenerate before"
    );
    assert_eq!(
        normals[0],
        [0.0, 0.0, 1.0],
        "CE's: the long chord turned toward +z"
    );
    assert_eq!(normals[1], before[1]);
    let written = |n: [V3; 2]| {
        let (shape, record) = shaded_path(&points, Some(n));
        encode_delta(&delta_with(
            shading_view(true),
            vec![shape],
            Vec::new(),
            record,
        ))
    };
    let (now, then) = (written([normals[0], normals[1]]), written(before));
    assert_eq!(decode_delta(&now).unwrap().version, (1, 2));
    assert_eq!(decode_delta(&then).unwrap().version, (1, 2));
    assert_eq!(now.len(), then.len());
    assert_ne!(now, then);
}
