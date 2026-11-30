//! Every stream state the core's tests and the parity kit draw, at the size each is drawn at:
//! what the prepared frame's tests and the under-overlay example run over.

use super::{flat_view, three_d_view};
use arachne_core::stream::Stream;
use arachne_core::xf::*;

/// `(name, width, height, stream)` for every state: each frame of every class probe, the mesh
/// scenes, the instances scenes, a frame placing a camera-facing label among sheets, a sphere's
/// faces lit across by the soft light, a square filled with a linear gradient, a frame with
/// a record fixed in frame and an image (the overlay's), a frame refused whole, and the XF
/// samples' states (some of which drawing refuses).
pub fn every_state() -> Vec<(String, u32, u32, Stream)> {
    let mut out = Vec::new();
    for probe in arachne_core::probes::all() {
        let mut stream = Stream::new();
        for (i, delta) in probe.deltas.iter().enumerate() {
            stream.apply(delta).expect("a probe's delta applies");
            out.push((
                format!("probe-{}-{i}", probe.name),
                probe.width,
                probe.height,
                stream.clone(),
            ));
        }
    }
    let (w, h) = (480, 270);
    for (name, stream) in super::meshes::scenes(w, h) {
        out.push((format!("mesh-{name}"), w, h, stream));
    }
    for (name, stream) in super::instances::scenes() {
        out.push((format!("instances-{name}"), 480, 270, stream));
    }
    for placed in [true, false] {
        let mut stream = labelled();
        stream.set_label_placement(placed);
        out.push((format!("label-placed-{placed}"), 160, 90, stream));
    }
    out.push(("soft-sphere".into(), 192, 108, soft_sphere()));
    out.push(("gradient".into(), 64, 36, gradient()));
    out.push(("overlay".into(), 64, 36, overlaid()));
    out.push(("refused".into(), 16, 9, refused()));
    let mut stream = Stream::new();
    for (i, d) in super::sample_deltas().iter().enumerate() {
        if stream.apply(d).is_ok() {
            out.push((format!("sample-{i}"), 32, 18, stream.clone()));
        }
    }
    for (name, d) in [
        ("pre-projected", super::pre_projected_sample()),
        ("snapped", super::snapped_sample()),
        ("face-ends", super::face_ends_sample()),
    ] {
        let mut stream = Stream::new();
        if stream.apply(&d).is_ok() {
            out.push((format!("sample-{name}"), 32, 18, stream));
        }
    }
    out
}

/// A closed polygon through `corners` in CE's cubic layout.
fn polygon(corners: &[[f64; 3]]) -> Vec<[f64; 3]> {
    let mut out = Vec::new();
    for i in 0..corners.len() {
        let (a, b) = (corners[i], corners[(i + 1) % corners.len()]);
        let at = |t: f64| std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t);
        out.extend([a, at(1.0 / 3.0), at(2.0 / 3.0), b]);
    }
    out
}

/// A filled polygon in the world, drawn from the objects `source` names.
fn face(
    slot: u32,
    corners: &[[f64; 3]],
    rgba: [f64; 4],
    source: &[(u32, &str)],
) -> (Shape, Record) {
    let shape = Shape::new(ShapeData::Path {
        points: polygon(corners),
    });
    let mut r = Record::new(RecordKind::Path, slot, 100 + slot);
    r.geometry.shape_a = Some(shape.key());
    r.paint.fill = Paint::One(rgba);
    r.depth.space = Space::World;
    r.source = vec![
        source
            .iter()
            .map(|(token, class)| SourceNode {
                token: *token,
                class: (*class).into(),
            })
            .collect(),
    ];
    (shape, r)
}

/// A square sheet of a cube at height `z`, looked at from above.
fn sheet(slot: u32, z: f64, rgba: [f64; 4]) -> (Shape, Record) {
    let corners = [
        [-1.0, -1.0, z],
        [1.0, -1.0, z],
        [1.0, 1.0, z],
        [-1.0, 1.0, z],
    ];
    face(
        slot,
        &corners,
        rgba,
        &[
            (10 + slot, "arachne.mobject.geometry.polygram.Square"),
            (1, "arachne.mobject.three_d.three_dimensions.Cube"),
        ],
    )
}

/// A one-glyph label at the centre, between a translucent sheet above it and an opaque one below.
fn labelled() -> Stream {
    let mut view = three_d_view(160, 90);
    view.camera = Camera::ThreeD(ThreeDCamera {
        phi: 0.0,
        theta: -std::f64::consts::FRAC_PI_2,
        gamma: 0.0,
        focal_distance: 20.0,
        zoom: 1.0,
        exponential_projection: false,
        light_source: [-7.0, -9.0, 10.0],
        shading_factor: 0.2,
        should_apply_shading: false,
    });
    view.frame_center = [0.0; 3];
    view.mapping_centre = [0.0; 3];
    let glyph = [
        [-0.5, -0.3, 0.0],
        [0.5, -0.3, 0.0],
        [0.5, 0.3, 0.0],
        [-0.5, 0.3, 0.0],
    ];
    let (shape, mut label) = face(
        1,
        &glyph,
        [1.0; 4],
        &[
            (51, "arachne.mobject.svg.svg_mobject.VMobjectFromSVGPath"),
            (97, "arachne.mobject.text.tex_mobject.MathTex"),
        ],
    );
    label.depth.fixed_orientation_centre = Some([0.0; 3]);
    label.facing_group = 7;
    let items = [
        (shape, label),
        sheet(2, 1.0, [0.2, 0.3, 0.9, 0.5]),
        sheet(3, -1.0, [0.9, 0.3, 0.2, 1.0]),
    ];
    let d = arachne_core::probes::first_delta(view, &items, &[3, 1, 2]);
    let mut stream = Stream::new();
    stream.apply(&d).expect("the label's delta applies");
    stream
}

fn square(slot: u32, half: f64, rgba: [f64; 4]) -> (Shape, Record) {
    let shape = Shape::new(ShapeData::Path {
        points: super::square_points(half),
    });
    let mut r = Record::new(RecordKind::Path, slot, 100 + slot);
    r.geometry.shape_a = Some(shape.key());
    r.paint.fill = Paint::One(rgba);
    (shape, r)
}

/// A frame whose overlay holds a record fixed in frame, over a square the core draws.
fn overlaid() -> Stream {
    let (a, ra) = square(1, 2.0, [0.2, 0.6, 0.3, 1.0]);
    let (b, mut rb) = square(2, 1.0, [0.9, 0.1, 0.1, 0.8]);
    rb.depth.space = Space::Overlay;
    let d = arachne_core::probes::first_delta(three_d_view(64, 36), &[(a, ra), (b, rb)], &[1, 2]);
    let mut stream = Stream::new();
    stream.apply(&d).expect("the overlay's delta applies");
    stream
}

/// A frame drawing a record with a feature bit this build does not know: refused whole.
fn refused() -> Stream {
    let (a, mut ra) = square(1, 1.0, [1.0, 0.0, 0.0, 1.0]);
    ra.features = 1 << 40;
    let d =
        arachne_core::probes::first_delta(flat_view(16, 9, [0.0, 0.0, 0.0, 1.0]), &[(a, ra)], &[1]);
    let mut stream = Stream::new();
    stream.apply(&d).expect("the refused frame's delta applies");
    stream
}

/// CE's `Sphere` of 8 by 4 faces in the soft light, each face lit across by its corners' shares.
fn soft_sphere() -> Stream {
    let (nu, nv) = (8usize, 4usize);
    let step = |i: usize, n: usize, hi: f64| if i == n { hi } else { i as f64 * hi / n as f64 };
    let at = |u: f64, v: f64| {
        [
            libm::cos(u) * libm::sin(v),
            libm::sin(u) * libm::sin(v),
            -libm::cos(v),
        ]
    };
    let (tau, pi) = (std::f64::consts::TAU, std::f64::consts::PI);
    let (mut points, mut uv) = (Vec::new(), Vec::new());
    for i in 0..nu {
        for j in 0..nv {
            let (u0, u1) = (step(i, nu, tau), step(i + 1, nu, tau));
            let (v0, v1) = (step(j, nv, pi), step(j + 1, nv, pi));
            let c = [[u0, v0], [u1, v0], [u1, v1], [u0, v1], [u0, v0]];
            for w in c.windows(2) {
                let (a, b) = (w[0], w[1]);
                for t in [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0] {
                    points.push(at(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t));
                }
            }
            uv.push([i as u32, j as u32]);
        }
    }
    let mut view = three_d_view(192, 108);
    view.light = LightModel::SoftDiffuse {
        ambient: 0.35,
        wrap: 0.4,
    };
    let shape = Shape::new(ShapeData::Path { points });
    let fills = Stops::new(vec![[0.2, 0.5, 0.9, 1.0]; nu * nv]);
    let mut r = Record::new(RecordKind::FaceGroup, 1, 101);
    r.geometry.shape_a = Some(shape.key());
    r.depth.space = Space::World;
    r.depth.shade_in_3d = true;
    r.body = Body::FaceGroup(FaceGroup {
        uv,
        grid: [nu as u32, nv as u32],
        fill: fills.key(),
        stroke: None,
        face_ends: Vec::new(),
        face_widths: Vec::new(),
    });
    let mut d = Delta::new(Time { num: 0, den: 1 }, 0);
    d.view = Some(view);
    d.upload = vec![shape];
    d.upload_paints = vec![fills];
    d.set = vec![r];
    d.order = Some(
        (0..(nu * nv) as u32)
            .map(|part| OrderEntry {
                layer: Layer::Moving,
                slot: 1,
                part,
            })
            .collect(),
    );
    let mut stream = Stream::new();
    stream.apply(&d).expect("the sphere's delta applies");
    stream
}

/// A square filled with a linear gradient from red to blue across it.
fn gradient() -> Stream {
    let (a, mut ra) = square(1, 1.5, [1.0; 4]);
    ra.paint.fill = Paint::Two([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]]);
    ra.paint.gradient = Some([[-1.5, 0.0, 0.0], [1.5, 0.0, 0.0]]);
    let view = flat_view(64, 36, [0.0, 0.0, 0.0, 1.0]);
    let d = arachne_core::probes::first_delta(view, &[(a, ra)], &[1]);
    let mut stream = Stream::new();
    stream.apply(&d).expect("the gradient's delta applies");
    stream
}
