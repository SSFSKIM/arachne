//! Engine-authored XF content shared by the tests and the cross-build identity example.
#![allow(dead_code)]

pub mod instances;
pub mod meshes;
pub mod resolve;
pub mod streams;

use arachne_core::xf::*;

pub fn flat_view(width: u32, height: u32, background: [f64; 4]) -> View {
    View {
        pixel_width: width,
        pixel_height: height,
        frame_width: 14.222222222222221,
        frame_height: 8.0,
        frame_center: [0.0; 3],
        mapping_centre: [0.0; 3],
        background: Background::Color(background),
        camera: Camera::Flat,
        cairo_line_width_multiple: 0.01,
        use_z_index: true,
        light: LightModel::Ce,
        input_grid: 0.0,
    }
}

pub fn three_d_view(width: u32, height: u32) -> View {
    View {
        camera: Camera::ThreeD(ThreeDCamera {
            phi: 1.2217304763960306,
            theta: -std::f64::consts::FRAC_PI_4,
            gamma: 0.1,
            focal_distance: 20.0,
            zoom: 1.0,
            exponential_projection: false,
            light_source: [-7.0, -9.0, 10.0],
            shading_factor: 0.2,
            should_apply_shading: true,
        }),
        frame_center: [0.5, -0.25, 0.0],
        // A camera whose centre never moved: CE's context froze the same centre.
        mapping_centre: [0.5, -0.25, 0.0],
        ..flat_view(width, height, [0.0, 0.0, 0.0, 1.0])
    }
}

fn place(dx: f64, dy: f64, dz: f64) -> Affine {
    [
        [1.0, 0.0, 0.0, dx],
        [0.0, 1.0, 0.0, dy],
        [0.0, 0.0, 1.0, dz],
    ]
}

/// Encoded XF with the first occurrence of key `from` replaced by `to`: a stated key that is not
/// its content's, which only the binary form can carry.
pub fn restate_key(bytes: &mut [u8], from: Key, to: Key) {
    let at = bytes
        .windows(16)
        .position(|w| w == from.0)
        .expect("the key is in the bytes");
    bytes[at..at + 16].copy_from_slice(&to.0);
}

/// A square in CE's cubic layout.
pub fn square_points(half: f64) -> Vec<[f64; 3]> {
    let c = [
        [-half, -half, 0.0],
        [half, -half, 0.0],
        [half, half, 0.0],
        [-half, half, 0.0],
    ];
    let mut points = Vec::new();
    for i in 0..4 {
        let a = c[i];
        let b = c[(i + 1) % 4];
        let lerp = |t: f64| {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ]
        };
        points.extend([a, lerp(1.0 / 3.0), lerp(2.0 / 3.0), b]);
    }
    points
}

/// Three deltas that between them give every field XF 1 has a value distinct from its neighbours',
/// use every enum code, and take both branches of every optional field and flag: the first sets
/// everything, the second changes the view and removes and releases, the third re-sets a face group
/// without strokes and leaves the view and the order as they are.
pub fn sample_deltas() -> Vec<Delta> {
    let square = Shape::new(ShapeData::Path {
        points: square_points(1.0),
    });
    let wide = Shape::new(ShapeData::Path {
        points: square_points(2.0),
    });
    let tri = Shape::new(ShapeData::Mesh {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.5], [0.0, 1.0, -0.5]],
        triangles: vec![[0, 1, 2]],
        normals: Some(vec![[0.0, 0.0, 1.0], [0.0, 0.6, 0.8], [0.6, 0.0, 0.8]]),
    });
    let bare = Shape::new(ShapeData::Mesh {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        triangles: vec![[0, 2, 1]],
        normals: None,
    });
    let picture = Shape::new(ShapeData::Image {
        width: 2,
        height: 1,
        rgba: vec![255, 0, 0, 255, 0, 0, 255, 128],
    });
    let volume = Shape::new(ShapeData::Reserved {
        code: ShapeKind::Volume as u8,
        payload: vec![1, 2, 3],
    });
    let field = Shape::new(ShapeData::Reserved {
        code: ShapeKind::Field as u8,
        payload: vec![4, 5, 6, 7],
    });
    let gradient = Stops::new(vec![
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 0.5],
    ]);
    let per_face = Stops::new(vec![[0.2, 0.4, 0.6, 1.0], [0.6, 0.4, 0.2, 0.75]]);
    let face_strokes = Stops::new(vec![[0.1, 0.0, 0.3, 1.0], [0.0, 0.9, 0.7, 0.5]]);
    let per_point = Stops::new(vec![[1.0, 1.0, 1.0, 1.0]; 3]);
    let instance_strokes = Stops::new(vec![
        [0.9, 0.1, 0.1, 1.0],
        [0.1, 0.9, 0.1, 1.0],
        [0.1, 0.1, 0.9, 1.0],
    ]);

    let mut path = Record::new(RecordKind::Path, 1, 101);
    path.features = FEATURE_BACKGROUND_IMAGE;
    path.fill_image = Some(picture.key());
    path.geometry = Geometry {
        shape_a: Some(square.key()),
        place_a: place(0.5, 0.0, 0.0),
        blend: Some(Blend {
            shape_b: wide.key(),
            place_b: place(-0.5, 0.25, 0.0),
            t: 0.375,
        }),
        reveal: Some((0.125, 0.875)),
    };
    path.paint = PaintBlock {
        fill: Paint::One([0.98, 0.5, 0.25, 0.5]),
        stroke: Paint::Two([[1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 1.0]]),
        background_stroke: Paint::Table(gradient.key()),
        stroke_width: 4.0,
        background_stroke_width: 1.5,
        gradient: Some([[-1.0, -1.0, 0.0], [1.0, 1.0, 0.0]]),
        joint: Joint::Round,
        cap: Cap::Square,
        paint_b: Some(PaintB {
            fill: Paint::One([0.0, 0.0, 1.0, 1.0]),
            stroke: Paint::None,
            background_stroke: Paint::Table(gradient.key()),
            stroke_width: 2.0,
            background_stroke_width: 1.0,
        }),
        mix: 0.25,
    };
    path.dash = Some(Dash {
        period: 0.5,
        duty: 0.25,
        phase: 0.1,
    });
    path.depth = Depth {
        space: Space::World,
        z_index: -1.5,
        sort_point: [0.25, -0.5, 1.0],
        shade_in_3d: true,
        fixed_orientation_centre: Some([1.0, 2.0, 3.0]),
    };
    path.clip = Some((wide.key(), place(0.0, 0.0, 0.0)));
    path.opacity = 0.5;
    path.layer = 3;

    let mut faces = Record::new(RecordKind::FaceGroup, 2, 102);
    faces.geometry.shape_a = Some(wide.key());
    faces.paint.stroke_width = 0.5;
    faces.paint.joint = Joint::Bevel;
    faces.paint.cap = Cap::Round;
    faces.body = Body::FaceGroup(FaceGroup {
        uv: vec![[0, 0], [1, 0]],
        grid: [2, 1],
        fill: per_face.key(),
        stroke: Some(face_strokes.key()),
        face_ends: Vec::new(),
        face_widths: Vec::new(),
    });

    let cloud_shape = Shape::new(ShapeData::Path {
        points: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    });
    let mut cloud = Record::new(RecordKind::Points, 3, 103);
    cloud.geometry.shape_a = Some(cloud_shape.key());
    cloud.geometry.reveal = Some((0.25, 0.75));
    cloud.body = Body::Points(Points {
        colors: per_point.key(),
        radius: 2.0,
    });

    let mut image = Record::new(RecordKind::Image, 4, 104);
    image.geometry.shape_a = Some(picture.key());
    image.depth.space = Space::Overlay;
    image.body = Body::Image(ImageSource::Picture {
        corners: [
            [-1.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, -1.0, 0.0],
            [1.125, -1.25, 0.125],
        ],
        resampling: 3,
        opacity: 0.75,
    });

    let mut display = Record::new(RecordKind::Image, 5, 105);
    display.body = Body::Image(ImageSource::SubFrame {
        rank: 2,
        corners: [
            [-2.0, 1.0, 0.25],
            [2.0, 1.0, 0.5],
            [-2.0, -1.0, 0.75],
            [2.25, -1.125, 1.0],
        ],
        resampling: 2,
        opacity: 0.625,
        view: Box::new(View {
            frame_center: [0.25, -0.5, 0.75],
            mapping_centre: [-0.125, 0.375, 0.875],
            ..flat_view(32, 18, [0.4, 0.3, 0.2, 1.0])
        }),
        order: vec![OrderEntry {
            layer: Layer::Static,
            slot: 1,
            part: 0,
        }],
    });

    let mut batch = Record::new(RecordKind::Instances, 6, 106);
    batch.geometry.shape_a = Some(square.key());
    batch.paint.stroke_width = 1.0;
    batch.paint.joint = Joint::Miter;
    batch.paint.cap = Cap::Butt;
    batch.body = Body::Instances(Instances {
        placements: vec![
            place(0.0, 0.0, 0.0),
            place(1.0, 0.0, 0.0),
            place(2.0, 0.0, 0.0),
        ],
        fill: per_point.key(),
        stroke: instance_strokes.key(),
        objects: vec![201, 202, 203],
        parts: Vec::new(),
        widths: Vec::new(),
    });

    let mut mesh = Record::new(RecordKind::Mesh, 7, 107);
    mesh.geometry.shape_a = Some(tri.key());
    mesh.geometry.blend = Some(Blend {
        shape_b: bare.key(),
        place_b: place(0.0, 0.0, 1.0),
        t: 0.5,
    });
    mesh.paint.fill = Paint::One([0.5, 0.5, 0.5, 1.0]);
    mesh.depth.space = Space::World;

    let mut vol = Record::new(RecordKind::Volume, 8, 108);
    vol.features = 0x0102_0304_0506_0708;
    vol.geometry.shape_a = Some(volume.key());
    vol.body = Body::Opaque(vec![9, 8, 7]);

    // The other two reserved kinds, outside the order.
    let mut fld = Record::new(RecordKind::Field, 9, 109);
    fld.geometry.shape_a = Some(field.key());
    fld.body = Body::Opaque(vec![6, 5]);
    let mut emission = Record::new(RecordKind::Emission, 10, 110);
    emission.body = Body::Opaque(vec![4]);

    let mut first = Delta::new(Time { num: 1, den: 15 }, 0);
    let mut view = three_d_view(64, 36);
    view.mapping_centre = [-0.75, 0.625, -0.125];
    view.background = Background::Color([0.1, 0.2, 0.3, 0.9]);
    view.light = LightModel::Other {
        code: 7,
        params: vec![0.25, 0.5],
    };
    first.view = Some(view);
    first.objects = vec![
        ObjectInfo {
            object: 101,
            stable_id: "Square#1".into(),
            source: "scene.py:12".into(),
        },
        ObjectInfo {
            object: 102,
            stable_id: "Surface#1".into(),
            source: "scene.py:14".into(),
        },
    ];
    first.upload = vec![square, wide, tri, bare, picture, volume, cloud_shape, field];
    first.upload_paints = vec![
        gradient,
        per_face.clone(),
        face_strokes,
        per_point,
        instance_strokes,
    ];
    first.set = vec![
        path, faces, cloud, image, display, batch, mesh, vol, fld, emission,
    ];
    first.order = Some(vec![
        OrderEntry {
            layer: Layer::Static,
            slot: 2,
            part: 1,
        },
        OrderEntry {
            layer: Layer::Moving,
            slot: 1,
            part: 0,
        },
        OrderEntry {
            layer: Layer::Overlay,
            slot: 4,
            part: 0,
        },
    ]);

    let mut second = Delta::new(
        Time {
            num: -7,
            den: 9_000_000_000,
        },
        1,
    );
    second.view = Some(View {
        background: Background::Image(first.upload[4].key()),
        camera: Camera::Moving,
        ..flat_view(64, 36, [0.0; 4])
    });
    second.remove = vec![8, 7];
    second.release = vec![first.upload[5].key(), first.upload[2].key()];
    second.order = Some(Vec::new());

    let mut third = Delta::new(Time { num: 1, den: 3 }, 2);
    let mut bare_faces = Record::new(RecordKind::FaceGroup, 2, 112);
    bare_faces.geometry.shape_a = first.set[1].geometry.shape_a;
    bare_faces.body = Body::FaceGroup(FaceGroup {
        uv: vec![[1, 0], [0, 0]],
        grid: [2, 1],
        fill: per_face.key(),
        stroke: None,
        face_ends: Vec::new(),
        face_widths: Vec::new(),
    });
    third.set = vec![bare_faces];

    vec![first, second, third]
}

/// XF 1.1's canonical sample, separate so XF 1.0's samples retain their exact bytes.
pub fn pre_projected_sample() -> Delta {
    let mut d = Delta::new(Time { num: 2, den: 15 }, 3);
    d.version = (1, 1);
    let original = Shape::new(ShapeData::Path {
        points: square_points(1.0),
    });
    let projected = Shape::new(ShapeData::Path {
        points: vec![[1.25, -2.5, 0.125], [3.5, 4.75, -0.625]],
    });
    let stops = Stops::new(vec![
        [0.125, 0.25, 0.375, 0.5],
        [0.625, 0.75, 0.875, 1.0],
        [0.9, 0.8, 0.7, 0.6],
    ]);
    let mut r = Record::new(RecordKind::Path, 11, 111);
    r.geometry.shape_a = Some(original.key());
    r.features = FEATURE_PRE_PROJECTED;
    r.pre_projected = Some(PreProjected {
        points: projected.key(),
        gradient: Some([[-1.25, -2.5, -3.75], [4.125, 5.25, 6.5]]),
        fill: Paint::One([0.15, 0.25, 0.35, 0.45]),
        stroke: Paint::Two([[0.55, 0.65, 0.75, 0.85], [0.95, 0.05, 0.125, 0.375]]),
        background_stroke: Paint::Table(stops.key()),
    });
    d.upload = vec![original, projected];
    d.upload_paints = vec![stops];
    d.set = vec![r];
    d
}

/// XF 1.2's canonical sample: a view snapped to a grid and a record carrying its planes and normals,
/// separate so the earlier samples retain their exact bytes.
pub fn snapped_sample() -> Delta {
    let mut d = Delta::new(Time { num: 4, den: 15 }, 5);
    d.version = (1, 2);
    let mut view = flat_view(32, 18, [0.0, 0.0, 0.0, 1.0]);
    view.input_grid = 1.0 / 32768.0;
    d.view = Some(view);
    let shape = Shape::new(ShapeData::Path {
        points: square_points(1.0),
    });
    let mut r = Record::new(RecordKind::Path, 12, 112);
    r.geometry.shape_a = Some(shape.key());
    r.paint.fill = Paint::One([0.2, 0.4, 0.6, 1.0]);
    r.planes = Some(vec![1, 6, 0]);
    r.normals = Some(vec![
        [0.0, 0.6, 0.8],
        [0.0, 0.0, 0.0],
        [0.6, 0.0, -0.8],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ]);
    d.upload = vec![shape];
    d.set = vec![r];
    d
}

/// XF 1.3's canonical sample: a face group whose faces hold runs of points and stroke widths of
/// their own (a surface partly drawn), separate so the earlier samples retain their exact bytes.
pub fn face_ends_sample() -> Delta {
    let mut d = Delta::new(Time { num: 5, den: 15 }, 6);
    d.version = (1, 3);
    d.view = Some(three_d_view(32, 18));
    let shape = Shape::new(ShapeData::Path {
        points: [square_points(1.0), square_points(0.5)[..8].to_vec()].concat(),
    });
    let fills = Stops::new(vec![[0.2, 0.4, 0.6, 0.32], [0.6, 0.4, 0.2, 0.32]]);
    let mut r = Record::new(RecordKind::FaceGroup, 13, 113);
    r.geometry.shape_a = Some(shape.key());
    r.paint.stroke_width = 2.0;
    r.body = Body::FaceGroup(FaceGroup {
        uv: vec![[0, 0], [1, 0]],
        grid: [2, 1],
        fill: fills.key(),
        stroke: None,
        face_ends: vec![16, 24],
        face_widths: vec![2.0, 0.5],
    });
    d.upload = vec![shape];
    d.upload_paints = vec![fills];
    d.set = vec![r];
    d
}

/// SHA-256 (FIPS 180-4), for pinning bytes without a dependency.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut message = data.to_vec();
    message.push(0x80);
    while message.len() % 64 != 56 {
        message.push(0);
    }
    message.extend_from_slice(&((data.len() as u64) * 8).to_be_bytes());
    for block in message.chunks(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes(block[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            (hh, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(t1), c, b, a, t1.wrapping_add(t2));
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}
