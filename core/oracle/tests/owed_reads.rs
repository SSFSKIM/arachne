//! The sections XF 1.6 and 1.7 append after the source section, and what the core draws that the
//! contract has no rule for yet (§11, "Owed"), as the oracle reads them:
//!
//! - XF 1.6's corner normals are read and decide nothing (`corner_normals@1`): the core lights a
//!   face by them under soft diffuse light alone, and a shaded face group under that light is owed.
//! - XF 1.7's members are read and judged (`instance_members@1`; what each member draws is
//!   `members.rs`'s).
//! - A shaded path or face group under soft diffuse light, which the core lights (`XF.md`, Light),
//!   a part of an instances record included: `rule_owed`, refused by name; under a light model the
//!   oracle does not know, `unknown_light_model` alone.
//! - A delta of a minor newer than the oracle reads, carrying no section past its order (an empty
//!   one, say), reads, and is `xf_newer` from its frame on.

#[path = "common/scenes.rs"]
mod scenes;

use arachne_core::xf::{
    Body, Camera, Delta, FEATURE_MEMBERS, IDENTITY, Instances, Layer, LightModel, OrderEntry,
    Paint, PaintBlock, Part, Record, RecordKind, Shape, ShapeData, Stops, Time, View, wire,
};
use arachne_oracle::decide::decide_at_wire;
use arachne_oracle::out::{Decisions, STATUS_DECIDED};
use arachne_oracle::source;
use arachne_oracle::stream::Reason;
use scenes::*;

/// Delta 1 under `view`: an opaque square at slot 0, unshaded.
fn first_in(view: View) -> Vec<u8> {
    let mut b = Build::new(true);
    b.fill(rect([-3.0, 3.0], [-3.0, 3.0], 0.0), OPAQUE_BLUE);
    wire::encode_delta(&b.delta(1, view))
}

/// Delta 1 under view C.
fn first() -> Vec<u8> {
    first_in(view_c())
}

/// View C, its camera shading, under `light`.
fn shading(light: LightModel) -> View {
    let mut v = view_c();
    if let Camera::ThreeD(c) = &mut v.camera {
        c.should_apply_shading = true;
    }
    v.light = light;
    v
}

const SOFT: LightModel = LightModel::SoftDiffuse {
    ambient: 0.5,
    wrap: 1.0,
};

/// Delta `seq`: `record` set at slot 1 with its shapes and tables, drawn after slot 0.
fn second(seq: u64, shapes: Vec<Shape>, tables: Vec<Stops>, mut record: Record) -> Delta {
    record.slot = 1;
    record.object = 101;
    let mut d = Delta::new(
        Time {
            num: seq as i64,
            den: 1,
        },
        seq,
    );
    d.upload = shapes;
    d.upload_paints = tables;
    d.set = vec![record];
    d.order = Some(
        [0, 1]
            .into_iter()
            .map(|slot| OrderEntry {
                layer: Layer::Moving,
                slot,
                part: 0,
            })
            .collect(),
    );
    d
}

/// An empty delta at `seq`.
fn empty(seq: u64) -> Vec<u8> {
    wire::encode_delta(&Delta::new(
        Time {
            num: seq as i64,
            den: 1,
        },
        seq,
    ))
}

/// Each frame's decisions, in seq order, every delta read.
fn decisions(deltas: &[Vec<u8>]) -> Vec<Decisions> {
    let (_, read) = source::read_file_bytes(&file15(deltas)).unwrap();
    read.iter()
        .map(|d| {
            assert!(
                d.read.is_ok(),
                "seq {} does not read: {:?}",
                d.seq,
                d.read.as_ref().err()
            );
            decide_at_wire(&read, d.seq, None).unwrap()
        })
        .collect()
}

/// Each frame's refusal reasons, in seq order, every delta read.
fn reasons(deltas: &[Vec<u8>]) -> Vec<Vec<u8>> {
    decisions(deltas)
        .iter()
        .map(|d| d.refused.iter().map(|r| r.reason).collect())
        .collect()
}

/// Every line of the decisions' canonical text but the header, which names the delta's version.
fn body_lines(d: &Decisions) -> Vec<String> {
    arachne_oracle::out::canonical(d)
        .lines()
        .skip(1)
        .map(str::to_owned)
        .collect()
}

/// Delta 2: a shaded face group of one face at slot 1, carrying `corner_normals`.
fn face_group(corner_normals: Option<Vec<[f64; 3]>>) -> Delta {
    let mut fb = Build::new(true);
    let r = fb.face_group(&[rect([-1.0, 1.0], [-1.0, 1.0], 1.0)], OPAQUE_RED);
    r.depth.shade_in_3d = true;
    r.corner_normals = corner_normals;
    second(
        2,
        fb.shapes.clone(),
        fb.paints.clone(),
        fb.records[0].clone(),
    )
}

#[test]
fn corner_normals_are_read_and_decide_nothing_under_ce_s_light() {
    // Under CE's light the core lights a face group by its `normals` alone: the frame that carries
    // corner normals is decided as the same frame without them, and so is every frame after it.
    let normals = vec![
        [0.3, -0.2, 0.9],
        [0.0, 0.0, 1.0],
        [0.1, 0.1, 1.0],
        [0.0, 0.5, 0.5],
    ];
    let carried = wire::encode_delta(&face_group(Some(normals)));
    assert_eq!(
        &carried[2..4],
        &6u16.to_le_bytes(),
        "the writer states XF 1.6"
    );
    // The same delta without them, its (empty) source section written so that both streams are
    // read under XF 1.5's rules from it on.
    let plain = delta15(&face_group(None), &section(&[], None));
    let view = shading(LightModel::Ce);
    let with = decisions(&[first_in(view.clone()), carried, empty(3)]);
    let without = decisions(&[first_in(view), plain, empty(3)]);
    for (a, b) in with.iter().zip(&without) {
        assert_eq!(a.header.status, STATUS_DECIDED, "{:?}", a.refused);
        assert_eq!(body_lines(a), body_lines(b));
    }
    // The face group is shaded: its colour is not computed, as without its corner normals.
    let face = with[1].fragments.iter().find(|f| f.slot == 1).unwrap();
    assert_eq!(with[1].colours[face.id as usize].kind, 0);
}

#[test]
fn under_soft_light_a_face_group_with_corner_normals_is_owed_and_the_frames_after_are_judged() {
    // The section reads, so the delta refuses no later frame: only a frame drawing the face group
    // is owed its rule.
    let carried = wire::encode_delta(&face_group(Some(vec![[0.0, 0.0, 1.0]; 4])));
    let mut gone = Delta::new(Time { num: 3, den: 1 }, 3);
    gone.remove = vec![1];
    gone.order = Some(vec![OrderEntry {
        layer: Layer::Moving,
        slot: 0,
        part: 0,
    }]);
    let got = reasons(&[first_in(shading(SOFT)), carried, wire::encode_delta(&gone)]);
    assert!(got[0].is_empty(), "{got:?}");
    assert_eq!(got[1], vec![Reason::RuleOwed.code()], "{got:?}");
    assert!(got[2].is_empty(), "{got:?}");
}

/// Delta 2: an instances record at slot 1 drawing a square stroked white, placed twice, at the
/// stroke widths `widths`, its prototypes the square and then `parts` (whose shapes are `shapes`).
fn instances(parts: Vec<Part>, widths: Vec<f64>, shapes: Vec<Shape>) -> Delta {
    let mut ib = Build::new(true);
    ib.stroke(rect([-1.0, 1.0], [-1.0, 1.0], 1.0), WHITE, 0.1);
    let mut r = ib.records[0].clone();
    let rows = Stops::new(vec![OPAQUE_RED; 2]);
    r.kind = RecordKind::Instances;
    r.features |= FEATURE_MEMBERS;
    r.body = Body::Instances(Instances {
        placements: vec![IDENTITY, IDENTITY],
        fill: rows.key(),
        stroke: rows.key(),
        objects: vec![201, 202],
        parts,
        widths,
    });
    let mut all = ib.shapes.clone();
    all.extend(shapes);
    second(2, all, vec![rows], r)
}

#[test]
fn a_delta_carrying_members_is_judged_as_every_frame_after_it() {
    let bytes = wire::encode_delta(&instances(Vec::new(), vec![0.1, 0.2], Vec::new()));
    assert_eq!(
        &bytes[2..4],
        &7u16.to_le_bytes(),
        "the writer states XF 1.7"
    );
    let got = decisions(&[first(), bytes, empty(3)]);
    for d in &got {
        assert_eq!(d.header.status, STATUS_DECIDED, "{:?}", d.refused);
    }
    assert!(
        got[1].fragments.iter().any(|f| f.object == 202),
        "{:?}",
        got[1].fragments
    );
}

#[test]
fn a_shaded_path_under_soft_diffuse_light_is_owed_its_rule() {
    let mut b = Build::new(true);
    b.fill(rect([-3.0, 3.0], [-3.0, 3.0], 0.0), OPAQUE_BLUE)
        .depth
        .shade_in_3d = true;
    let got = reasons(&[wire::encode_delta(&b.delta(1, shading(SOFT)))]);
    assert_eq!(got[0], vec![Reason::RuleOwed.code()], "{got:?}");
}

#[test]
fn a_part_under_soft_diffuse_light_is_owed_its_rule_as_its_record_would_be() {
    // The record's own paint draws nothing; its part fills.
    let tip = Shape::new(ShapeData::Path {
        points: rect([-0.5, 0.5], [1.0, 2.0], 1.0),
    });
    let paint = PaintBlock {
        fill: Paint::One(WHITE),
        ..PaintBlock::default()
    };
    let mut d = instances(
        vec![Part {
            shape: tip.key(),
            paint,
        }],
        Vec::new(),
        vec![tip],
    );
    d.set[0].paint.stroke = Paint::None;
    d.set[0].depth.shade_in_3d = true;
    let got = reasons(&[first_in(shading(SOFT)), wire::encode_delta(&d)]);
    assert!(got[0].is_empty(), "{got:?}");
    assert_eq!(got[1], vec![Reason::RuleOwed.code()], "{got:?}");
}

#[test]
fn an_empty_delta_stating_a_newer_minor_reads_and_refuses_every_frame_from_it_as_xf_newer() {
    // The writer keeps a newer minor a delta states, and writes no section where it carries none.
    let mut d = Delta::new(Time { num: 2, den: 1 }, 2);
    d.version = (1, 8);
    let bytes = wire::encode_delta(&d);
    assert_eq!(
        &bytes[2..4],
        &8u16.to_le_bytes(),
        "the writer states XF 1.8"
    );
    let got = reasons(&[first(), bytes, empty(3)]);
    let newer = Reason::XfNewer.code();
    assert!(!got[0].contains(&newer), "{got:?}");
    assert!(got[1].contains(&newer), "{got:?}");
    assert!(got[2].contains(&newer), "{got:?}");
}

#[test]
fn a_shaded_path_under_an_unknown_light_model_is_refused_as_that_alone() {
    let mut v = view_c();
    if let Camera::ThreeD(c) = &mut v.camera {
        c.should_apply_shading = true;
    }
    v.light = LightModel::Other {
        code: 9,
        params: Vec::new(),
    };
    let mut b = Build::new(true);
    b.fill(rect([-3.0, 3.0], [-3.0, 3.0], 0.0), OPAQUE_BLUE)
        .depth
        .shade_in_3d = true;
    let got = reasons(&[wire::encode_delta(&b.delta(1, v))]);
    assert_eq!(got[0], vec![Reason::UnknownLightModel.code()], "{got:?}");
}

#[test]
fn a_stroke_drawn_only_at_a_member_s_width_is_owed_under_soft_light() {
    // The square's block strokes at 0, its members at their own widths: the core draws and lights
    // the stroke, so it is owed its rule.
    let mut d = instances(Vec::new(), vec![0.5, 0.5], Vec::new());
    d.set[0].paint.stroke_width = 0.0;
    d.set[0].depth.shade_in_3d = true;
    let got = reasons(&[first_in(shading(SOFT)), wire::encode_delta(&d)]);
    assert_eq!(got[1], vec![Reason::RuleOwed.code()], "{got:?}");
}

#[test]
fn a_later_part_s_gradient_is_the_core_s_refusal_before_an_earlier_prototype_s_owed_rule() {
    // Prototype 0, the square, is shaded under soft light (owed); part 1 strokes a gradient, which
    // the core refuses whatever the light: the frame is the core's refusal.
    let tip = Shape::new(ShapeData::Path {
        points: rect([-0.5, 0.5], [1.0, 2.0], 1.0),
    });
    let paint = PaintBlock {
        stroke: Paint::Table(Stops::new(vec![OPAQUE_RED; 2]).key()),
        stroke_width: 1.0,
        ..PaintBlock::default()
    };
    let mut d = instances(
        vec![Part {
            shape: tip.key(),
            paint,
        }],
        Vec::new(),
        vec![tip],
    );
    d.set[0].depth.shade_in_3d = true;
    let got = reasons(&[first_in(shading(SOFT)), wire::encode_delta(&d)]);
    assert_eq!(got[1], vec![Reason::CoreRefuses.code()], "{got:?}");
}
