//! What the core draws and the contract has no rule for yet (§11, "Owed"), as the oracle reads it:
//! refused by name, never half-read.
//!
//! - XF 1.6's corner normals and XF 1.7's members: the oracle reads XF as a reader of 1.5 does
//!   (`KNOWN_XF`). The delta reads, what the newer minor appended after the source section is
//!   skipped unread, and that delta's frame and every later one are `truth_unable` as `xf_newer`;
//!   a record carrying the members bit is refused as `unknown_feature` too.
//! - A shaded path under soft diffuse light, which the core lights (`XF.md`, Light): `rule_owed`;
//!   under a light model the oracle does not know, `unknown_light_model` alone.
//! - A delta of a newer minor carrying no section past its order (an empty one, say) reads, and is
//!   `xf_newer` from its frame on as one carrying a section is.

#[path = "common/scenes.rs"]
mod scenes;

use arachne_core::xf::{
    Body, Camera, Delta, FEATURE_MEMBERS, IDENTITY, Instances, Layer, LightModel, OrderEntry,
    Record, RecordKind, Shape, Stops, Time, wire,
};
use arachne_oracle::decide::decide_at_wire;
use arachne_oracle::source;
use arachne_oracle::stream::Reason;
use scenes::*;

/// Delta 1: an opaque square at slot 0, which a reader of XF 1.5 judges.
fn first() -> Vec<u8> {
    let mut b = Build::new(true);
    b.fill(rect([-3.0, 3.0], [-3.0, 3.0], 0.0), OPAQUE_BLUE);
    wire::encode_delta(&b.delta(1, view_c()))
}

/// Delta `seq`: `record` set at slot 1 with its shape and tables, drawn after slot 0.
fn second(seq: u64, shape: Shape, tables: Vec<Stops>, mut record: Record) -> Delta {
    record.slot = 1;
    record.object = 101;
    let mut d = Delta::new(
        Time {
            num: seq as i64,
            den: 1,
        },
        seq,
    );
    d.upload = vec![shape];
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

/// Each frame's refusal reasons, in seq order, every delta read.
fn reasons(deltas: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let (_, read) = source::read_file_bytes(&file15(deltas)).unwrap();
    read.iter()
        .map(|d| {
            assert!(
                d.read.is_ok(),
                "seq {} does not read: {:?}",
                d.seq,
                d.read.as_ref().err()
            );
            let out = decide_at_wire(&read, d.seq, None).unwrap();
            out.refused.iter().map(|r| r.reason).collect()
        })
        .collect()
}

#[test]
fn a_delta_carrying_corner_normals_reads_and_refuses_every_frame_from_it_as_xf_newer() {
    let mut fb = Build::new(true);
    let r = fb.face_group(&[rect([-1.0, 1.0], [-1.0, 1.0], 1.0)], OPAQUE_RED);
    r.corner_normals = Some(vec![[0.0, 0.0, 1.0]; 4]);
    let d = second(
        2,
        fb.shapes[0].clone(),
        fb.paints.clone(),
        fb.records[0].clone(),
    );
    let bytes = wire::encode_delta(&d);
    assert_eq!(
        &bytes[2..4],
        &6u16.to_le_bytes(),
        "the writer states XF 1.6"
    );
    let got = reasons(&[first(), bytes, empty(3)]);
    let newer = Reason::XfNewer.code();
    assert!(!got[0].contains(&newer), "{got:?}");
    assert!(got[1].contains(&newer), "{got:?}");
    assert!(got[2].contains(&newer), "{got:?}");
}

#[test]
fn a_delta_carrying_members_reads_and_refuses_its_frame_as_xf_newer_and_the_bit_as_unknown() {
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
        parts: Vec::new(),
        widths: vec![0.1, 0.2],
    });
    let d = second(2, ib.shapes[0].clone(), vec![rows], r);
    let bytes = wire::encode_delta(&d);
    assert_eq!(
        &bytes[2..4],
        &7u16.to_le_bytes(),
        "the writer states XF 1.7"
    );
    let got = reasons(&[first(), bytes, empty(3)]);
    let (newer, unknown) = (Reason::XfNewer.code(), Reason::UnknownFeature.code());
    assert!(!got[0].contains(&newer), "{got:?}");
    assert!(
        got[1].contains(&newer) && got[1].contains(&unknown),
        "{got:?}"
    );
    assert!(got[2].contains(&newer), "{got:?}");
}

#[test]
fn a_shaded_path_under_soft_diffuse_light_is_owed_its_rule() {
    let mut v = view_c();
    if let Camera::ThreeD(c) = &mut v.camera {
        c.should_apply_shading = true;
    }
    v.light = LightModel::SoftDiffuse {
        ambient: 0.5,
        wrap: 1.0,
    };
    let mut b = Build::new(true);
    b.fill(rect([-3.0, 3.0], [-3.0, 3.0], 0.0), OPAQUE_BLUE)
        .depth
        .shade_in_3d = true;
    let got = reasons(&[wire::encode_delta(&b.delta(1, v))]);
    assert_eq!(got[0], vec![Reason::RuleOwed.code()], "{got:?}");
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
