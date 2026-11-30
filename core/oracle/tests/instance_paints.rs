//! An `instances` record's prototype paint read as the core reads it (`instance::path_members`,
//! `instance::mesh_members`): through the stream's tables, a table of one stop being that stop. A
//! prototype filled from such a table draws each member in its own row's colour, for a path
//! prototype and for a mesh one, and the oracle decides each member's fragments.

#[path = "common/scenes.rs"]
mod scenes;

use arachne_core::xf::{Affine, Body, Instances, Paint, RecordKind, Stops, wire};
use arachne_oracle::decide::decide_at_wire;
use arachne_oracle::source;
use scenes::*;

/// Member `x` placed `x` units along the x axis.
fn along(x: f64) -> Affine {
    [
        [1.0, 0.0, 0.0, x],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ]
}

/// The frame of one delta: `b`'s one record made an instances record of two members, 3 units
/// left and right of the origin, their rows red and green, its prototype filled from a table of
/// one stop; each member object's fragment colours.
fn members(mut b: Build) -> Vec<(u32, Vec<[u8; 4]>)> {
    let prototype = Stops::new(vec![WHITE]);
    let rows = Stops::new(vec![OPAQUE_RED, OPAQUE_GREEN]);
    let r = &mut b.records[0];
    r.kind = RecordKind::Instances;
    r.paint.fill = Paint::Table(prototype.key());
    r.body = Body::Instances(Instances {
        placements: vec![along(-3.0), along(3.0)],
        fill: rows.key(),
        stroke: rows.key(),
        objects: vec![201, 202],
        parts: Vec::new(),
        widths: Vec::new(),
    });
    b.paints = vec![prototype, rows];
    let bytes = wire::encode_delta(&b.delta(1, view_c()));
    let (_, read) = source::read_file_bytes(&file15(&[bytes])).unwrap();
    let d = decide_at_wire(&read, 1, None).unwrap();
    assert_eq!(d.header.status, 0, "{:?}", d.refused);
    [201, 202]
        .into_iter()
        .map(|object| {
            let ids: Vec<u32> = d
                .fragments
                .iter()
                .filter(|f| f.object == object)
                .map(|f| f.id)
                .collect();
            let colours = d
                .colours
                .iter()
                .filter(|c| ids.contains(&c.fragment))
                .map(|c| c.rgba)
                .collect();
            (object, colours)
        })
        .collect()
}

fn assert_each_member_in_its_row(got: Vec<(u32, Vec<[u8; 4]>)>) {
    let [(_, red), (_, green)] = got.as_slice() else {
        panic!("{got:?}")
    };
    assert!(red.contains(&[255, 0, 0, 255]), "{got:?}");
    assert!(green.contains(&[0, 255, 0, 255]), "{got:?}");
}

#[test]
fn a_path_prototype_filled_from_a_table_of_one_stop_draws_every_member_in_its_row() {
    let mut b = Build::new(true);
    b.path(rect([-1.0, 1.0], [-1.0, 1.0], 0.0));
    assert_each_member_in_its_row(members(b));
}

#[test]
fn a_mesh_prototype_filled_from_a_table_of_one_stop_draws_every_member_in_its_row() {
    let mut b = Build::new(true);
    b.mesh(
        vec![
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
        vec![[0, 1, 2], [0, 2, 3]],
        WHITE,
    );
    assert_each_member_in_its_row(members(b));
}
