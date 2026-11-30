//! An instances record's members (XF 1.7, `instance_members@1`): member `i` draws prototype
//! `i mod k`, painted by that prototype's block, its paints read as a path record's
//! (`paint_rows@2`), at its own stroke width where the record carries widths. The oracle decides
//! each member as it decides the same leaf drawn by an instances record of its own, placed once,
//! with that prototype and that width (`XF.md`: the members "draw the bytes the same members drawn
//! as consecutive records draw").

#[path = "common/scenes.rs"]
mod scenes;

use std::collections::BTreeMap;

use arachne_core::xf::{
    Affine, Body, Cap, Delta, FEATURE_MEMBERS, IDENTITY, Instances, Joint, Layer, OrderEntry,
    Paint, PaintBlock, Part, Record, RecordKind, Shape, ShapeData, Space, Stops, Time, wire,
};
use arachne_oracle::decide::{decide_at, decide_at_wire};
use arachne_oracle::out::{Decisions, STATUS_DECIDED};
use arachne_oracle::source;
use scenes::*;

/// A translation by `(x, y)`.
fn shift(x: f64, y: f64) -> Affine {
    let mut m = IDENTITY;
    m[0][3] = x;
    m[1][3] = y;
    m
}

/// Three arrows of three members each: a shaft stroked (the record's own block), a tip filled
/// through a paint table of one stop and stroked round, and a ring filled and stroked through a
/// table of no stops (so it strokes nothing); each member at its own stroke width.
struct Field {
    shapes: Vec<Shape>,
    blocks: Vec<PaintBlock>,
    tables: Vec<Stops>,
    placements: Vec<Affine>,
    widths: Vec<f64>,
    fill: Stops,
    stroke: Stops,
}

fn field() -> Field {
    let path = |points| Shape::new(ShapeData::Path { points });
    let shaft = path(open(&[[0.0, -1.0, 0.0], [0.0, 1.0, 0.0]]));
    let tip = path(polygon(&[
        [-0.5, 1.0, 0.0],
        [0.5, 1.0, 0.0],
        [0.0, 2.0, 0.0],
    ]));
    let ring = path(rect([-0.4, 0.4], [-1.8, -1.2], 0.0));
    let (one, none) = (Stops::new(vec![WHITE]), Stops::new(Vec::new()));
    let blocks = vec![
        PaintBlock {
            stroke: Paint::One(WHITE),
            stroke_width: 0.1,
            ..PaintBlock::default()
        },
        PaintBlock {
            fill: Paint::Table(one.key()),
            stroke: Paint::One(WHITE),
            stroke_width: 0.1,
            joint: Joint::Round,
            cap: Cap::Round,
            ..PaintBlock::default()
        },
        PaintBlock {
            fill: Paint::One(WHITE),
            stroke: Paint::Table(none.key()),
            stroke_width: 0.3,
            ..PaintBlock::default()
        },
    ];
    let placements = (0..9)
        .map(|i| {
            let a = (i / 3) as f64;
            shift(-5.0 + 5.0 * a, 1.5 * (a - 1.0))
        })
        .collect();
    let colour = |i: usize, base: f64| {
        let t = i as f64 / 8.0;
        [base, t, 1.0 - t, 1.0]
    };
    Field {
        shapes: vec![shaft, tip, ring],
        blocks,
        tables: vec![one, none],
        placements,
        widths: vec![0.25, 0.1, 0.0, 0.0, 0.4, 0.2, 0.75, 0.15, 0.6],
        fill: Stops::new((0..9).map(|i| colour(i, 0.2)).collect()),
        stroke: Stops::new((0..9).map(|i| colour(i, 0.9)).collect()),
    }
}

/// A delta at 1 under view C setting `records`, drawn in slot order, with `shapes` and `tables`.
fn frame(records: Vec<Record>, shapes: Vec<Shape>, tables: Vec<Stops>) -> Delta {
    let mut d = Delta::new(Time { num: 1, den: 1 }, 1);
    d.view = Some(view_c());
    d.order = Some(
        records
            .iter()
            .map(|r| OrderEntry {
                layer: Layer::Moving,
                slot: r.slot,
                part: 0,
            })
            .collect(),
    );
    d.upload = shapes;
    d.upload_paints = tables;
    d.set = records;
    d
}

/// An instances record in `slot` of `shape` painted by `paint`.
fn instances(slot: u32, shape: &Shape, paint: PaintBlock, body: Instances) -> Record {
    let mut r = Record::new(RecordKind::Instances, slot, 100 + slot);
    r.geometry.shape_a = Some(shape.key());
    r.depth.space = Space::World;
    r.paint = paint;
    if body.carries_member_styles() {
        r.features |= FEATURE_MEMBERS;
    }
    r.body = Body::Instances(body);
    r
}

/// The field as one instances record of nine members.
fn members(f: &Field) -> Delta {
    let parts = (1..3)
        .map(|j| Part {
            shape: f.shapes[j].key(),
            paint: f.blocks[j].clone(),
        })
        .collect();
    let r = instances(
        0,
        &f.shapes[0],
        f.blocks[0].clone(),
        Instances {
            placements: f.placements.clone(),
            fill: f.fill.key(),
            stroke: f.stroke.key(),
            objects: (0..9).map(|i| 300 + i).collect(),
            parts,
            widths: f.widths.clone(),
        },
    );
    let mut tables = vec![f.fill.clone(), f.stroke.clone()];
    tables.extend(f.tables.iter().cloned());
    frame(vec![r], f.shapes.clone(), tables)
}

/// The field as nine instances records of one member each, in slots 0 to 8: member `i`'s
/// prototype, its block with the width `i` carries, its paints given as one colour where they
/// paint (its rows its own), and nothing where a table of none paints nothing.
fn leaves(f: &Field) -> Delta {
    let mut records = Vec::new();
    let mut tables = Vec::new();
    for i in 0..9 {
        let j = i % 3;
        let fill = Stops::new(vec![f.fill.rows()[i]]);
        let stroke = Stops::new(vec![f.stroke.rows()[i]]);
        let mut block = f.blocks[j].clone();
        block.fill = match block.fill {
            Paint::None => Paint::None,
            _ => Paint::One(WHITE),
        };
        block.stroke = match &block.stroke {
            Paint::Table(k) if *k == f.tables[1].key() => Paint::None,
            Paint::None => Paint::None,
            _ => Paint::One(WHITE),
        };
        block.stroke_width = f.widths[i];
        records.push(instances(
            i as u32,
            &f.shapes[j],
            block,
            Instances {
                placements: vec![f.placements[i]],
                fill: fill.key(),
                stroke: stroke.key(),
                objects: vec![300 + i as u32],
                parts: Vec::new(),
                widths: Vec::new(),
            },
        ));
        for t in [fill, stroke] {
            if !tables.contains(&t) {
                tables.push(t);
            }
        }
    }
    frame(records, f.shapes.clone(), tables)
}

/// Per member and layer, the cover rows of its fragments (pixel, verdicts, cell and pixel bytes)
/// and its colour; `member` names a fragment's member.
type Drawn = BTreeMap<(u32, u8), (Vec<String>, (u8, [u8; 4]))>;

fn drawn(d: &Decisions, member: impl Fn(&arachne_oracle::out::Fragment) -> u32) -> Drawn {
    assert_eq!(d.header.status, STATUS_DECIDED, "{:?}", d.refused);
    let mut out = Drawn::new();
    for f in &d.fragments {
        let c = &d.colours[f.id as usize];
        let rows = d
            .covers
            .iter()
            .filter(|r| r.fragment == f.id)
            .map(|r| {
                format!(
                    "{} {} {:?} {:?} {:?} {} {}",
                    r.x, r.y, r.cover, r.cell_lo, r.cell_hi, r.pixel_lo, r.pixel_hi
                )
            })
            .collect();
        let prior = out.insert((member(f), f.layer), (rows, (c.kind, c.rgba)));
        assert!(prior.is_none(), "two fragments of one member's layer");
    }
    out
}

#[test]
fn each_member_draws_its_prototype_by_its_block_at_its_width() {
    let f = field();
    let got = drawn(&decide_at(&[members(&f)], 1, None).unwrap(), |g| g.sub / 3);
    let want = drawn(&decide_at(&[leaves(&f)], 1, None).unwrap(), |g| g.slot);
    // Every shaft strokes but the second, of width 0; every tip fills and strokes; every ring
    // fills and strokes nothing.
    let layers: Vec<(u32, u8)> = want.keys().copied().collect();
    let expected: Vec<(u32, u8)> = (0..9u32)
        .flat_map(|i| match i % 3 {
            0 if i == 3 => vec![],
            0 => vec![(i, 2)],
            1 => vec![(i, 1), (i, 2)],
            _ => vec![(i, 1)],
        })
        .collect();
    assert_eq!(layers, expected);
    assert_eq!(got, want);
}

#[test]
fn a_members_delta_read_from_the_wire_is_decided_as_the_delta_itself() {
    let f = field();
    let d = members(&f);
    let bytes = wire::encode_delta(&d);
    assert_eq!(
        &bytes[2..4],
        &7u16.to_le_bytes(),
        "the writer states XF 1.7"
    );
    let read = [source::read_delta(&bytes)];
    let from_wire = decide_at_wire(&read, 1, None).unwrap();
    let in_memory = decide_at(&[d], 1, None).unwrap();
    assert_eq!(
        from_wire.header.status, STATUS_DECIDED,
        "{:?}",
        from_wire.refused
    );
    let lines = |d: &Decisions| -> Vec<String> {
        arachne_oracle::out::canonical(d)
            .lines()
            .skip(1)
            .map(str::to_owned)
            .collect()
    };
    assert_eq!(lines(&from_wire), lines(&in_memory));
}

#[test]
fn a_mesh_prototype_filled_through_a_table_of_one_stop_fills_each_member_with_its_row() {
    let triangle = Shape::new(ShapeData::Mesh {
        positions: vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]],
        triangles: vec![[0, 1, 2]],
        normals: None,
    });
    let one = Stops::new(vec![WHITE]);
    let rows = Stops::new(vec![OPAQUE_RED, OPAQUE_BLUE]);
    let r = instances(
        0,
        &triangle,
        PaintBlock {
            fill: Paint::Table(one.key()),
            ..PaintBlock::default()
        },
        Instances {
            placements: vec![shift(-3.0, 0.0), shift(3.0, 0.0)],
            fill: rows.key(),
            stroke: rows.key(),
            objects: vec![201, 202],
            parts: Vec::new(),
            widths: Vec::new(),
        },
    );
    let d = decide_at(&[frame(vec![r], vec![triangle], vec![one, rows])], 1, None).unwrap();
    assert_eq!(d.header.status, STATUS_DECIDED, "{:?}", d.refused);
    for (object, rgba) in [(201, [255, 0, 0, 255]), (202, [0, 0, 255, 255])] {
        let f = d
            .fragments
            .iter()
            .find(|f| f.object == object)
            .unwrap_or_else(|| panic!("member {object} draws nothing: {:?}", d.fragments));
        assert_eq!(d.colours[f.id as usize].rgba, rgba);
    }
}
