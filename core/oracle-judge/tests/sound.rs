//! The reading hides a difference, and requires a fragment, only on the oracle's affirmative
//! facts: a label the report places outside the label rule's orders counts whatever else lies
//! behind the front, and where a cycle's rank decides the order no fragment is read as one that
//! must show. Each frame here is one pixel whose decisions are written out by hand, so the facts
//! are exactly those named.

use std::collections::BTreeMap;

use arachne_oracle::out::{
    COLOUR_SOLID, ColourRow, CoverRow, Decisions, Fragment, Header, LabelRow, NONE_U32, PairRow,
    ROLE_ANCHOR, ROLE_FRONT,
};
use arachne_oracle_judge::judge::{Entry, Reported};
use arachne_oracle_judge::read::{Reading, Thresholds, read_frame};
use arachne_oracle_judge::report::{Report, ReportedPixel};

/// A fragment of object `100 + id` at order entry `entry`, of label `label` (or none).
fn fragment(id: u32, entry: u32, label: u32) -> Fragment {
    Fragment {
        id,
        entry,
        slot: entry,
        object: 100 + id,
        part: 0,
        sub: 0,
        layer: 1,
        kind: 0,
        flags: 0,
        group: NONE_U32,
        plane: NONE_U32,
        epsilon: 0.0,
        bbox: [0, 0, 1, 1],
        label,
    }
}

/// Fragment `f` covering every sample of the pixel, whole, for certain.
fn whole(f: u32) -> CoverRow {
    CoverRow {
        x: 0,
        y: 0,
        fragment: f,
        cover: [1; 16],
        cell_lo: [255; 16],
        cell_hi: [255; 16],
        pixel_lo: 255,
        pixel_hi: 255,
        pixel_area: 1.0,
        cell_area: [1.0 / 16.0; 16],
        depth: [f64::NAN; 16],
        band: [f64::NAN; 16],
    }
}

/// The pair `(a, b)`, `a < b`, at every sample: its edges, label and plate relation.
fn pair(a: u32, b: u32, edges: u8, label: u8, plate: u8) -> Vec<PairRow> {
    (0..16)
        .map(|s| PairRow {
            x: 0,
            y: 0,
            a,
            b,
            sample: s,
            edges,
            label,
            provenance: 0,
            offered: edges,
            plate,
            offered_provenance: 0,
        })
        .collect()
}

/// A one-pixel frame of `fragments`, each whole and solid in `rgba`, ordered by `pairs`.
fn frame(
    fragments: Vec<Fragment>,
    rgba: &[[u8; 4]],
    pairs: Vec<PairRow>,
    labels: Vec<LabelRow>,
) -> Decisions {
    Decisions {
        header: Header {
            xf: (1, 5),
            width: 1,
            height: 1,
            window: [0, 0, 1, 1],
            status: 0,
            seq: 0,
            offsets: [[0, 0]; 16],
        },
        covers: fragments.iter().map(|f| whole(f.id)).collect(),
        colours: fragments
            .iter()
            .map(|f| ColourRow {
                fragment: f.id,
                kind: COLOUR_SOLID,
                rgba: rgba[f.id as usize],
            })
            .collect(),
        fragments,
        bands: Vec::new(),
        axis_bands: Vec::new(),
        pairs,
        pixel_colours: Vec::new(),
        labels,
        refused: Vec::new(),
    }
}

/// The pixel reported with every fragment of `d` whole, in `rgba`, ordered `order` (fragment
/// ids, front first) at every sample.
fn read(d: &Decisions, rgba: &[[u8; 4]], order: &[usize]) -> Reading {
    let entries = d
        .fragments
        .iter()
        .map(|f| Entry {
            identity: (f.object, f.part, f.layer, f.sub),
            cells: [255; 16],
        })
        .collect();
    let pixel = ReportedPixel {
        rep: Reported {
            x: 0,
            y: 0,
            entries,
            order: vec![order.to_vec(); 16],
        },
        colours: rgba.to_vec(),
        reads: None,
    };
    let report = Report::from([((0, 0), pixel)]);
    read_frame(d, &BTreeMap::new(), &report, &Thresholds::default())
}

const WHITE: [u8; 4] = [255, 255, 255, 255];
const RED: [u8; 4] = [255, 0, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];

#[test]
fn a_label_placed_in_front_of_its_anchor_counts_whatever_lies_behind_it() {
    // A white label (0) whose anchor is red (1), with blue (2) behind red: the label rule puts
    // the label just behind red, so red shows. Reported with the label in front, then blue, then
    // red: the label shows where red should, and red and blue are swapped behind it.
    let rgba = [WHITE, RED, BLUE];
    let labels = (0..16)
        .flat_map(|s| {
            [(1, ROLE_ANCHOR), (2, ROLE_FRONT)].map(|(f, role)| LabelRow {
                x: 0,
                y: 0,
                label: 0,
                fragment: f,
                sample: s,
                role,
                pair_cause: 0,
                class_cause: 0,
            })
        })
        .collect();
    let d = frame(
        vec![
            fragment(0, 2, 0),
            fragment(1, 0, NONE_U32),
            fragment(2, 1, NONE_U32),
        ],
        &rgba,
        [
            pair(0, 1, 1, 4, 0),
            pair(0, 2, 1, 4, 0),
            pair(1, 2, 2, 1, 2),
        ]
        .concat(),
        labels,
    );
    let truth = read(&d, &rgba, &[1, 0, 2]);
    assert_eq!(truth.counts.agree, 16, "{:?}", truth.counts);
    let r = read(&d, &rgba, &[0, 2, 1]);
    let c = &r.counts;
    assert_eq!(c.hidden_differences, 0, "{c:?}");
    assert_eq!(c.mismatch_order, 16, "{c:?}");
    assert_eq!(r.members, [255]);
    assert!(
        r.groups[0].objects.contains(&"object:100".to_owned()),
        "{:?}",
        r.groups
    );
}

#[test]
fn where_a_cycle_s_rank_decides_the_order_no_fragment_must_show() {
    // Red (0, painted last) is weakly in front of opaque blue (1), blue strongly in front of
    // half-transparent green (2), green strongly in front of red: a ring, which `cycle_rank@2`
    // ranks blue, green, red, so blue hides red. No pair alone says so.
    let green = [0, 128, 0, 128];
    let rgba = [RED, BLUE, green];
    let d = frame(
        vec![
            fragment(0, 2, NONE_U32),
            fragment(1, 0, NONE_U32),
            fragment(2, 1, NONE_U32),
        ],
        &rgba,
        [
            pair(0, 1, 1, 4, 1),
            pair(0, 2, 4, 2, 4),
            pair(1, 2, 2, 1, 2),
        ]
        .concat(),
        Vec::new(),
    );
    let r = read(&d, &rgba, &[1, 2, 0]);
    assert_eq!(r.counts.agree, 16, "{:?}", r.counts);
    let red = &r.footprints["object:100"];
    assert!(red.shown.is_none(), "{red:?}");
    assert!(red.must.is_none() && red.missing.is_none(), "{red:?}");
    assert_eq!(red.presence, None);
}
