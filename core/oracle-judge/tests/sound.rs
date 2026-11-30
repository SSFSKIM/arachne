//! The reading hides a difference, and requires a fragment, only on the oracle's affirmative
//! facts: a label the report places outside the label rule's orders counts whatever else lies
//! behind the front, and is named alone among the labels at the sample; where a cycle's rank
//! decides the order no fragment is read as one that must show; and a label the rule puts in
//! front must show, so one the report drops is missing at any size; and a tie region keeps a
//! pixel that is also mismatched. Each frame here has its decisions written out by hand, so the
//! facts are exactly those named.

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

/// The pixel reported with the fragments `order` names (ids, front first) whole, in `rgba`
/// (by id), in that order at every sample; the others not reported.
fn read(d: &Decisions, rgba: &[[u8; 4]], order: &[usize]) -> Reading {
    let report = Report::from([((0, 0), pixel(d, rgba, order, 0, 0))]);
    read_frame(d, &BTreeMap::new(), &report, &Thresholds::default())
}

/// Pixel `(x, y)` reported as [`read`] reports its pixel.
fn pixel(d: &Decisions, rgba: &[[u8; 4]], order: &[usize], x: u32, y: u32) -> ReportedPixel {
    let mut ids = order.to_vec();
    ids.sort();
    let entries = ids
        .iter()
        .map(|&id| {
            let f = &d.fragments[id];
            Entry {
                identity: (f.object, f.part, f.layer, f.sub),
                cells: [255; 16],
            }
        })
        .collect();
    let at = |id: &usize| ids.iter().position(|i| i == id).unwrap();
    ReportedPixel {
        rep: Reported {
            x,
            y,
            entries,
            order: vec![order.iter().map(at).collect(); 16],
        },
        colours: ids.iter().map(|&id| rgba[id]).collect(),
        reads: None,
    }
}

/// Label `label`'s `LABL` rows against each fragment of `roles`, at every sample.
fn label_rows(label: u32, roles: &[(u32, u8)]) -> Vec<LabelRow> {
    (0..16)
        .flat_map(|s| {
            roles.iter().map(move |&(fragment, role)| LabelRow {
                x: 0,
                y: 0,
                label,
                fragment,
                sample: s,
                role,
                pair_cause: 0,
                class_cause: 0,
            })
        })
        .collect()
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
    let labels = label_rows(0, &[(1, ROLE_ANCHOR), (2, ROLE_FRONT)]);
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
    // Behind its anchor, the label is not required to show.
    assert!(truth.footprints["object:100"].must.is_none());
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

#[test]
fn of_two_labels_only_the_one_placed_where_no_reading_admits_it_is_named() {
    // White label 0 (fragment 1) is anchored behind red (0); white label 1 (fragment 2) has no
    // anchor, so it stands in front. Reported with label 0 in front of red as well: label 0 is
    // misplaced, label 1 is not.
    let rgba = [RED, WHITE, WHITE];
    let d = frame(
        vec![
            fragment(0, 0, NONE_U32),
            fragment(1, 1, 0),
            fragment(2, 2, 1),
        ],
        &rgba,
        [
            pair(0, 1, 1, 4, 0),
            pair(0, 2, 1, 4, 0),
            pair(1, 2, 1, 4, 0),
        ]
        .concat(),
        [
            label_rows(0, &[(0, ROLE_ANCHOR)]),
            label_rows(1, &[(0, ROLE_FRONT)]),
        ]
        .concat(),
    );
    let truth = read(&d, &rgba, &[2, 0, 1]);
    assert_eq!(truth.counts.agree, 16, "{:?}", truth.counts);
    let r = read(&d, &rgba, &[2, 1, 0]);
    assert_eq!(r.counts.mismatch_order, 16, "{:?}", r.counts);
    assert_eq!(r.groups.len(), 1);
    assert_eq!(r.groups[0].objects, ["object:101"]);
}

#[test]
fn a_label_in_front_that_the_report_drops_is_missing_whatever_its_size() {
    // A one-pixel white label (1) over a red surface (0) in a 100 x 100 frame, with no anchor: the
    // label rule puts it in front, so it must show. Dropped from the report, it is missing as a
    // whole, though its one pixel is under the cluster share.
    let rgba = [RED, WHITE];
    let mut d = frame(
        vec![fragment(0, 0, NONE_U32), fragment(1, 1, 0)],
        &rgba,
        pair(0, 1, 1, 4, 1),
        label_rows(0, &[(0, ROLE_FRONT)]),
    );
    (d.header.width, d.header.height) = (100, 100);
    d.header.window = [0, 0, 100, 100];
    let truth = read(&d, &rgba, &[1, 0]);
    assert_eq!(truth.counts.agree, 16, "{:?}", truth.counts);
    let label = &truth.footprints["object:101"];
    assert!(
        label.must.is_some() && label.presence.is_none(),
        "{label:?}"
    );
    // The surface under it may be hidden there, so it is not required.
    assert!(truth.footprints["object:100"].must.is_none());
    let r = read(&d, &rgba, &[0]);
    assert_eq!(r.counts.mismatch_presence, 16, "{:?}", r.counts);
    let label = &r.footprints["object:101"];
    assert_eq!(label.presence, Some("missing"), "{label:?}");
    let pixels = r.members.iter().filter(|m| **m > 0).count() as f64;
    assert!(pixels < Thresholds::default().cluster_share * 100.0 * 100.0);
}

#[test]
fn a_tie_region_shows_in_ties_png_where_it_is_also_mismatched() {
    // Red (0) and blue (1) cover a 4 x 4 frame whole, tied in a band the oracle cannot break, red
    // reported in front. At pixel (1, 1) the front is reported green: a colour mismatch there,
    // still a tie between strongly different colours.
    let rgba = [RED, BLUE];
    let one = frame(
        vec![fragment(0, 0, NONE_U32), fragment(1, 1, NONE_U32)],
        &rgba,
        pair(0, 1, 7, 3, 7),
        Vec::new(),
    );
    let (w, h) = (4u32, 4u32);
    let mut d = one.clone();
    (d.header.width, d.header.height, d.header.window) = (w, h, [0, 0, w, h]);
    let (mut covers, mut pairs, mut report) = (Vec::new(), Vec::new(), Report::new());
    for y in 0..h {
        for x in 0..w {
            covers.extend(one.covers.iter().map(|c| CoverRow { x, y, ..c.clone() }));
            pairs.extend(one.pairs.iter().map(|p| PairRow { x, y, ..p.clone() }));
            report.insert((x, y), pixel(&one, &rgba, &[0, 1], x, y));
        }
    }
    (d.covers, d.pairs) = (covers, pairs);
    report.get_mut(&(1, 1)).unwrap().colours[0] = [0, 255, 0, 255];
    let r = read_frame(&d, &BTreeMap::new(), &report, &Thresholds::default());
    let at = (w + 1) as usize;
    assert_eq!(r.counts.tie_band, 15 * 16, "{:?}", r.counts);
    assert_eq!(r.counts.mismatch_colour, 16, "{:?}", r.counts);
    assert!(r.members[at] > 0 && r.classes[at] == 4);
    assert_eq!(r.tie_regions.len(), 1, "{:?}", r.tie_regions);
    assert_eq!(r.tie_regions[0].pixels, 16);
    assert_eq!(r.ties, vec![1; 16]);
    let pair = &r.by_pair["object:100|object:101"];
    assert_eq!((pair.tie, pair.exact), (256, 0), "{pair:?}");
    assert_eq!((pair.decisive, pair.mismatch), (16, 16), "{pair:?}");
}
