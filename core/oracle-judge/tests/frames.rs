//! A frame's report read against the oracle: the core's own report agrees, and each defect planted
//! in it is read as what it is (an order, a colour, a coverage, a presence, part of an object or
//! the whole of it) at the strength the reading gives it, or as a hidden difference where it lies
//! behind an opaque front; and depth reads no band tests are counted apart.

#[path = "../../oracle/tests/common/mod.rs"]
mod common;
mod support;

use std::collections::HashSet;

use arachne_core::xf::Paint;
use arachne_oracle_judge::read::Reading;
use support::*;

fn assert_clean(r: &Reading) {
    let c = &r.counts;
    assert_eq!(c.mismatched(), 0, "{c:?} {:?}", r.groups);
    assert_eq!(c.excess_over, 0, "{c:?}");
    assert!(c.agree > 0 && c.excess_reads > 0, "{c:?}");
    assert_eq!(members(r), 0);
}

#[test]
fn the_core_s_own_report_of_two_sheets_agrees_at_every_sample() {
    let f = Frame::of(&[two_sheets()]);
    let r = f.read();
    assert_clean(&r);
    assert!(r.classes.contains(&1));
    // Each pixel's decisive samples, which sum to the frame's.
    let sum: u64 = r.decisive.iter().map(|v| *v as u64).sum();
    assert_eq!(sum, r.counts.decisive());
    assert!(r.decisive.iter().all(|v| *v <= 16) && r.decisive.contains(&16));
    // Each sheet is shown, must show, and may show; none is missing or extra.
    for id in ["probe-1", "probe-2"] {
        let fp = &r.footprints[id];
        assert!(
            fp.shown.is_some() && fp.must.is_some() && fp.may.is_some(),
            "{id}: {fp:?}"
        );
        assert!(fp.missing.is_none() && fp.extra.is_none(), "{id}: {fp:?}");
        assert_eq!(fp.presence, None, "{id}");
        assert!(r.by_object[id].decisive > 0, "{id}");
    }
}

#[test]
fn an_order_swap_over_a_region_is_an_order_mismatch_at_full_strength() {
    // Red behind blue, reported with red in front wherever both cover the pixel whole.
    let mut f = Frame::of(&[two_sheets()]);
    let n = f.plant(whole(2), |p| {
        for order in &mut p.rep.order {
            order.reverse();
        }
    });
    assert!(n > 20, "{n}");
    let r = f.read();
    let c = &r.counts;
    assert_eq!(c.mismatch_order, 16 * n as u64, "{c:?}");
    assert_eq!(c.mismatched(), c.mismatch_order, "{c:?}");
    assert_eq!(c.hidden_differences, 0);
    assert_eq!(members(&r), n);
    assert!(r.members.iter().all(|m| *m == 0 || *m == 255));
    let big = r.groups.iter().max_by_key(|g| g.pixels).unwrap();
    assert_eq!(
        (big.kind.as_str(), big.name.as_str(), big.peak),
        ("order", "mismatch", 255)
    );
    assert_eq!(big.objects, ["probe-1", "probe-2"]);
    assert!(r.classes.contains(&4));
}

#[test]
fn an_order_swap_behind_an_opaque_front_is_a_hidden_difference() {
    // Red, then green, behind a white sheet that covers both: green and red swapped behind it.
    let delta = sheets(&[
        Sheet {
            x: [-3.0, 3.0],
            y: [-2.0, 2.0],
            z: 0.0,
            rgba: RED,
        },
        Sheet {
            x: [-2.0, 2.0],
            y: [-1.5, 1.5],
            z: 0.5,
            rgba: GREEN,
        },
        Sheet {
            x: [-2.5, 2.5],
            y: [-1.8, 1.8],
            z: 1.0,
            rgba: WHITE,
        },
    ]);
    let clean = Frame::of(std::slice::from_ref(&delta));
    assert_clean(&clean.read());
    let mut f = Frame::of(&[delta]);
    let n = f.plant(whole(3), |p| {
        for order in &mut p.rep.order {
            order.swap(1, 2);
        }
    });
    assert!(n > 20, "{n}");
    let r = f.read();
    assert_eq!(r.counts.hidden_differences, 16 * n as u64, "{:?}", r.counts);
    assert_eq!(r.counts.mismatched(), 0, "{:?}", r.counts);
    assert_eq!(members(&r), 0);
    assert!(r.groups.is_empty());
}

#[test]
fn a_solid_reported_in_another_colour_is_a_colour_mismatch() {
    // Every pixel where the red sheet alone shows, reported green: geometry and order kept.
    let mut f = Frame::of(&[two_sheets()]);
    let n = f.plant(whole(1), |p| p.colours[0] = [0, 255, 0, 255]);
    assert!(n > 20, "{n}");
    let r = f.read();
    let c = &r.counts;
    assert_eq!(c.mismatch_colour, 16 * n as u64, "{c:?}");
    assert_eq!(c.mismatched(), c.mismatch_colour, "{c:?}");
    assert_eq!(members(&r), n);
    let big = r.groups.iter().max_by_key(|g| g.pixels).unwrap();
    assert_eq!(
        (big.kind.as_str(), big.name.as_str(), big.peak),
        ("colour", "colour", 255)
    );
    assert_eq!(big.objects, ["probe-1"]);
}

#[test]
fn a_gradient_reported_in_another_colour_is_outside_the_verdict() {
    // A square filled by a two-stop gradient, which the oracle does not compute: every pixel
    // reported green is counted outside, and is no mismatch.
    use common::*;
    let v = view(64, 64);
    let shape = path_shape(polygon(&[
        frame(&v, [8.0, 8.0]),
        frame(&v, [56.0, 8.0]),
        frame(&v, [56.0, 56.0]),
        frame(&v, [8.0, 56.0]),
    ]));
    let mut r = path(0, shape.key(), true, None);
    r.paint.fill = Paint::Two([RED, BLUE]);
    r.paint.gradient = Some([frame(&v, [8.0, 32.0]), frame(&v, [56.0, 32.0])]);
    let mut f = Frame::of(&[delta(1, Some(v), vec![shape], vec![r])]);
    let clean = f.read();
    assert_eq!(clean.counts.mismatched(), 0, "{:?}", clean.counts);
    assert!(clean.counts.colour_outside > 0);
    let n = f.plant(whole(1), |p| p.colours[0] = [0, 255, 0, 255]);
    assert!(n > 100, "{n}");
    let planted = f.read();
    assert_eq!(planted.counts.mismatched(), 0, "{:?}", planted.counts);
    assert_eq!(planted.counts.colour_outside, clean.counts.colour_outside);
    assert!(planted.counts.colour_outside >= 16 * n as u64);
    assert_eq!(members(&planted), 0);
}

#[test]
fn cell_bytes_outside_the_admitted_interval_are_members_at_255() {
    // The blue sheet's cell bytes reported at half wherever both sheets cover the pixel whole:
    // order kept, coverage wrong.
    let mut f = Frame::of(&[two_sheets()]);
    let n = f.plant(whole(2), |p| {
        let front = p.rep.order[0][0];
        p.rep.entries[front].cells = [128; 16];
    });
    assert!(n > 20, "{n}");
    let r = f.read();
    let c = &r.counts;
    assert_eq!(c.mismatch_coverage, 16 * n as u64, "{c:?}");
    assert_eq!(c.mismatched(), c.mismatch_coverage, "{c:?}");
    assert_eq!(members(&r), n);
    assert!(r.members.iter().all(|m| *m == 0 || *m == 255));
    let big = r.groups.iter().max_by_key(|g| g.pixels).unwrap();
    assert_eq!((big.kind.as_str(), big.peak), ("coverage", 255));
}

#[test]
fn a_paint_tie_agrees_in_paint_order_and_mismatches_in_the_other() {
    // Two flat squares, red then blue: the oracle ties them exactly, so paint order decides.
    use common::*;
    let v = view(64, 64);
    let square = |x0: f64, x1: f64| {
        path_shape(polygon(&[
            frame(&v, [x0, x0]),
            frame(&v, [x1, x0]),
            frame(&v, [x1, x1]),
            frame(&v, [x0, x1]),
        ]))
    };
    let (a, b) = (square(8.0, 40.0), square(24.0, 56.0));
    let mut ra = path(0, a.key(), true, None);
    ra.paint.fill = Paint::One(RED);
    let mut rb = path(1, b.key(), true, None);
    rb.paint.fill = Paint::One(BLUE);
    let mut f = Frame::of(&[delta(1, Some(v), vec![a, b], vec![ra, rb])]);
    let clean = f.read();
    assert_eq!(clean.counts.mismatched(), 0, "{:?}", clean.counts);
    assert!(clean.counts.tie_exact > 0, "{:?}", clean.counts);
    let n = f.plant(whole(2), |p| {
        for order in &mut p.rep.order {
            order.reverse();
        }
    });
    assert!(n > 20, "{n}");
    let r = f.read();
    assert_eq!(r.counts.mismatch_order, 16 * n as u64, "{:?}", r.counts);
    assert_eq!(members(&r), n);
}

#[test]
fn a_dropped_fragment_is_missing_and_one_shown_where_none_is_admitted_is_extra() {
    let front = 102;
    // The blue sheet dropped from the report everywhere.
    let mut f = Frame::of(&[two_sheets()]);
    let n = f.plant(
        |p| p.rep.entries.iter().any(|e| e.identity.0 == front),
        |p| {
            let gone: Vec<bool> = p
                .rep
                .entries
                .iter()
                .map(|e| e.identity.0 == front)
                .collect();
            remove_entries(p, |e| gone[e]);
        },
    );
    assert!(n > 20, "{n}");
    let r = f.read();
    let fp = &r.footprints["probe-2"];
    assert!(fp.shown.is_none() && fp.must.is_some(), "{fp:?}");
    assert_eq!(fp.missing, fp.must);
    assert_eq!(fp.presence, Some("missing"));
    assert!(r.counts.mismatch_presence > 0, "{:?}", r.counts);
    let big = r.groups.iter().max_by_key(|g| g.pixels).unwrap();
    assert_eq!((big.kind.as_str(), big.peak), ("presence", 255));
    // A blue triangle reported in front where the red sheet alone shows.
    let mut f = Frame::of(&[two_sheets()]);
    let n = f.plant(whole(1), |p| {
        let mut extra = p.rep.entries[0].clone();
        extra.identity = (front, 0, 3, 0);
        p.rep.entries.push(extra);
        p.colours.push([0, 0, 255, 255]);
        for order in &mut p.rep.order {
            order.insert(0, 1);
        }
        p.reads = None;
    });
    assert!(n > 20, "{n}");
    let r = f.read();
    // Where the oracle admits none of the blue sheet: the planted pixels away from its edge.
    let fp = &r.footprints["probe-2"];
    let extra = fp.extra.as_ref().map_or(0, |a| a.pixels);
    assert!(extra > n as u64 / 2 && extra <= n as u64, "{n} {fp:?}");
    assert!(fp.missing.is_none(), "{fp:?}");
    // Shown where it may be too: extra in part, not as a whole.
    assert_eq!(fp.presence, None);
    assert!(r.counts.mismatch_presence >= 16 * extra, "{:?}", r.counts);
    assert_eq!(r.counts.mismatched(), r.counts.mismatch_presence);
}

#[test]
fn presence_reads_the_object_whole_beside_where_it_is_wrong() {
    let front = 102;
    // The blue sheet dropped at every other pixel: missing there, shown elsewhere.
    let mut f = Frame::of(&[two_sheets()]);
    let n = f.plant(
        |p| (p.rep.x + p.rep.y) % 2 == 0 && p.rep.entries.iter().any(|e| e.identity.0 == front),
        |p| {
            let gone: Vec<bool> = p
                .rep
                .entries
                .iter()
                .map(|e| e.identity.0 == front)
                .collect();
            remove_entries(p, |e| gone[e]);
        },
    );
    assert!(n > 10, "{n}");
    let r = f.read();
    let fp = &r.footprints["probe-2"];
    assert!(fp.missing.is_some() && fp.shown.is_some(), "{fp:?}");
    assert_eq!(fp.presence, None);
    // The blue sheet dropped everywhere and shown only where the oracle admits none of it.
    let mut f = Frame::of(&[two_sheets()]);
    let blue: HashSet<u32> =
        f.d.fragments
            .iter()
            .filter(|g| g.object == front)
            .map(|g| g.id)
            .collect();
    let may: HashSet<(u32, u32)> =
        f.d.covers
            .iter()
            .filter(|c| blue.contains(&c.fragment))
            .map(|c| (c.x, c.y))
            .collect();
    f.plant(
        |_| true,
        |p| {
            let gone: Vec<bool> = p
                .rep
                .entries
                .iter()
                .map(|e| e.identity.0 == front)
                .collect();
            remove_entries(p, |e| gone[e]);
        },
    );
    let n = f.plant(
        |p| whole(1)(p) && !may.contains(&(p.rep.x, p.rep.y)),
        |p| {
            let mut extra = p.rep.entries[0].clone();
            extra.identity = (front, 0, 3, 0);
            p.rep.entries.push(extra);
            p.colours.push([0, 0, 255, 255]);
            for order in &mut p.rep.order {
                order.insert(0, 1);
            }
        },
    );
    assert!(n > 20, "{n}");
    let r = f.read();
    let fp = &r.footprints["probe-2"];
    assert_eq!(
        fp.extra.as_ref().map(|a| a.pixels),
        Some(n as u64),
        "{fp:?}"
    );
    assert_eq!(fp.presence, Some("extra"), "{fp:?}");
}

#[test]
fn an_order_swap_of_fragments_whose_colour_is_not_computed_is_at_full_strength() {
    // Two flat squares filled by one gradient, which the oracle does not compute, tied exactly
    // and reported in the other paint order. Their reported colours are equal where they
    // overlap; nothing says the swap is faint, so each member is at 255.
    use common::*;
    let v = view(64, 64);
    let square = |x0: f64, x1: f64| {
        path_shape(polygon(&[
            frame(&v, [x0, x0]),
            frame(&v, [x1, x0]),
            frame(&v, [x1, x1]),
            frame(&v, [x0, x1]),
        ]))
    };
    let (a, b) = (square(8.0, 40.0), square(24.0, 56.0));
    let mut records = vec![path(0, a.key(), true, None), path(1, b.key(), true, None)];
    for r in &mut records {
        r.paint.fill = Paint::Two([RED, BLUE]);
        r.paint.gradient = Some([frame(&v, [8.0, 32.0]), frame(&v, [56.0, 32.0])]);
    }
    let mut f = Frame::of(&[delta(1, Some(v), vec![a, b], records)]);
    let clean = f.read();
    assert_eq!(clean.counts.mismatched(), 0, "{:?}", clean.counts);
    let n = f.plant(whole(2), |p| {
        for order in &mut p.rep.order {
            order.reverse();
        }
    });
    assert!(n > 20, "{n}");
    let r = f.read();
    assert_eq!(r.counts.mismatch_order, 16 * n as u64, "{:?}", r.counts);
    assert_eq!(members(&r), n);
    assert!(
        r.members.iter().all(|m| *m == 0 || *m == 255),
        "{:?}",
        r.members
            .iter()
            .filter(|m| **m > 0 && **m < 255)
            .collect::<Vec<_>>()
    );
}

#[test]
fn depth_reads_no_band_tests_are_counted_apart() {
    // The red sheet's entry renamed to an object the stream lacks wherever it alone shows: its
    // reads are still made, and no band tests them.
    let mut f = Frame::of(&[two_sheets()]);
    let clean = f.read().counts;
    let n = f.plant(whole(1), |p| p.rep.entries[0].identity.0 = 999);
    assert!(n > 20, "{n}");
    let c = f.read().counts;
    assert_eq!(
        c.excess_reads + c.excess_untested,
        clean.excess_reads + clean.excess_untested,
        "{clean:?} {c:?}"
    );
    assert!(
        c.excess_untested >= clean.excess_untested + 16 * n as u64,
        "{clean:?} {c:?}"
    );
}

#[test]
fn coincident_sheets_are_tied_pair_by_pair() {
    // A red and a blue sheet in one plane, overlapping: wherever both cover a sample the oracle
    // ties them exactly, so paint order decides, and the pair's counts say so.
    let delta = sheets(&[
        Sheet {
            x: [-3.0, 1.0],
            y: [-2.0, 2.0],
            z: 0.0,
            rgba: RED,
        },
        Sheet {
            x: [-1.0, 3.0],
            y: [-2.0, 2.0],
            z: 0.0,
            rgba: BLUE,
        },
    ]);
    let f = Frame::of(&[delta]);
    let r = f.read();
    let both = f.report.values().filter(|p| whole(2)(p)).count() as u64;
    assert!(both > 20, "{both}");
    let pair = r
        .by_pair
        .get("probe-1|probe-2")
        .unwrap_or_else(|| panic!("{:?} {:?}", r.by_pair, r.counts));
    assert!(pair.tie >= 16 * both, "{pair:?} {:?}", r.counts);
    assert!(
        pair.exact >= 16 * both && pair.exact <= pair.tie,
        "{pair:?}"
    );
    assert_eq!(pair.mismatch, 0, "{pair:?}");
}
