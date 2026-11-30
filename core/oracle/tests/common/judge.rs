//! A report judged against the oracle's decisions at one sample, by the rules `FORMAT.md` states
//! for a reader: presence and cell bytes from `COVR`, the order from `PAIR`'s edges by
//! `cycle_rank@2`, a fragment's `truth_unable` from its own `BAND` status, a label's place from
//! `LABL`, and the named findings (`zero_alpha_fragment`, `invisible_registry_offer`,
//! `label_plate_model`). It recomputes nothing: depth, ties and
//! qualification are the oracle's facts, read here.
//!
//! The one judge: the crate's tests read it here, and the judging program
//! (`core/oracle-judge`) shares this file by path. A frame's decisions are read through an
//! [`Index`] of its rows by pixel, built once ([`Index::new`]) for a program that judges every
//! pixel, or for the one pixel a test reads ([`judge`]). Beside the verdict it says which
//! fragments a mismatch is about ([`about`]), and it holds the soundness test of a read against
//! its band ([`check_read`], [`check_own`]).
#![allow(dead_code)]

use std::collections::HashMap;

use arachne_oracle::order::{Edges, admissible};
use arachne_oracle::out::{
    AxisBandRow, BandRow, CoverRow, Decisions, FLAG_UNBOUNDED, FLAG_ZERO_ALPHA, Fragment,
    LABEL_UNABLE, LabelRow, NONE_U32, PairRow, PixelColour, ROLE_ALPHA_STRADDLE, ROLE_ANCHOR,
    ROLE_FRONT, ROLE_KIND_UNKNOWN, ROLE_OPEN,
};

/// A fragment's identity as a report names it: `(object, part, layer, sub)`.
pub type Identity = (u32, u32, u8, u32);

/// One reported fragment at a pixel: its identity and its cell bytes at each sample.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub identity: Identity,
    pub cells: [u8; 16],
}

/// What a report says of one pixel: its fragments, and at each sample those covering it, front
/// first (indices into `entries`).
#[derive(Clone, Debug, PartialEq)]
pub struct Reported {
    pub x: u32,
    pub y: u32,
    pub entries: Vec<Entry>,
    pub order: Vec<Vec<usize>>,
}

/// A sample's verdict.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Verdict {
    Agree,
    /// `mismatch`, with the name it is counted under (`mismatch` where none).
    Mismatch(&'static str),
    /// `label_rule_open`: its pair cause and class cause codes (`LABL`).
    Open(u8, u8),
    /// `truth_unable`, by name.
    Unable(&'static str),
}

impl Verdict {
    pub fn word(&self) -> String {
        match self {
            Verdict::Agree => "agreement".into(),
            Verdict::Mismatch(n) => format!("mismatch:{n}"),
            Verdict::Open(p, c) => format!("label_rule_open:{p}:{c}"),
            Verdict::Unable(n) => format!("truth_unable:{n}"),
        }
    }
}

/// The oracle's fragment for each identity, and the zero-alpha ones apart.
pub fn ids(d: &Decisions) -> (HashMap<Identity, u32>, HashMap<Identity, u32>) {
    let (mut live, mut zero) = (HashMap::new(), HashMap::new());
    for f in &d.fragments {
        let key = (f.object, f.part, f.layer, f.sub);
        if f.flags & FLAG_ZERO_ALPHA != 0 {
            zero.insert(key, f.id);
        } else {
            live.insert(key, f.id);
        }
    }
    (live, zero)
}

/// A frame's rows by pixel: each section's rows at a pixel in the file's order, and the
/// fragments' identities and unbounded fragments apart. Built once, it lets every sample be read
/// without scanning the frame's rows again.
pub struct Index<'a> {
    pub d: &'a Decisions,
    /// The oracle's fragment for each identity, and the zero-alpha ones apart ([`ids`]).
    pub live: HashMap<Identity, u32>,
    pub zero: HashMap<Identity, u32>,
    /// The unbounded fragments (`FRAG` flag bit 0): `truth_unable` at every sample of their box.
    pub unbounded: Vec<&'a Fragment>,
    rows: HashMap<(u32, u32), Rows>,
}

/// One pixel's rows of each section, as indices into it.
#[derive(Default)]
struct Rows {
    covers: Vec<u32>,
    bands: Vec<u32>,
    axis: Vec<u32>,
    pairs: Vec<u32>,
    labels: Vec<u32>,
    colours: Vec<u32>,
}

impl<'a> Index<'a> {
    /// Every pixel's rows.
    pub fn new(d: &'a Decisions) -> Index<'a> {
        Index::build(d, None)
    }

    /// The rows of pixel `(x, y)` alone.
    pub fn of_pixel(d: &'a Decisions, x: u32, y: u32) -> Index<'a> {
        Index::build(d, Some((x, y)))
    }

    fn build(d: &'a Decisions, only: Option<(u32, u32)>) -> Index<'a> {
        fn add<T>(
            rows: &mut HashMap<(u32, u32), Rows>,
            only: Option<(u32, u32)>,
            items: &[T],
            at: impl Fn(&T) -> (u32, u32),
            field: impl Fn(&mut Rows) -> &mut Vec<u32>,
        ) {
            for (i, item) in items.iter().enumerate() {
                let p = at(item);
                if only.is_none_or(|o| o == p) {
                    field(rows.entry(p).or_default()).push(i as u32);
                }
            }
        }
        let (live, zero) = ids(d);
        let mut rows = HashMap::new();
        add(
            &mut rows,
            only,
            &d.covers,
            |r| (r.x, r.y),
            |r| &mut r.covers,
        );
        add(&mut rows, only, &d.bands, |r| (r.x, r.y), |r| &mut r.bands);
        add(
            &mut rows,
            only,
            &d.axis_bands,
            |r| (r.x, r.y),
            |r| &mut r.axis,
        );
        add(&mut rows, only, &d.pairs, |r| (r.x, r.y), |r| &mut r.pairs);
        add(
            &mut rows,
            only,
            &d.labels,
            |r| (r.x, r.y),
            |r| &mut r.labels,
        );
        add(
            &mut rows,
            only,
            &d.pixel_colours,
            |r| (r.x, r.y),
            |r| &mut r.colours,
        );
        Index {
            d,
            live,
            zero,
            unbounded: d
                .fragments
                .iter()
                .filter(|f| f.flags & FLAG_UNBOUNDED != 0)
                .collect(),
            rows,
        }
    }

    fn at(&self, x: u32, y: u32) -> Option<&Rows> {
        self.rows.get(&(x, y))
    }

    /// The pixels that hold a row of any section.
    pub fn pixels(&self) -> impl Iterator<Item = (u32, u32)> {
        self.rows.keys().copied()
    }

    /// `COVR`'s rows at the pixel.
    pub fn covers(&self, x: u32, y: u32) -> impl Iterator<Item = &'a CoverRow> {
        let d = self.d;
        let at = self.at(x, y).map_or(&[][..], |r| &r.covers[..]);
        at.iter().map(move |&i| &d.covers[i as usize])
    }

    /// `BAND`'s rows at the pixel.
    pub fn bands(&self, x: u32, y: u32) -> impl Iterator<Item = &'a BandRow> {
        let d = self.d;
        let at = self.at(x, y).map_or(&[][..], |r| &r.bands[..]);
        at.iter().map(move |&i| &d.bands[i as usize])
    }

    /// `AXBD`'s rows at the pixel.
    pub fn axis_bands(&self, x: u32, y: u32) -> impl Iterator<Item = &'a AxisBandRow> {
        let d = self.d;
        let at = self.at(x, y).map_or(&[][..], |r| &r.axis[..]);
        at.iter().map(move |&i| &d.axis_bands[i as usize])
    }

    /// `PAIR`'s rows at sample `s` of the pixel.
    pub fn pairs(&self, x: u32, y: u32, s: usize) -> impl Iterator<Item = &'a PairRow> {
        let d = self.d;
        let at = self.at(x, y).map_or(&[][..], |r| &r.pairs[..]);
        at.iter()
            .map(move |&i| &d.pairs[i as usize])
            .filter(move |p| p.sample as usize == s)
    }

    /// `LABL`'s rows at sample `s` of the pixel.
    pub fn labels(&self, x: u32, y: u32, s: usize) -> impl Iterator<Item = &'a LabelRow> {
        let d = self.d;
        let at = self.at(x, y).map_or(&[][..], |r| &r.labels[..]);
        at.iter()
            .map(move |&i| &d.labels[i as usize])
            .filter(move |r| r.sample as usize == s)
    }

    /// `COLP`'s rows at the pixel.
    pub fn pixel_colours(&self, x: u32, y: u32) -> impl Iterator<Item = &'a PixelColour> {
        let d = self.d;
        let at = self.at(x, y).map_or(&[][..], |r| &r.colours[..]);
        at.iter().map(move |&i| &d.pixel_colours[i as usize])
    }
}

/// Which of `PAIR`'s edge sets an order is read against.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Set {
    /// `edges`: the admissible orders.
    Edges,
    /// `offered`: with the records that paint nothing offered too.
    Offered,
    /// `plate`: the plate model's orders.
    Plate,
}

/// `PAIR`'s rows at a sample in `set`: each pair's bits, label and the provenance of its strong
/// edges (the plate model's read in the scenarios `edges`' are).
fn edges_of(ix: &Index, x: u32, y: u32, s: usize, set: Set) -> HashMap<(u32, u32), (u8, u8, u8)> {
    ix.pairs(x, y, s)
        .map(|p| {
            let bits = match set {
                Set::Edges => p.edges,
                Set::Offered => p.offered,
                Set::Plate => p.plate,
            };
            let provenance = match set {
                Set::Offered => p.offered_provenance,
                Set::Edges | Set::Plate => p.provenance,
            };
            ((p.a, p.b), (bits, p.label, provenance))
        })
        .collect()
}

fn edges(bits: u8) -> Edges {
    Edges {
        weak: bits & 1 != 0,
        a_front: bits & 2 != 0,
        b_front: bits & 4 != 0,
    }
}

/// Whether `order` (fragment ids, front first) is admissible over its own fragments by `PAIR`'s
/// `set`.
fn admits(ix: &Index, x: u32, y: u32, s: usize, order: &[u32], set: Set) -> Option<bool> {
    let d = ix.d;
    let table = edges_of(ix, x, y, s, set);
    let mut present: Vec<usize> = order.iter().map(|f| *f as usize).collect();
    present.sort();
    let frag = |i: usize| &d.fragments[i];
    let paint = |i: usize| (frag(i).entry, frag(i).sub);
    let missing = std::cell::Cell::new(false);
    let edge = |i: usize, j: usize| {
        let (a, b) = (present[i] as u32, present[j] as u32);
        match table.get(&(a, b)) {
            Some((bits, _, provenance)) => (edges(*bits), *provenance),
            None => {
                missing.set(true);
                (Edges::ALL, 0)
            }
        }
    };
    let order: Vec<usize> = order.iter().map(|f| *f as usize).collect();
    let r = admissible(&present, &paint, &edge, &order);
    assert!(
        !missing.get(),
        "a pair of present fragments has no PAIR row"
    );
    r
}

/// Whether `order` is one of the label rule's orders at the sample, from the reported order of
/// the others: each label immediately behind the rearmost of its anchors there, else in front;
/// labels at one place, and a label's own fragments, in paint order. A kind-unknown fragment is
/// read as an anchor and not, for each label apart, so a label may stand behind any fragment it
/// may read as an anchor with no anchor read behind it: each label's place is decided on its own,
/// with no enumeration of the readings, however many they are.
fn label_order_admitted(ix: &Index, x: u32, y: u32, s: usize, order: &[u32]) -> bool {
    label_places(ix, x, y, s, order).is_ok()
}

/// [`label_order_admitted`], saying why not: `Err(Some(label))` for the first label whose place
/// in the report no reading admits, `Err(None)` where each label's place is admitted and the
/// order they make is not (labels at one place, or a label's own fragments, out of paint order).
fn label_places(ix: &Index, x: u32, y: u32, s: usize, order: &[u32]) -> Result<(), Option<u32>> {
    let d = ix.d;
    let frag = |i: u32| &d.fragments[i as usize];
    let others: Vec<u32> = order
        .iter()
        .copied()
        .filter(|f| frag(*f).label == NONE_U32)
        .collect();
    let mut labels: Vec<u32> = order
        .iter()
        .map(|f| frag(*f).label)
        .filter(|l| *l != NONE_U32)
        .collect();
    labels.sort();
    labels.dedup();
    // The rows of the labels and fragments the order holds: no other is present (§7).
    let rows: Vec<_> = ix
        .labels(x, y, s)
        .filter(|r| labels.contains(&r.label) && others.contains(&r.fragment))
        .collect();
    let role = |l: u32, f: u32| {
        rows.iter()
            .find(|r| r.label == l && r.fragment == f)
            .map(|r| r.role)
    };
    let mut placed: Vec<(usize, (u32, u32), u32)> = Vec::new();
    for &l in &labels {
        // Its place in the report: the others in front of its first fragment.
        let first = order.iter().position(|f| frag(*f).label == l).unwrap();
        let place = order[..first]
            .iter()
            .filter(|f| frag(**f).label == NONE_U32)
            .count();
        // Behind its rearmost anchor, or a kind-unknown fragment behind that read as one.
        let anchored = others
            .iter()
            .rposition(|f| role(l, *f) == Some(ROLE_ANCHOR))
            .map_or(0, |i| i + 1);
        let may = place == anchored
            || (place > anchored && role(l, others[place - 1]) == Some(ROLE_KIND_UNKNOWN));
        if !may {
            return Err(Some(l));
        }
        for &f in order.iter().filter(|f| frag(**f).label == l) {
            placed.push((place, (frag(f).entry, frag(f).sub), f));
        }
    }
    // Front first: by place, then the later painted first.
    placed.sort_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
    let mut full = Vec::new();
    let mut k = 0;
    for (i, f) in others.iter().enumerate() {
        while k < placed.len() && placed[k].0 == i {
            full.push(placed[k].2);
            k += 1;
        }
        full.push(*f);
    }
    full.extend(placed[k..].iter().map(|p| p.2));
    if full == order { Ok(()) } else { Err(None) }
}

/// Whether the labels among `present` stand in front of every other fragment at sample `s` of
/// the pixel by the label rule, determinately: no `LABL` row of theirs against a fragment present
/// there says anything but [`ROLE_FRONT`], so no anchor puts one behind and no kind-unknown
/// reading may, and among themselves they stand in paint order. False where `present` holds no
/// label.
pub fn labels_in_front(ix: &Index, x: u32, y: u32, s: usize, present: &[u32]) -> bool {
    let d = ix.d;
    let labels: Vec<u32> = present
        .iter()
        .map(|f| d.fragments[*f as usize].label)
        .filter(|l| *l != NONE_U32)
        .collect();
    !labels.is_empty()
        && ix
            .labels(x, y, s)
            .filter(|r| labels.contains(&r.label) && present.contains(&r.fragment))
            .all(|r| r.role == ROLE_FRONT)
}

/// `BAND`'s name for a status that leaves its fragment `truth_unable` whatever is read with it:
/// 2 `band_unbounded` and 4 `pivot_unknown`, each by fragment (§6, §2). A `curve_recut` read (3)
/// is unable only where a pair reads it, which its `PAIR` label says.
fn unable_status(status: u8) -> Option<&'static str> {
    match status {
        2 => Some("band_unbounded"),
        4 => Some("pivot_unknown"),
        _ => None,
    }
}

/// The verdict at sample `s` of the reported pixel, its rows indexed for that pixel alone.
pub fn judge(d: &Decisions, rep: &Reported, s: usize) -> Verdict {
    judge_at(&Index::of_pixel(d, rep.x, rep.y), rep, s)
}

/// The verdict at sample `s` of the reported pixel, read through `ix`.
pub fn judge_at(ix: &Index, rep: &Reported, s: usize) -> Verdict {
    let d = ix.d;
    let (x, y) = (rep.x, rep.y);
    // An unbounded fragment may stand anywhere: it is `truth_unable` at every sample of its box,
    // the window, whatever the report holds there (FORMAT `flags` bit 0, §6). It has no rows, so
    // no report can show it absent.
    let inside =
        |b: [i32; 4]| (b[0]..b[2]).contains(&(x as i32)) && (b[1]..b[3]).contains(&(y as i32));
    if ix
        .unbounded
        .iter()
        .any(|f| f.flags & FLAG_UNBOUNDED != 0 && inside(f.bbox))
    {
        return Verdict::Unable("band_unbounded");
    }
    let (live, zero) = (&ix.live, &ix.zero);
    let rows: Vec<_> = ix.covers(x, y).collect();
    let cover_of = |f: u32| rows.iter().find(|c| c.fragment == f);
    // Presence and cell bytes.
    let mut reported: Vec<Option<u32>> = Vec::new();
    for e in &rep.entries {
        let f = live.get(&e.identity).copied();
        if e.cells[s] > 0 {
            let Some(f) = f else {
                return Verdict::Mismatch(if zero.contains_key(&e.identity) {
                    "zero_alpha_fragment"
                } else {
                    "mismatch"
                });
            };
            // Its own key's status at the sample: a fragment with no key bounded is
            // `truth_unable` there, whether or not it makes a pair (§6).
            let own = ix
                .bands(x, y)
                .find(|b| (b.x, b.y, b.fragment, b.which) == (x, y, f, 0));
            if let Some(name) = own.and_then(|b| unable_status(b.status[s])) {
                return Verdict::Unable(name);
            }
            let Some(c) = cover_of(f) else {
                return Verdict::Mismatch("mismatch");
            };
            if c.cover[s] == 0 || e.cells[s] < c.cell_lo[s] || e.cells[s] > c.cell_hi[s] {
                return Verdict::Mismatch("mismatch");
            }
        }
        reported.push(f);
    }
    for c in &rows {
        let shown = rep
            .entries
            .iter()
            .zip(&reported)
            .any(|(e, f)| *f == Some(c.fragment) && e.cells[s] > 0);
        if c.cover[s] == 1 && !shown {
            return Verdict::Mismatch("mismatch");
        }
    }
    // The order: of the fragments reported present at the sample, each once (§7).
    let mut listed: Vec<usize> = rep.order[s]
        .iter()
        .copied()
        .filter(|&e| rep.entries[e].cells[s] > 0)
        .collect();
    listed.sort();
    let present: Vec<usize> = (0..rep.entries.len())
        .filter(|&e| rep.entries[e].cells[s] > 0)
        .collect();
    if listed != present {
        return Verdict::Mismatch("mismatch");
    }
    let order: Vec<u32> = rep.order[s]
        .iter()
        .filter(|&&e| rep.entries[e].cells[s] > 0)
        .map(|&e| reported[e].unwrap())
        .collect();
    let table = edges_of(ix, x, y, s, Set::Edges);
    // A pair `truth_unable` at the sample is named by its fragments' reads there: the class of
    // the first status among them that states no bound (§6). Only a pair of fragments the report
    // holds present is present (§7): an `Either` one it leaves out is in no pair.
    let unable_pairs: Vec<(u32, u32)> = table
        .iter()
        .filter(|&(&(a, b), &(_, label, _))| {
            label == LABEL_UNABLE && order.contains(&a) && order.contains(&b)
        })
        .map(|(&pair, _)| pair)
        .collect();
    let unable: Vec<u32> = unable_pairs.iter().flat_map(|&(a, b)| [a, b]).collect();
    if !unable.is_empty() {
        // A pair's reads: its fragments' own rows, and their axis rows against each other.
        let status_of = |st: u8| {
            ix.bands(x, y)
                .any(|r| (r.x, r.y) == (x, y) && unable.contains(&r.fragment) && r.status[s] == st)
                || ix.axis_bands(x, y).any(|r| {
                    (r.x, r.y) == (x, y)
                        && (unable_pairs.contains(&(r.fragment, r.against))
                            || unable_pairs.contains(&(r.against, r.fragment)))
                        && r.status[s] == st
                })
        };
        let name = [
            (2, "band_unbounded"),
            (3, "curve_recut"),
            (4, "pivot_unknown"),
        ]
        .into_iter()
        .find(|&(st, _)| status_of(st))
        .map_or("truth_unable", |(_, n)| n);
        return Verdict::Unable(name);
    }
    let has_label = order
        .iter()
        .any(|f| d.fragments[*f as usize].label != NONE_U32);
    if !has_label {
        return match admits(ix, x, y, s, &order, Set::Edges) {
            Some(true) => Verdict::Agree,
            None => Verdict::Unable("completion_bound"),
            Some(false) if admits(ix, x, y, s, &order, Set::Offered) == Some(true) => {
                Verdict::Mismatch("invisible_registry_offer")
            }
            Some(false) => Verdict::Mismatch("mismatch"),
        };
    }
    // The label rule's rows of the fragments the report holds present, likewise.
    let lrows: Vec<_> = ix
        .labels(x, y, s)
        .filter(|r| {
            (r.x, r.y, r.sample as usize) == (x, y, s)
                && order.contains(&r.fragment)
                && order
                    .iter()
                    .any(|f| d.fragments[*f as usize].label == r.label)
        })
        .collect();
    if let Some(r) = lrows.iter().find(|r| r.role == ROLE_OPEN) {
        return Verdict::Open(r.pair_cause, r.class_cause);
    }
    if lrows.iter().any(|r| r.role == ROLE_ALPHA_STRADDLE) {
        return Verdict::Unable("label_alpha_straddle");
    }
    let others: Vec<u32> = order
        .iter()
        .copied()
        .filter(|f| d.fragments[*f as usize].label == NONE_U32)
        .collect();
    let Some(ordinary) = admits(ix, x, y, s, &others, Set::Edges) else {
        return Verdict::Unable("completion_bound");
    };
    if ordinary && label_order_admitted(ix, x, y, s, &order) {
        return Verdict::Agree;
    }
    // Outside the label rule's orders. The plate model's orders are those `PAIR`'s `plate`
    // relations admit, the label's pairs included; an undetermined one (`0`) admits none, so no
    // order is named there. Past the completion bound the mismatch is certain and its
    // name is not.
    match admits(ix, x, y, s, &order, Set::Plate) {
        Some(true) => Verdict::Mismatch("label_plate_model"),
        _ => Verdict::Mismatch("mismatch"),
    }
}

/// What a mismatch at a sample is about: each fragment or pair of fragments the oracle's decisions
/// do not admit as the report holds them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum About {
    /// A reported fragment (an index into the report's entries) present at the sample where the
    /// oracle admits none of it: no fragment of its identity, no row at the pixel, or absent at
    /// the sample.
    Extra(usize),
    /// A fragment the oracle has covering the sample for certain that the report does not show.
    Missing(u32),
    /// A reported fragment present at the sample, its cell bytes outside the bytes the oracle
    /// admits there: the entry, and the oracle's fragment.
    Coverage(usize, u32),
    /// Two fragments the report orders as no admitted order may: the one reported in front first.
    Order(u32, u32),
    /// A label the report places where no reading of the label rule (`LABL`) admits it: its first
    /// fragment in the report.
    Label(u32),
    /// The order is not admitted and no pair or label alone says why: the report lists the
    /// sample's fragments inconsistently, a cycle's rank decides it, or labels each in an
    /// admitted place stand out of paint order.
    Unnamed,
}

/// Whether `PAIR`'s edges at sample `s` of the pixel admit fragment `a` in front of fragment `b`:
/// a strong edge of `a` in front, or the weak edge where `a` is the later painted (paint order:
/// the later in the order, then the higher `sub`). `None` where the edges do not say: the pair
/// has no row, its label is `truth_unable`, or either fragment belongs to a label (whose place
/// the label rule decides, not `PAIR`).
pub fn admits_front(ix: &Index, x: u32, y: u32, s: usize, a: u32, b: u32) -> Option<bool> {
    let (lo, hi) = (a.min(b), a.max(b));
    front_by(
        ix.d,
        ix.pairs(x, y, s).find(|p| (p.a, p.b) == (lo, hi)),
        a,
        b,
    )
}

/// [`admits_front`] read from the pair's row `p`, if it has one.
fn front_by(d: &Decisions, p: Option<&PairRow>, a: u32, b: u32) -> Option<bool> {
    let (fa, fb) = (&d.fragments[a as usize], &d.fragments[b as usize]);
    if fa.label != NONE_U32 || fb.label != NONE_U32 {
        return None;
    }
    let p = p?;
    if p.label == LABEL_UNABLE {
        return None;
    }
    let strong = if a < b { p.edges & 2 } else { p.edges & 4 };
    Some(strong != 0 || (p.edges & 1 != 0 && (fa.entry, fa.sub) > (fb.entry, fb.sub)))
}

/// Whether the orders admitted at sample `s` of the pixel over the fragments `present` are
/// decided pair by pair: none of them belongs to a label, [`admits_front`] says of every pair,
/// and no three of them stand in a ring whose edges each admit one in front of the next. Then
/// every completion is one order and its rank (`cycle_rank@2`) is that order, so a fragment is in
/// front of another in every admitted order exactly when the edges admit the other in front of
/// it in none. Where it is not, a cycle's rank may put any of them anywhere.
pub fn resolved(ix: &Index, x: u32, y: u32, s: usize, present: &[u32]) -> bool {
    let rows: HashMap<(u32, u32), &PairRow> = ix.pairs(x, y, s).map(|p| ((p.a, p.b), p)).collect();
    let n = present.len();
    let mut front = vec![vec![false; n]; n];
    for (i, &a) in present.iter().enumerate() {
        for (j, &b) in present.iter().enumerate() {
            if i == j {
                continue;
            }
            let row = rows.get(&(a.min(b), a.max(b))).copied();
            match front_by(ix.d, row, a, b) {
                Some(v) => front[i][j] = v,
                None => return false,
            }
        }
    }
    !(0..n).any(|i| (0..n).any(|j| front[i][j] && (0..n).any(|k| front[j][k] && front[k][i])))
}

/// Every reason the oracle does not admit what the report holds at sample `s`, for a sample
/// [`judge_at`] reads as a mismatch: each reported fragment present there that the oracle admits
/// none of or whose cell bytes it does not admit, each fragment it has there for certain that the
/// report lacks, each pair of fragments of no label, both admitted present, that the report
/// orders against the pair's edges, and each label the report places outside the label rule's
/// orders. Where none of these explains a mismatch, [`About::Unnamed`].
pub fn about(ix: &Index, rep: &Reported, s: usize) -> Vec<About> {
    let d = ix.d;
    let (x, y) = (rep.x, rep.y);
    let rows: Vec<_> = ix.covers(x, y).collect();
    let mut out = Vec::new();
    let mut ids: Vec<Option<u32>> = Vec::new();
    for (e, en) in rep.entries.iter().enumerate() {
        let f = ix.live.get(&en.identity).copied();
        ids.push(f);
        if en.cells[s] == 0 {
            continue;
        }
        let row = f.and_then(|f| rows.iter().find(|c| c.fragment == f));
        match (f, row) {
            (Some(f), Some(c)) if c.cover[s] != 0 => {
                if en.cells[s] < c.cell_lo[s] || en.cells[s] > c.cell_hi[s] {
                    out.push(About::Coverage(e, f));
                }
            }
            _ => out.push(About::Extra(e)),
        }
    }
    for c in &rows {
        let shown = rep
            .entries
            .iter()
            .zip(&ids)
            .any(|(en, f)| *f == Some(c.fragment) && en.cells[s] > 0);
        if c.cover[s] == 1 && !shown {
            out.push(About::Missing(c.fragment));
        }
    }
    let present: Vec<usize> = (0..rep.entries.len())
        .filter(|&e| rep.entries[e].cells[s] > 0)
        .collect();
    let mut listed: Vec<usize> = rep.order[s]
        .iter()
        .copied()
        .filter(|&e| rep.entries[e].cells[s] > 0)
        .collect();
    listed.sort();
    if present != listed {
        out.push(About::Unnamed);
        return out;
    }
    let extra = |e: usize| out.contains(&About::Extra(e));
    let full: Vec<u32> = rep.order[s]
        .iter()
        .filter(|&&e| rep.entries[e].cells[s] > 0 && !extra(e))
        .filter_map(|&e| ids[e])
        .collect();
    let order: Vec<u32> = full
        .iter()
        .copied()
        .filter(|f| d.fragments[*f as usize].label == NONE_U32)
        .collect();
    let mut found = Vec::new();
    for (i, &a) in order.iter().enumerate() {
        for &b in &order[i + 1..] {
            if admits_front(ix, x, y, s, a, b) == Some(false) {
                found.push(About::Order(a, b));
            }
        }
    }
    // A label's place is the label rule's, read from `LABL` apart from `PAIR`: the label whose
    // place no reading admits, else unnamed.
    if full.len() > order.len() {
        match label_places(ix, x, y, s, &full) {
            Ok(()) => {}
            Err(Some(l)) => {
                let f = full
                    .iter()
                    .copied()
                    .find(|f| d.fragments[*f as usize].label == l);
                found.extend(f.map(About::Label));
            }
            Err(None) => found.push(About::Unnamed),
        }
    }
    out.extend(found);
    if out.is_empty() {
        out.push(About::Unnamed);
    }
    out
}

/// The checks of one read against one oracle band row at sample `s` (contract §6, the soundness
/// test of `R`): the core's error bound at most `R`, its key within `2R` of the oracle's, and a
/// key of `−∞` equal. `None` where the row is not bounded there.
pub fn check_read(depth: f64, err: f64, band: &BandRow, s: usize) -> Option<&'static str> {
    if band.status[s] != 1 {
        return None;
    }
    let (o, r) = (band.o[s], band.r[s]);
    if o == f64::NEG_INFINITY || depth == f64::NEG_INFINITY {
        return (depth != o).then_some("a key of -inf not equal");
    }
    // A NaN on either side is an excess too.
    let within = |v: f64, bound: f64| v.partial_cmp(&bound).is_some_and(|c| c.is_le());
    if !within(err, r) {
        return Some("err above R");
    }
    if !within((depth - o).abs(), 2.0 * r) {
        return Some("key beyond 2R");
    }
    None
}

/// Which of an adjusted stroke's two keys over an `Either` fill a core's key matched.
#[derive(Debug, PartialEq)]
pub enum Candidate {
    Taken,
    Own,
}

/// The check of an own read against its row `own` at sample `s` (§6's soundness test of `R`),
/// with `unadjusted` the stroke's own unadjusted key's row where it is adjusted on its own fill
/// and the fill's cover is `Either`: there the key passes within `2R` of either key, `R` the
/// row's (the Either bound). `Ok` names the key matched where there are two.
pub fn check_own(
    depth: f64,
    err: f64,
    own: &BandRow,
    unadjusted: Option<&BandRow>,
    s: usize,
) -> Result<Option<Candidate>, &'static str> {
    let two = unadjusted.filter(|u| own.status[s] == 1 && u.status[s] == 1);
    match (check_read(depth, err, own, s), two) {
        (None, None) => Ok(None),
        (None, Some(_)) => Ok(Some(Candidate::Taken)),
        (Some("key beyond 2R"), Some(u)) => {
            let near = (depth - u.o[s]).abs().partial_cmp(&(2.0 * own.r[s]));
            if near.is_some_and(|c| c.is_le()) {
                Ok(Some(Candidate::Own))
            } else {
                Err("key beyond 2R")
            }
        }
        (Some(what), _) => Err(what),
    }
}
