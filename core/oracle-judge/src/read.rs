//! One frame's report read against the oracle's decisions, sample by sample, by the one judge
//! (`judge.rs`): the counts, the mismatch set and each member pixel's strength, the classes,
//! the footprints, the tie regions and the soundness test of every depth the core read.
//!
//! - A sample is read where something is present: a fragment the oracle admits there, one the
//!   report holds there, or an unbounded fragment whose box holds the pixel.
//! - **Structure.** The judge's verdict: agreement, mismatch, `truth_unable` or
//!   `label_rule_open`. An agreement is *tied* where it rests on a tie the oracle cannot break: a
//!   pair whose label is `TieBand` or a tie policy (`one_plane@1`, `lines@1`, `near_parallel@1`),
//!   or a fragment whose cover is `Either`. An `ExactTie` is decided by paint order, so its
//!   agreement is decisive.
//! - **The visible stack** at a sample: the reported fragments, front first, down to and
//!   including the first that is opaque (its reported alpha 255) and covers the sample whole (its
//!   cell byte 255), the *front*. A mismatch changes nothing a viewer sees when every reason the
//!   judge gives for it ([`About`]) lies behind the front and the oracle says so affirmatively:
//!   the front covers the sample for certain and whole (its least admitted cell byte 255), its
//!   least admitted alpha is 255, the admitted orders there are decided pair by pair
//!   ([`judge::resolved`]: no label among the fragments, every pair's edges known, no ring), and
//!   the front is in front in every one of them: of both fragments of an order both reported
//!   behind it, of a fragment the oracle requires that the report lacks, of one whose cell bytes
//!   it does not admit reported behind the front. Such a sample is counted `hidden_differences`,
//!   read as an agreement, and is in no mismatch set. Anything else counts: a fragment reported
//!   where the oracle admits none of it, a label placed outside the label rule's orders, a reason
//!   the judge cannot name, and every reason where the oracle's facts leave the order unresolved.
//! - **Colour**, where the structure agrees (tied or not): each fragment of the visible stack
//!   whose colour the oracle computes (a solid; a lit mesh triangle, as the least and most bytes
//!   it admits at the pixel) is compared with the core's reported premultiplied colour, and more
//!   than [`COLOUR_TOLERANCE`] outside in any channel is a colour mismatch of that excess. A
//!   visible fragment whose colour the oracle does not compute counts the sample
//!   `colour_outside`, neither agreement nor mismatch on colour.
//! - **Strength** of a member pixel, 1 to 255: for order mismatches between two reported
//!   fragments whose colours the oracle computes, the largest channel difference of their
//!   reported colours, summed over the pixel's mismatched samples, divided by 16 and rounded up;
//!   for a colour mismatch its excess; and 255 where a mismatch is one of presence or coverage,
//!   orders a fragment whose colour the oracle does not compute (nothing says the swap is faint),
//!   places a label, or the judge cannot name its fragments. The pixel takes the largest.
//! - **Footprints** read `must` only where a fragment's place is decided: the admitted orders
//!   decided pair by pair, or every label present put in front by the label rule (no row of
//!   theirs but `ROLE_FRONT`), the labels then in paint order among themselves and the others
//!   behind them decided pair by pair. A cycle's rank, an anchor or a kind-unknown reading never
//!   makes a fragment required. An object's `presence` is `missing` where it
//!   must show somewhere and shows nowhere, `extra` where it shows and every pixel it shows at is
//!   outside where it may.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use arachne_core::xf::ObjectInfo;
use arachne_oracle::out::{
    COLOUR_PER_PIXEL, COLOUR_SOLID, CoverRow, Decisions, Fragment, NONE_U32,
};

use crate::judge::{self, About, Identity, Index, Reported, Verdict};
use crate::report::{Report, ReportedPixel};

/// A computed colour's byte may lie this far outside the bytes the oracle admits: the tolerance
/// the crate's probe test allows a byte.
pub const COLOUR_TOLERANCE: u8 = 2;

/// The comparator's thresholds a tie region is read at.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Thresholds {
    /// A region counts when it covers more than this share of the frame.
    pub cluster_share: f64,
    /// Two colours are strongly different when some channel differs by more than this.
    pub strong_delta: u8,
}

impl Default for Thresholds {
    fn default() -> Thresholds {
        Thresholds {
            cluster_share: 0.0002,
            strong_delta: 16,
        }
    }
}

/// A frame's counts of samples. `samples` is `agree + tied + unable + open + mismatched`; a tied
/// sample is counted once, under the first of band, either and policy that holds; `tie_exact`
/// counts agreeing samples decided by an exact tie's paint order (within `agree`);
/// `hidden_differences` are within `agree`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Counts {
    pub samples: u64,
    pub agree: u64,
    pub tie_band: u64,
    pub tie_either: u64,
    pub tie_policy: u64,
    pub tie_exact: u64,
    pub unable: BTreeMap<String, u64>,
    pub open: BTreeMap<String, u64>,
    pub mismatch_order: u64,
    pub mismatch_presence: u64,
    pub mismatch_coverage: u64,
    pub mismatch_colour: u64,
    pub hidden_differences: u64,
    pub colour_outside: u64,
    /// The core's depth reads tested against the oracle's band, and those above it.
    pub excess_reads: u64,
    pub excess_over: u64,
    /// The core's depth reads no band tests: of an entry the oracle has no fragment for, with no
    /// row for the read, or at a sample where the row is not bounded.
    pub excess_untested: u64,
}

impl Counts {
    pub fn mismatched(&self) -> u64 {
        self.mismatch_order + self.mismatch_presence + self.mismatch_coverage + self.mismatch_colour
    }

    pub fn decisive(&self) -> u64 {
        self.agree + self.mismatched()
    }
}

/// One object's samples: those where a fragment of it is present on either side.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ObjectCounts {
    pub decisive: u64,
    pub agree: u64,
    pub tie: u64,
    pub unable: u64,
    pub open: u64,
    pub mismatch: u64,
    /// Samples where its fragment in the visible stack has a colour the oracle does not compute.
    pub colour_outside: u64,
}

/// A pair of objects' samples: those where a fragment of each is present on either side.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PairCounts {
    /// Samples where the oracle ties a fragment of one with a fragment of the other (`TieBand`,
    /// `ExactTie` or a tie policy), whatever the sample reads.
    pub tie: u64,
    /// Of those, the samples where the tie is an `ExactTie`, which paint order decides.
    pub exact: u64,
    pub decisive: u64,
    pub mismatch: u64,
}

/// A set of pixels, summarised.
#[derive(Clone, Debug, PartialEq)]
pub struct Area {
    pub pixels: u64,
    /// `[x0, y0, x1, y1)`.
    pub bbox: [u32; 4],
}

/// Where an object is shown and where the oracle says it must and may be.
#[derive(Clone, Debug, PartialEq)]
pub struct Footprint {
    /// Where the core shows it: in the visible stack at a sample at least.
    pub shown: Option<Area>,
    /// Where the oracle says it must show: it covers a sample for certain and is in the visible
    /// stack of every order the oracle admits there.
    pub must: Option<Area>,
    /// Where the oracle admits some coverage of it.
    pub may: Option<Area>,
    /// `must` and not `shown`, and `shown` and not `may`: presence the report gets wrong.
    pub missing: Option<Area>,
    pub extra: Option<Area>,
    /// The object whole: `missing` where it must show somewhere and is shown nowhere, `extra`
    /// where it is shown and every pixel it is shown at is outside `may`; else `None`.
    pub presence: Option<&'static str>,
    /// Where it was made (the stream's object table), if said.
    pub source: Option<String>,
}

/// A connected group of the mismatch set (8-connected).
#[derive(Clone, Debug, PartialEq)]
pub struct Group {
    pub bbox: [u32; 4],
    pub pixels: u64,
    /// Its mismatched samples.
    pub samples: u64,
    pub objects: Vec<String>,
    /// `order`, `presence`, `coverage`, `colour`, or `mixed`.
    pub kind: String,
    /// The judge's name for its mismatches (`mismatch`, `zero_alpha_fragment`,
    /// `invisible_registry_offer`, `label_plate_model`; `colour`), or `mixed`.
    pub name: String,
    /// Its strongest pixel.
    pub peak: u8,
}

/// A connected region (8-connected) of pixels whose samples tie two fragments of strongly
/// different reported colours, larger than the cluster share: the oracle's tie, both fragments
/// reported present and one in the visible stack, whatever else the sample reads.
#[derive(Clone, Debug, PartialEq)]
pub struct TieRegion {
    pub bbox: [u32; 4],
    pub pixels: u64,
    pub objects: Vec<String>,
    /// The largest channel difference between two tied colours in it.
    pub peak: u8,
}

/// A judged frame.
#[derive(Clone, Debug, PartialEq)]
pub struct Reading {
    pub width: u32,
    pub height: u32,
    pub counts: Counts,
    pub groups: Vec<Group>,
    pub tie_regions: Vec<TieRegion>,
    pub footprints: BTreeMap<String, Footprint>,
    pub by_object: BTreeMap<String, ObjectCounts>,
    /// The mismatch set, row by row: 0, or the pixel's strength.
    pub members: Vec<u8>,
    /// Row by row: 0 nothing drawn, 1 every sample decisive and agreeing, 2 some sample tied,
    /// 3 some sample unable or open, 4 some sample mismatched (the highest that applies).
    pub classes: Vec<u8>,
    /// Row by row: how many of the pixel's 16 samples are decisive (agree or mismatched).
    pub decisive: Vec<u8>,
    /// Row by row: the tie region the pixel is in, as its index into `tie_regions` from 1, or 0.
    pub ties: Vec<u16>,
    /// Each pair of objects whose fragments met at a sample (present there on either side), by
    /// `"<a>|<b>"`, the two names sorted.
    pub by_pair: BTreeMap<String, PairCounts>,
}

/// The name an object is mapped by: its stable id in the stream's object table.
pub fn object_name(objects: &BTreeMap<u32, ObjectInfo>, object: u32) -> String {
    objects
        .get(&object)
        .map_or_else(|| format!("object:{object}"), |o| o.stable_id.clone())
}

/// How a sample reads, after structure and colour.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Read {
    Agree,
    Tie,
    Unable,
    Open,
    Mismatch,
}

impl Read {
    fn class(self) -> u8 {
        match self {
            Read::Agree => 1,
            Read::Tie => 2,
            Read::Unable | Read::Open => 3,
            Read::Mismatch => 4,
        }
    }
}

/// What a mismatched pixel gathered.
#[derive(Default)]
struct Member {
    samples: u64,
    order_sum: u32,
    colour: u8,
    outright: bool,
    kinds: BTreeSet<&'static str>,
    names: BTreeSet<&'static str>,
    objects: BTreeSet<String>,
}

impl Member {
    fn strength(&self) -> u8 {
        if self.outright {
            return 255;
        }
        let order = self.order_sum.div_ceil(16).min(255) as u8;
        order.max(self.colour).max(1)
    }
}

const OPEN_PAIR: [&str; 6] = ["", "interval", "folded", "disconnected", "mesh", "label"];
const OPEN_CLASS: [&str; 7] = [
    "",
    "unmapped",
    "generic_only",
    "paths_disagree",
    "no_source",
    "cylinder_grouped",
    "point_cloud",
];

/// `label_rule_open`'s causes as a name: `pair:<cause>` or `class:<cause>`.
fn open_name(pair: u8, class: u8) -> String {
    let word = |names: &[&str], c: u8| {
        names
            .get(c as usize)
            .copied()
            .unwrap_or("unknown")
            .to_owned()
    };
    if pair != 0 {
        format!("pair:{}", word(&OPEN_PAIR, pair))
    } else {
        format!("class:{}", word(&OPEN_CLASS, class))
    }
}

/// The premultiplied bytes the oracle admits for fragment `f` at pixel `(x, y)`, least and most:
/// a solid's bytes, or a lit mesh triangle's at the pixel (`COLP`). `None` where it computes none:
/// a gradient's, or a lit triangle's with no row there.
fn admitted(ix: &Index, x: u32, y: u32, f: u32) -> Option<([u8; 4], [u8; 4])> {
    let c = &ix.d.colours[f as usize];
    match c.kind {
        COLOUR_SOLID => Some((c.rgba, c.rgba)),
        COLOUR_PER_PIXEL => ix
            .pixel_colours(x, y)
            .find(|p| p.fragment == f)
            .map(|p| (p.lo, p.hi)),
        _ => None,
    }
}

fn max_channel_difference(a: [u8; 4], b: [u8; 4]) -> u8 {
    (0..4).map(|k| a[k].abs_diff(b[k])).max().unwrap_or(0)
}

/// Pixels gathered by name, summarised and compared.
#[derive(Default)]
struct Sets(HashMap<String, HashSet<u32>>);

impl Sets {
    fn add(&mut self, name: &str, at: u32) {
        if let Some(s) = self.0.get_mut(name) {
            s.insert(at);
        } else {
            self.0.insert(name.to_owned(), HashSet::from([at]));
        }
    }

    fn get(&self, name: &str) -> Option<&HashSet<u32>> {
        self.0.get(name)
    }
}

fn area<'a>(pixels: impl Iterator<Item = &'a u32>, width: u32) -> Option<Area> {
    let mut n = 0;
    let mut b = [u32::MAX, u32::MAX, 0, 0];
    for &at in pixels {
        let (x, y) = (at % width, at / width);
        n += 1;
        b = [b[0].min(x), b[1].min(y), b[2].max(x + 1), b[3].max(y + 1)];
    }
    (n > 0).then_some(Area { pixels: n, bbox: b })
}

/// The 8-connected components of `member` pixels, each as its pixels' indices.
fn components(width: u32, height: u32, member: impl Fn(u32) -> bool) -> Vec<Vec<u32>> {
    let n = (width * height) as usize;
    let mut seen = vec![false; n];
    let mut out = Vec::new();
    for start in 0..n as u32 {
        if seen[start as usize] || !member(start) {
            continue;
        }
        seen[start as usize] = true;
        let mut stack = vec![start];
        let mut comp = Vec::new();
        while let Some(at) = stack.pop() {
            comp.push(at);
            let (x, y) = ((at % width) as i64, (at / width) as i64);
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (nx, ny) = (x + dx, y + dy);
                    if (dx, dy) == (0, 0)
                        || nx < 0
                        || ny < 0
                        || nx >= width as i64
                        || ny >= height as i64
                    {
                        continue;
                    }
                    let next = (ny * width as i64 + nx) as u32;
                    if !seen[next as usize] && member(next) {
                        seen[next as usize] = true;
                        stack.push(next);
                    }
                }
            }
        }
        comp.sort();
        out.push(comp);
    }
    out
}

fn bbox_of(comp: &[u32], width: u32) -> [u32; 4] {
    area(comp.iter(), width).map_or([0; 4], |a| a.bbox)
}

/// The frame `d` decides, its report `report` read sample by sample.
pub fn read_frame(
    d: &Decisions,
    objects: &BTreeMap<u32, ObjectInfo>,
    report: &Report,
    thresholds: &Thresholds,
) -> Reading {
    let (width, height) = (d.header.width, d.header.height);
    let ix = Index::new(d);
    let names: Vec<String> = d
        .fragments
        .iter()
        .map(|f| object_name(objects, f.object))
        .collect();
    let entry_name = |id: &Identity| object_name(objects, id.0);

    // Every pixel something may be read at.
    let mut pixels: BTreeSet<(u32, u32)> = BTreeSet::new();
    pixels.extend(ix.pixels().map(|(x, y)| (y, x)));
    pixels.extend(report.keys().map(|&(x, y)| (y, x)));
    for f in &ix.unbounded {
        let [x0, y0, x1, y1] = f.bbox.map(|v| v.max(0) as u32);
        for y in y0..y1.min(height) {
            for x in x0..x1.min(width) {
                pixels.insert((y, x));
            }
        }
    }

    let mut counts = Counts::default();
    let mut by_object: BTreeMap<String, ObjectCounts> = BTreeMap::new();
    let mut by_pair: BTreeMap<String, PairCounts> = BTreeMap::new();
    let (mut shown, mut must, mut may) = (Sets::default(), Sets::default(), Sets::default());
    let mut members: HashMap<u32, Member> = HashMap::new();
    let mut ties: HashMap<u32, (u8, BTreeSet<String>)> = HashMap::new();
    let mut classes = vec![0u8; (width * height) as usize];
    let mut decisive = vec![0u8; (width * height) as usize];
    let empty_order: Vec<Vec<usize>> = vec![Vec::new(); 16];

    for &(y, x) in &pixels {
        let at = y * width + x;
        let empty;
        let (rep, colours): (&Reported, &[[u8; 4]]) = match report.get(&(x, y)) {
            Some(ReportedPixel { rep, colours, .. }) => (rep, colours.as_slice()),
            None => {
                empty = Reported {
                    x,
                    y,
                    entries: Vec::new(),
                    order: empty_order.clone(),
                };
                (&empty, &[][..])
            }
        };
        let rows: Vec<&CoverRow> = ix.covers(x, y).collect();
        let inside =
            |b: [i32; 4]| (b[0]..b[2]).contains(&(x as i32)) && (b[1]..b[3]).contains(&(y as i32));
        let unbounded: Vec<&Fragment> = ix
            .unbounded
            .iter()
            .copied()
            .filter(|f| inside(f.bbox))
            .collect();
        let ids: Vec<Option<u32>> = rep
            .entries
            .iter()
            .map(|e| ix.live.get(&e.identity).copied())
            .collect();
        for c in &rows {
            if c.pixel_hi > 0 || c.cover.iter().any(|v| *v != 0) {
                may.add(&names[c.fragment as usize], at);
            }
        }
        for f in &unbounded {
            may.add(&names[f.id as usize], at);
        }
        let mut class = 0u8;
        for s in 0..16 {
            let present: Vec<&CoverRow> =
                rows.iter().copied().filter(|c| c.cover[s] != 0).collect();
            let reported: Vec<usize> = (0..rep.entries.len())
                .filter(|&e| rep.entries[e].cells[s] > 0)
                .collect();
            if present.is_empty() && reported.is_empty() && unbounded.is_empty() {
                continue;
            }
            counts.samples += 1;
            // The reported order of the fragments present, front first, and its front.
            let order: Vec<usize> = rep.order[s]
                .iter()
                .copied()
                .filter(|&e| e < rep.entries.len() && rep.entries[e].cells[s] > 0)
                .collect();
            let front = order.iter().position(|&e| {
                colours.get(e).is_some_and(|c| c[3] == 255) && rep.entries[e].cells[s] == 255
            });
            let stack: &[usize] = match front {
                Some(i) => &order[..=i],
                None => &order,
            };
            for &e in stack {
                shown.add(&entry_name(&rep.entries[e].identity), at);
            }
            // Where the oracle says a fragment must show: where its place is decided, no fragment
            // that may stand in front of it may hide it. Places are decided where the orders are
            // decided pair by pair; or where the label rule puts every label present in front,
            // among themselves in paint order, for the labels, and for the others where their
            // own orders are decided pair by pair behind them.
            let here: Vec<u32> = present.iter().map(|c| c.fragment).collect();
            let decided = judge::resolved(&ix, x, y, s, &here);
            let label = |f: u32| d.fragments[f as usize].label != NONE_U32;
            let paint = |f: u32| (d.fragments[f as usize].entry, d.fragments[f as usize].sub);
            let fronted = !decided && judge::labels_in_front(&ix, x, y, s, &here);
            let others_decided = fronted && {
                let others: Vec<u32> = here.iter().copied().filter(|&f| !label(f)).collect();
                judge::resolved(&ix, x, y, s, &others)
            };
            if unbounded.is_empty() && (decided || fronted) {
                let may_hide = |g: &CoverRow| {
                    g.cell_hi[s] == 255
                        && admitted(&ix, x, y, g.fragment).is_none_or(|(_, hi)| hi[3] == 255)
                };
                for c in present.iter().filter(|c| c.cover[s] == 1) {
                    let f = c.fragment;
                    if !decided && !label(f) && !others_decided {
                        continue;
                    }
                    let may_front = |g: u32| {
                        if decided {
                            judge::admits_front(&ix, x, y, s, g, f) == Some(true)
                        } else if label(f) {
                            label(g) && paint(g) > paint(f)
                        } else {
                            label(g) || judge::admits_front(&ix, x, y, s, g, f) == Some(true)
                        }
                    };
                    let shows = present
                        .iter()
                        .all(|g| g.fragment == f || !(may_front(g.fragment) && may_hide(g)));
                    if shows {
                        must.add(&names[f as usize], at);
                    }
                }
            }

            let mut read = match judge::judge_at(&ix, rep, s) {
                Verdict::Unable(name) => {
                    *counts.unable.entry(name.to_owned()).or_default() += 1;
                    Read::Unable
                }
                Verdict::Open(p, c) => {
                    *counts.open.entry(open_name(p, c)).or_default() += 1;
                    Read::Open
                }
                Verdict::Agree => Read::Agree,
                Verdict::Mismatch(name) => {
                    let reasons = judge::about(&ix, rep, s);
                    // Hidden only where the orders over every fragment the oracle has present are
                    // decided pair by pair: those the report holds are among them, or are extra.
                    let visible: Vec<&About> = reasons
                        .iter()
                        .filter(|a| !(decided && hidden(&ix, &ids, &order, front, x, y, s, a)))
                        .collect();
                    if visible.is_empty() {
                        counts.hidden_differences += 1;
                        Read::Agree
                    } else {
                        let m = members.entry(at).or_default();
                        m.samples += 1;
                        m.names.insert(name);
                        let entry_of = |f: u32| {
                            (0..rep.entries.len())
                                .find(|&e| ids[e] == Some(f) && rep.entries[e].cells[s] > 0)
                        };
                        let mut order_strength = 0u8;
                        let (mut presence, mut coverage) = (false, false);
                        for a in &visible {
                            match a {
                                About::Extra(e) => {
                                    presence = true;
                                    m.objects.insert(entry_name(&rep.entries[*e].identity));
                                }
                                About::Missing(f) => {
                                    presence = true;
                                    m.objects.insert(names[*f as usize].clone());
                                }
                                About::Coverage(_, f) => {
                                    coverage = true;
                                    m.objects.insert(names[*f as usize].clone());
                                }
                                About::Order(a, b) => {
                                    m.objects.insert(names[*a as usize].clone());
                                    m.objects.insert(names[*b as usize].clone());
                                    let known = |f: u32| admitted(&ix, x, y, f).is_some();
                                    match (entry_of(*a), entry_of(*b)) {
                                        (Some(ea), Some(eb)) if known(*a) && known(*b) => {
                                            order_strength = order_strength.max(
                                                max_channel_difference(colours[ea], colours[eb]),
                                            );
                                        }
                                        _ => m.outright = true,
                                    }
                                }
                                About::Label(f) => {
                                    m.outright = true;
                                    m.objects.insert(names[*f as usize].clone());
                                }
                                About::Unnamed => {
                                    m.outright = true;
                                    for &e in stack {
                                        m.objects.insert(entry_name(&rep.entries[e].identity));
                                    }
                                }
                            }
                        }
                        let kind = if presence {
                            counts.mismatch_presence += 1;
                            m.outright = true;
                            "presence"
                        } else if coverage {
                            counts.mismatch_coverage += 1;
                            m.outright = true;
                            "coverage"
                        } else {
                            counts.mismatch_order += 1;
                            m.order_sum += order_strength as u32;
                            "order"
                        };
                        m.kinds.insert(kind);
                        Read::Mismatch
                    }
                }
            };
            // An agreement that rests on a tie the oracle cannot break is tied.
            let (mut tie, mut exact) = (None, false);
            if read == Read::Agree {
                let pairs: Vec<_> = ix.pairs(x, y, s).collect();
                tie = if pairs.iter().any(|p| p.label == 3) {
                    Some(0)
                } else if present.iter().any(|c| c.cover[s] == 2) {
                    Some(1)
                } else if pairs.iter().any(|p| matches!(p.label, 6..=8)) {
                    Some(2)
                } else {
                    None
                };
                exact = pairs.iter().any(|p| p.label == 4);
                if tie.is_some() {
                    read = Read::Tie;
                }
            }
            // Colour, on the visible stack, where the structure agrees.
            let mut outside: BTreeSet<String> = BTreeSet::new();
            if matches!(read, Read::Agree | Read::Tie) {
                let mut worst = 0u8;
                let mut wrong: BTreeSet<String> = BTreeSet::new();
                for &e in stack {
                    let Some(f) = ids[e] else { continue };
                    let name = &names[f as usize];
                    let c = colours[e];
                    let Some((lo, hi)) = admitted(&ix, x, y, f) else {
                        outside.insert(name.clone());
                        continue;
                    };
                    let excess = (0..4)
                        .map(|k| lo[k].saturating_sub(c[k]).max(c[k].saturating_sub(hi[k])))
                        .max()
                        .unwrap_or(0);
                    if excess > COLOUR_TOLERANCE {
                        worst = worst.max(excess);
                        wrong.insert(name.clone());
                    }
                }
                if !outside.is_empty() {
                    counts.colour_outside += 1;
                }
                if worst > 0 {
                    counts.mismatch_colour += 1;
                    let m = members.entry(at).or_default();
                    m.samples += 1;
                    m.colour = m.colour.max(worst);
                    m.kinds.insert("colour");
                    m.names.insert("colour");
                    m.objects.extend(wrong);
                    read = Read::Mismatch;
                }
            }
            match (read, tie) {
                (Read::Agree, _) => {
                    counts.agree += 1;
                    counts.tie_exact += exact as u64;
                }
                (Read::Tie, Some(0)) => counts.tie_band += 1,
                (Read::Tie, Some(1)) => counts.tie_either += 1,
                (Read::Tie, _) => counts.tie_policy += 1,
                _ => {}
            }
            class = class.max(read.class());
            decisive[at as usize] += matches!(read, Read::Agree | Read::Mismatch) as u8;
            // Ties between strongly different colours the oracle computes, where at least one
            // tied fragment shows: the oracle's tie and the report's presence, whatever the
            // sample reads.
            for p in ix.pairs(x, y, s).filter(|p| {
                matches!(p.label, 3 | 6..=8)
                    && admitted(&ix, x, y, p.a).is_some()
                    && admitted(&ix, x, y, p.b).is_some()
            }) {
                let ea = (0..rep.entries.len())
                    .find(|&e| ids[e] == Some(p.a) && rep.entries[e].cells[s] > 0);
                let eb = (0..rep.entries.len())
                    .find(|&e| ids[e] == Some(p.b) && rep.entries[e].cells[s] > 0);
                let (Some(ea), Some(eb)) = (ea, eb) else {
                    continue;
                };
                if !stack.contains(&ea) && !stack.contains(&eb) {
                    continue;
                }
                let diff = max_channel_difference(colours[ea], colours[eb]);
                if diff > thresholds.strong_delta {
                    let t = ties.entry(at).or_default();
                    t.0 = t.0.max(diff);
                    t.1.insert(names[p.a as usize].clone());
                    t.1.insert(names[p.b as usize].clone());
                }
            }
            // The objects present at the sample, on either side.
            let mut named: BTreeSet<&str> = BTreeSet::new();
            named.extend(present.iter().map(|c| names[c.fragment as usize].as_str()));
            named.extend(unbounded.iter().map(|f| names[f.id as usize].as_str()));
            let reported_names: Vec<String> = reported
                .iter()
                .map(|&e| entry_name(&rep.entries[e].identity))
                .collect();
            named.extend(reported_names.iter().map(String::as_str));
            // Each pair of objects met there, and whether the oracle ties a pair of their
            // fragments there, and how.
            let mut tied: BTreeMap<(&str, &str), bool> = BTreeMap::new();
            for p in ix
                .pairs(x, y, s)
                .filter(|p| matches!(p.label, 3 | 4 | 6..=8))
            {
                let (a, b) = (names[p.a as usize].as_str(), names[p.b as usize].as_str());
                *tied.entry((a.min(b), a.max(b))).or_default() |= p.label == 4;
            }
            let met: Vec<&str> = named.iter().copied().collect();
            for (i, &a) in met.iter().enumerate() {
                for &b in &met[i + 1..] {
                    let o = by_pair.entry(format!("{a}|{b}")).or_default();
                    if let Some(&exact) = tied.get(&(a, b)) {
                        o.tie += 1;
                        o.exact += exact as u64;
                    }
                    o.decisive += matches!(read, Read::Agree | Read::Mismatch) as u64;
                    o.mismatch += (read == Read::Mismatch) as u64;
                }
            }
            for name in named {
                let o = by_object.entry(name.to_owned()).or_default();
                match read {
                    Read::Agree => {
                        o.agree += 1;
                        o.decisive += 1;
                    }
                    Read::Mismatch => {
                        o.mismatch += 1;
                        o.decisive += 1;
                    }
                    Read::Tie => o.tie += 1,
                    Read::Unable => o.unable += 1,
                    Read::Open => o.open += 1,
                }
                if outside.contains(name) {
                    o.colour_outside += 1;
                }
            }
        }
        classes[at as usize] = class;
    }
    (
        counts.excess_reads,
        counts.excess_over,
        counts.excess_untested,
    ) = excess(&ix, report);

    // The mismatch set and its groups.
    let mut member_bytes = vec![0u8; (width * height) as usize];
    for (&at, m) in &members {
        member_bytes[at as usize] = m.strength();
    }
    let groups = components(width, height, |at| member_bytes[at as usize] > 0)
        .into_iter()
        .map(|comp| {
            let ms: Vec<&Member> = comp.iter().map(|at| &members[at]).collect();
            let kinds: BTreeSet<&str> = ms.iter().flat_map(|m| m.kinds.iter().copied()).collect();
            let names: BTreeSet<&str> = ms.iter().flat_map(|m| m.names.iter().copied()).collect();
            let one = |set: BTreeSet<&str>| {
                if set.len() == 1 {
                    set.into_iter().next().unwrap().to_owned()
                } else {
                    "mixed".to_owned()
                }
            };
            Group {
                bbox: bbox_of(&comp, width),
                pixels: comp.len() as u64,
                samples: ms.iter().map(|m| m.samples).sum(),
                objects: ms
                    .iter()
                    .flat_map(|m| m.objects.iter().cloned())
                    .collect::<BTreeSet<_>>()
                    .into_iter()
                    .collect(),
                kind: one(kinds),
                name: one(names),
                peak: comp
                    .iter()
                    .map(|at| member_bytes[*at as usize])
                    .max()
                    .unwrap_or(0),
            }
        })
        .collect();
    let limit = thresholds.cluster_share * width as f64 * height as f64;
    let regions: Vec<Vec<u32>> = components(width, height, |at| ties.contains_key(&at))
        .into_iter()
        .filter(|comp| comp.len() as f64 > limit)
        .collect();
    let mut tie_map = vec![0u16; (width * height) as usize];
    for (i, comp) in regions.iter().enumerate() {
        for &at in comp {
            tie_map[at as usize] = (i + 1).min(u16::MAX as usize) as u16;
        }
    }
    let tie_regions = regions
        .into_iter()
        .map(|comp| TieRegion {
            bbox: bbox_of(&comp, width),
            pixels: comp.len() as u64,
            objects: comp
                .iter()
                .flat_map(|at| ties[at].1.iter().cloned())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect(),
            peak: comp.iter().map(|at| ties[at].0).max().unwrap_or(0),
        })
        .collect();

    // Footprints, for every object either side names.
    let mut all: BTreeSet<String> = BTreeSet::new();
    all.extend(shown.0.keys().cloned());
    all.extend(must.0.keys().cloned());
    all.extend(may.0.keys().cloned());
    let none = HashSet::new();
    let footprints = all
        .into_iter()
        .map(|name| {
            let (sh, mu, ma) = (
                shown.get(&name).unwrap_or(&none),
                must.get(&name).unwrap_or(&none),
                may.get(&name).unwrap_or(&none),
            );
            let source = objects
                .values()
                .find(|o| o.stable_id == name)
                .map(|o| o.source.clone())
                .filter(|s| !s.is_empty());
            let presence = if !mu.is_empty() && sh.is_empty() {
                Some("missing")
            } else if !sh.is_empty() && sh.is_disjoint(ma) {
                Some("extra")
            } else {
                None
            };
            let fp = Footprint {
                shown: area(sh.iter(), width),
                must: area(mu.iter(), width),
                may: area(ma.iter(), width),
                missing: area(mu.difference(sh), width),
                extra: area(sh.difference(ma), width),
                presence,
                source,
            };
            (name, fp)
        })
        .collect();

    Reading {
        width,
        height,
        counts,
        groups,
        tie_regions,
        footprints,
        by_object,
        by_pair,
        members: member_bytes,
        classes,
        decisive,
        ties: tie_map,
    }
}

/// Whether a reason the judge gives for a mismatch at sample `s` lies behind the sample's front
/// (`front`, a position in `order`, the reported order of the fragments present) on the oracle's
/// affirmative facts: the front covers the sample for certain and whole, is opaque by the colour
/// the oracle admits, and is in front of the reason's fragments in every admitted order. The
/// caller has the sample's orders decided pair by pair ([`judge::resolved`]), so "in front in
/// every admitted order" is "the edges admit the other in front of it in none".
#[allow(clippy::too_many_arguments)]
fn hidden(
    ix: &Index,
    ids: &[Option<u32>],
    order: &[usize],
    front: Option<usize>,
    x: u32,
    y: u32,
    s: usize,
    about: &About,
) -> bool {
    let Some(fp) = front else { return false };
    let Some(f) = ids[order[fp]] else {
        return false;
    };
    let whole = ix
        .covers(x, y)
        .any(|c| c.fragment == f && c.cover[s] == 1 && c.cell_lo[s] == 255);
    if !whole || !admitted(ix, x, y, f).is_some_and(|(lo, _)| lo[3] == 255) {
        return false;
    }
    let behind = |e: usize| order.iter().position(|&o| o == e).is_some_and(|p| p > fp);
    let entry_of = |g: u32| order.iter().copied().find(|&e| ids[e] == Some(g));
    let in_front_of = |g: u32| g != f && judge::admits_front(ix, x, y, s, g, f) == Some(false);
    match *about {
        About::Order(a, b) => {
            entry_of(a).is_some_and(behind)
                && entry_of(b).is_some_and(behind)
                && in_front_of(a)
                && in_front_of(b)
        }
        About::Missing(g) => in_front_of(g),
        About::Coverage(e, g) => behind(e) && in_front_of(g),
        About::Extra(_) | About::Label(_) | About::Unnamed => false,
    }
}

/// The core's depth reads at every reported pixel tested against the oracle's band (contract
/// §6, the soundness test of `R`, as the contract tests read it): its own reads against its own
/// row, and its reads against another fragment against their shared axis row or its row on its
/// record's plane. The reads tested, those above the band, and the reads no row tests: of an
/// entry the oracle has no fragment for, with no row, or where the row is not bounded.
fn excess(ix: &Index, report: &Report) -> (u64, u64, u64) {
    use arachne_oracle::out::BandRow;
    let d = ix.d;
    let ids: HashMap<Identity, u32> = d
        .fragments
        .iter()
        .map(|f| ((f.object, f.part, f.layer, f.sub), f.id))
        .collect();
    let (mut reads, mut over, mut untested) = (0u64, 0u64, 0u64);
    for (&(x, y), p) in report {
        let Some(r) = &p.reads else { continue };
        let frag_of = |e: usize| ids.get(&p.rep.entries[e].identity).copied();
        let band = |f: u32, which: u8| ix.bands(x, y).find(|b| (b.fragment, b.which) == (f, which));
        for (e, en) in p.rep.entries.iter().enumerate() {
            let own = frag_of(e).and_then(|f| band(f, 0));
            let unadjusted = frag_of(e).and_then(|f| band(f, 2));
            for s in 0..16 {
                if en.cells[s] == 0 {
                    continue;
                }
                let Some(own) = own.filter(|b| b.status[s] == 1) else {
                    untested += 1;
                    continue;
                };
                reads += 1;
                if judge::check_own(r.depths[e][s], r.err[e], own, unadjusted, s).is_err() {
                    over += 1;
                }
            }
        }
        for a in &r.against {
            let (ca, cb) = (&p.rep.entries[a.entry], &p.rep.entries[a.other]);
            let both = (0..16).filter(|&s| ca.cells[s] > 0 && cb.cells[s] > 0);
            let Some(f) = frag_of(a.entry) else {
                untested += both.count() as u64;
                continue;
            };
            let axis = frag_of(a.other).and_then(|g| {
                ix.axis_bands(x, y)
                    .find(|r| (r.fragment, r.against) == (f, g))
                    .map(|a| BandRow {
                        x: a.x,
                        y: a.y,
                        fragment: a.fragment,
                        which: 3,
                        o: a.o,
                        r: a.r,
                        s_minus: a.s_minus,
                        s_plus: a.s_plus,
                        status: a.status,
                    })
            });
            let row = match (axis, band(f, 1)) {
                (Some(row), _) => row,
                (None, Some(row)) => row.clone(),
                (None, None) => {
                    untested += both.count() as u64;
                    continue;
                }
            };
            for s in both {
                if row.status[s] != 1 {
                    untested += 1;
                    continue;
                }
                reads += 1;
                if judge::check_read(a.depths[s], a.err, &row, s).is_some() {
                    over += 1;
                }
            }
        }
    }
    (reads, over, untested)
}
