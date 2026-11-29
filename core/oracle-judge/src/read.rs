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
//!   judge gives for it ([`About`]) lies behind the front, the oracle having the front covering the
//!   sample for certain: an order of two fragments both reported behind it, where the oracle
//!   admits the front in front of both; a fragment the oracle requires that the report lacks, or
//!   one whose cell bytes it does not admit reported behind the front, where the oracle puts it
//!   behind the front. Such a sample is counted `hidden_differences`, read as an agreement, and
//!   is in no mismatch set. A fragment reported where the oracle admits none of it, and a reason
//!   the judge cannot name, always count.
//! - **Colour**, where the structure agrees (tied or not): each fragment of the visible stack
//!   whose colour the oracle computes (a solid; a lit mesh triangle, as the least and most bytes
//!   it admits at the pixel) is compared with the core's reported premultiplied colour, and more
//!   than [`COLOUR_TOLERANCE`] outside in any channel is a colour mismatch of that excess. A
//!   visible fragment whose colour the oracle does not compute counts the sample
//!   `colour_outside`, neither agreement nor mismatch on colour.
//! - **Strength** of a member pixel, 1 to 255: for order mismatches between two reported
//!   fragments, the largest channel difference of their reported colours, summed over the pixel's
//!   mismatched samples, divided by 16 and rounded up; for a colour mismatch its excess; and 255
//!   where a mismatch is one of presence or coverage or the judge cannot name its fragments. The
//!   pixel takes the largest.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use arachne_core::xf::ObjectInfo;
use arachne_oracle::out::{COLOUR_PER_PIXEL, COLOUR_SOLID, CoverRow, Decisions, Fragment};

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
/// different reported colours, larger than the cluster share.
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
    pub decisive: Vec<u8>,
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
    let (mut shown, mut must, mut may) = (Sets::default(), Sets::default(), Sets::default());
    let mut members: HashMap<u32, Member> = HashMap::new();
    let mut ties: HashMap<u32, (u8, BTreeSet<String>)> = HashMap::new();
    let mut classes = vec![0u8; (width * height) as usize];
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
            // Where the oracle says a fragment must show.
            if unbounded.is_empty() {
                for c in present.iter().filter(|c| c.cover[s] == 1) {
                    let hides = |g: &CoverRow| {
                        g.cell_hi[s] == 255
                            && match d.colours[g.fragment as usize].kind {
                                COLOUR_SOLID => d.colours[g.fragment as usize].rgba[3] == 255,
                                COLOUR_PER_PIXEL => ix
                                    .pixel_colours(x, y)
                                    .find(|p| p.fragment == g.fragment)
                                    .is_none_or(|p| p.hi[3] == 255),
                                _ => true,
                            }
                    };
                    let shows = present.iter().all(|g| {
                        g.fragment == c.fragment
                            || !(judge::may_front(&ix, x, y, s, g.fragment, c.fragment) && hides(g))
                    });
                    if shows {
                        must.add(&names[c.fragment as usize], at);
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
                    let visible: Vec<&About> = reasons
                        .iter()
                        .filter(|a| !hidden(&ix, &ids, &order, front, x, y, s, a))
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
                                    match (entry_of(*a), entry_of(*b)) {
                                        (Some(ea), Some(eb)) => {
                                            order_strength = order_strength.max(
                                                max_channel_difference(colours[ea], colours[eb]),
                                            );
                                        }
                                        _ => m.outright = true,
                                    }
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
                    let admitted = match d.colours[f as usize].kind {
                        COLOUR_SOLID => {
                            let rgba = d.colours[f as usize].rgba;
                            Some((rgba, rgba))
                        }
                        COLOUR_PER_PIXEL => ix
                            .pixel_colours(x, y)
                            .find(|p| p.fragment == f)
                            .map(|p| (p.lo, p.hi)),
                        _ => None,
                    };
                    let Some((lo, hi)) = admitted else {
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
            // Ties between strongly different colours, where at least one tied fragment shows.
            if matches!(read, Read::Agree | Read::Tie) {
                for p in ix.pairs(x, y, s).filter(|p| matches!(p.label, 3 | 6..=8)) {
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
            }
            // The objects present at the sample, on either side.
            let mut here: BTreeSet<&str> = BTreeSet::new();
            here.extend(present.iter().map(|c| names[c.fragment as usize].as_str()));
            here.extend(unbounded.iter().map(|f| names[f.id as usize].as_str()));
            let reported_names: Vec<String> = reported
                .iter()
                .map(|&e| entry_name(&rep.entries[e].identity))
                .collect();
            here.extend(reported_names.iter().map(String::as_str));
            for name in here {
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
    let (reads, over) = excess(&ix, report);
    counts.excess_reads = reads;
    counts.excess_over = over;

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
    let tie_regions = components(width, height, |at| ties.contains_key(&at))
        .into_iter()
        .filter(|comp| comp.len() as f64 > limit)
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
            let fp = Footprint {
                shown: area(sh.iter(), width),
                must: area(mu.iter(), width),
                may: area(ma.iter(), width),
                missing: area(mu.difference(sh), width),
                extra: area(sh.difference(ma), width),
                presence: None,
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
        members: member_bytes,
        classes,
        decisive: vec![0; (width * height) as usize],
    }
}

/// Whether a reason the judge gives for a mismatch at sample `s` lies behind the sample's front
/// (`front`, a position in `order`, the reported order of the fragments present), the oracle
/// having the front there for certain.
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
    if !ix.covers(x, y).any(|c| c.fragment == f && c.cover[s] == 1) {
        return false;
    }
    let behind = |e: usize| order.iter().position(|&o| o == e).is_some_and(|p| p > fp);
    let entry_of = |g: u32| order.iter().copied().find(|&e| ids[e] == Some(g));
    let puts_behind =
        |g: u32| judge::may_front(ix, x, y, s, f, g) && !judge::may_front(ix, x, y, s, g, f);
    match *about {
        About::Order(a, b) => {
            entry_of(a).is_some_and(behind)
                && entry_of(b).is_some_and(behind)
                && judge::may_front(ix, x, y, s, f, a)
                && judge::may_front(ix, x, y, s, f, b)
        }
        About::Missing(g) => puts_behind(g),
        About::Coverage(e, g) => behind(e) && puts_behind(g),
        About::Extra(_) | About::Unnamed => false,
    }
}

/// The core's depth reads at every reported pixel tested against the oracle's band (contract
/// §6, the soundness test of `R`, as the contract tests read it): its own reads against its own
/// row, and its reads against another fragment against their shared axis row or its row on its
/// record's plane. The reads tested, and those above the band.
fn excess(ix: &Index, report: &Report) -> (u64, u64) {
    use arachne_oracle::out::BandRow;
    let d = ix.d;
    let ids: HashMap<Identity, u32> = d
        .fragments
        .iter()
        .map(|f| ((f.object, f.part, f.layer, f.sub), f.id))
        .collect();
    let (mut reads, mut over) = (0u64, 0u64);
    for (&(x, y), p) in report {
        let Some(r) = &p.reads else { continue };
        let frag_of = |e: usize| ids.get(&p.rep.entries[e].identity).copied();
        let band = |f: u32, which: u8| ix.bands(x, y).find(|b| (b.fragment, b.which) == (f, which));
        for (e, en) in p.rep.entries.iter().enumerate() {
            let Some(f) = frag_of(e) else { continue };
            let Some(own) = band(f, 0) else { continue };
            let unadjusted = band(f, 2);
            for s in 0..16 {
                if en.cells[s] == 0 {
                    continue;
                }
                reads += 1;
                if judge::check_own(r.depths[e][s], r.err[e], own, unadjusted, s).is_err() {
                    over += 1;
                }
            }
        }
        for a in &r.against {
            let Some(f) = frag_of(a.entry) else { continue };
            let (ca, cb) = (&p.rep.entries[a.entry], &p.rep.entries[a.other]);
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
                (None, None) => continue,
            };
            for s in 0..16 {
                if ca.cells[s] == 0 || cb.cells[s] == 0 {
                    continue;
                }
                reads += 1;
                if judge::check_read(a.depths[s], a.err, &row, s).is_some() {
                    over += 1;
                }
            }
        }
    }
    (reads, over)
}
