//! The drawer's measurement (the throwaway branch that never lands): frames drawn by the core and
//! by the drawer from one prepared frame, each side's pixels and leaves from one draw, written per
//! case for the comparison that runs after each case (`--compare`, `gpu/ci/measure_compare.py`).
//!
//!     drawer_measure --door software|gpu --out <dir> [--compare <command>] [--keep]
//!         [--official <name>=<file.xf>]... [--frames 0,50,100] [--sizes 854x480,1920x1080]
//!         [--stream <name>=<file.xf>]... [--stream-frames 20]
//!         [--control <frame>:<width>x<height>] [--kit] [--kit-sizes own,480x270] [--stress]
//!         [--arms exact,approximate] [--threads 2] [--reps 3] [--only <prefix>]...
//!         [--contract] [--sweep] [--conservative] [--bound-cost] [--bound-depths 118,228,512]
//!         [--depth-probe] [--pin-only] [--expect-revision <sha>] [--expect-pin <json>]
//!         [--expect-affinity <cpus>]
//!
//! It prints first the pin it observes and the revision it was built at, then the device's report
//! (adapter, driver, features, limits, downlevel flags) and the CPUs it may run on, and refuses
//! (before drawing anything) a build of another revision than `--expect-revision`, a device whose
//! pin is not `--expect-pin` (the pin the forge's start check admitted, as JSON), or CPUs other
//! than `--expect-affinity` (as Linux lists them, `0-1`); `--pin-only` stops there. `--out` must
//! be new or empty: a run never joins another's files. Before drawing, it writes `manifest.json`:
//! the run's id and every case and arm it is to draw; each case's record carries the run's id.
//! It exits nonzero after the last case when any case failed (an error that is not a refusal) or
//! its comparison did. Each case is one stream state at one size:
//!
//! - **core**: the prepared frame (`Stream::prepared`, its wall time and stages: the preparation),
//!   the core's own draw of it (`Prepared::rasterize` on `--threads`), its export (what the drawer
//!   reads), and the core's leaves (`Stream::contributors`, read in bands of rows), each timed
//!   apart; the core's whole draw is the preparation and the rasterization;
//! - **each arm**: the drawer's reported draw (`Drawer::draw_reported`: pixels, flags and leaves
//!   from one draw), then `--reps` ordinary draws (`Drawer::draw_data`) timed by the wall clock.
//!   Every drawer time includes the read-back's wait: the drawer's read-backs block;
//! - **the control** (official streams, at `--control`): one object, chosen from the core's
//!   leaves before the drawer draws, taken out of what the drawer draws (its rows removed from the
//!   prepared frame's export) and drawn again by the exact arm.
//!
//! A case writes `<case>.json` and its frames and leaves (`<case>.<side>.rgba`, `.flags`,
//! `.leaves`: little-endian `u32` rows `x, y, object, part, bits`, bit 0 shown, bit 1 a leaf of
//! another object above it, bit 2 the pixel a crossing); `--compare` is run as
//! `<command> <dir> <case>` and the frames and leaves are deleted after it unless `--keep`. A
//! refusal (the core's or the drawer's) is recorded by name with its reason.
//!
//! `--official <name>=<file>` reads an XF file of a scale scene (`benchmarks/scale/run.py --save`)
//! and its counts beside it (`<name>.json`); `--contract` checks each against the fixture contract
//! of the scale scenes and writes `contract.json`. `--stream <name>=<file>` reads any other XF
//! stream, outside that contract and without counts, drawn as an official stream is (its cases
//! `official-<name>-<frame>-<w>x<h>`, no control) at `--stream-frames` frames spread evenly over
//! its own frames, the first and the last among them; the manifest records each such stream's
//! frames and its file's sha256. `--kit` draws every frame of every fixture of
//! the parity kit (`arachne_core::probes::all`) at its own size and at the `--kit-sizes` given;
//! `--stress` the stress streams. `--sweep` draws each official 1080p frame again with the pool
//! at a half and a quarter of the binding, for the cost of a batch. Every case drawn by the exact
//! arm is drawn once more with the count's pass and read-back timed apart and its batches packed
//! again at other bindings (`Tuning::split_count`, `Tuning::probe_bindings`). `--conservative`
//! draws each frame's mesh triangles as the drawer's boxes and with native conservative
//! rasterisation on a bench device of their own (`arachne_gpu::bench::conservative`), or records
//! the reading unavailable by name.
//! `--bound-cost` prices the resolve's loop bound against the rule that sets it
//! (`arachne_gpu::drawer::LOOP_BOUND`): one tile drawn whole with every pixel at the ordinary
//! depth, and for each of `--bound-depths` the same tile with one pixel at that depth and that
//! pixel alone; at the bound also the pixel's planes a few steps of the plane grid apart, fanned
//! about its centre so that its leaves meet a crossing (the leaves' rank through cycles), and laid
//! over one order point each so that its orders are weak and no one order (the rank's pick loop run
//! to its end, in the colour and the leaves, and the leaves' placement). Each bound case also times
//! the reported draw (the leaves), and reports what its deep pixel's ranks did, counted from a
//! traced draw outside the timed ones: only a trace draws with the resolve that counts, whose frame
//! must equal the timed draws'. `--depth-probe` gives each official frame the exact arm drew a
//! synthetic depth probe: one see-through pixel of the frame's deepest count drawn alone in a tile,
//! beside the same draw of one fragment (a reference draw). It is not the frame's own deepest
//! pixel, whose resolve is not timed apart.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant};

use arachne_core::composite::SAMPLE_OFFSETS;
use arachne_core::depth::PLANE_GRID;
use arachne_core::prepared::PreparedData;
use arachne_core::probes;
use arachne_core::stream::{Stream, is_overlay};
use arachne_core::xf::*;
use arachne_gpu::drawer::{Arm, COVERAGE, DrawStats, Drawer, MOST_TRACED, Tuning, UNDECIDED};
use serde_json::{Value, json};

const USAGE: &str = "usage: drawer_measure --door software|gpu --out <dir> [--compare <command>] \
                     [--keep] [--official <name>=<file.xf>]... [--frames 0,50,100] \
                     [--stream <name>=<file.xf>]... [--stream-frames 20] \
                     [--sizes 854x480,1920x1080] [--control <frame>:<w>x<h>] [--kit] \
                     [--kit-sizes own,480x270] [--stress] [--arms exact,approximate] \
                     [--threads 2] [--reps 3] [--only <prefix>]... [--contract] [--sweep] \
                     [--conservative] [--bound-cost] [--bound-depths 118,228,512] \
                     [--depth-probe] [--pin-only] [--expect-revision <sha>] \
                     [--expect-pin <json>] [--expect-affinity <cpus>]";

/// The bindings the frame's batches are packed again at (`Tuning::probe_bindings`).
const PROBED: [u64; 4] = [128 << 20, 256 << 20, 512 << 20, 1024 << 20];

/// Rows of the core's contributor report read per call: each call lowers the whole frame again,
/// and a call's report of every pixel it covers is held at once.
const BAND_ROWS: u32 = 192;

const SHOWN: u32 = 1;
const ABOVE: u32 = 2;
const CROSSING: u32 = 4;

pub(crate) type LeafRow = [u32; 5];

#[derive(Clone, Copy, PartialEq)]
enum DoorKind {
    Software,
    Gpu,
}

struct Options {
    door: DoorKind,
    out: PathBuf,
    compare: Option<String>,
    keep: bool,
    official: Vec<(String, PathBuf)>,
    frames: Vec<usize>,
    /// Streams outside the scale scenes' contract, and the frames drawn of each.
    streams: Vec<(String, PathBuf)>,
    stream_frames: usize,
    sizes: Vec<(u32, u32)>,
    control: Option<(usize, (u32, u32))>,
    kit: bool,
    kit_sizes: Vec<Option<(u32, u32)>>,
    stress: bool,
    arms: Vec<Arm>,
    threads: usize,
    reps: usize,
    only: Vec<String>,
    contract: bool,
    sweep: bool,
    bound_cost: bool,
    bound_depths: Vec<u32>,
    depth_probe: bool,
    pin_only: bool,
    expect_revision: Option<String>,
    expect_pin: Option<String>,
    expect_affinity: Option<String>,
    conservative: bool,
}

fn size(value: &str) -> Result<(u32, u32), String> {
    let (w, h) = value
        .split_once('x')
        .ok_or_else(|| format!("{value}: not <width>x<height>"))?;
    let parse = |v: &str| v.parse::<u32>().map_err(|e| format!("{value}: {e}"));
    Ok((parse(w)?, parse(h)?))
}

fn options() -> Result<Options, String> {
    let mut o = Options {
        door: DoorKind::Software,
        out: PathBuf::new(),
        compare: None,
        keep: false,
        official: Vec::new(),
        frames: vec![0, 50, 100],
        streams: Vec::new(),
        stream_frames: 20,
        sizes: vec![(854, 480), (1920, 1080)],
        control: Some((50, (854, 480))),
        kit: false,
        kit_sizes: vec![None, Some((480, 270))],
        stress: false,
        arms: vec![Arm::Exact, Arm::Approximate],
        threads: 2,
        reps: 3,
        only: Vec::new(),
        contract: false,
        sweep: false,
        bound_cost: false,
        bound_depths: vec![118, 228, arachne_gpu::drawer::LOOP_BOUND],
        depth_probe: false,
        pin_only: false,
        expect_revision: None,
        expect_pin: None,
        expect_affinity: None,
        conservative: false,
    };
    let mut door = None;
    let mut out = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| format!("{arg} needs a value: {USAGE}"))
        };
        match arg.as_str() {
            "--door" => {
                door = Some(match value()?.as_str() {
                    "software" => DoorKind::Software,
                    "gpu" => DoorKind::Gpu,
                    other => return Err(format!("--door {other}: software or gpu")),
                })
            }
            "--out" => out = Some(PathBuf::from(value()?)),
            "--compare" => o.compare = Some(value()?),
            "--keep" => o.keep = true,
            "--official" => {
                let v = value()?;
                let (name, file) = v
                    .split_once('=')
                    .ok_or_else(|| format!("--official {v}: not <name>=<file>"))?;
                o.official.push((name.to_string(), PathBuf::from(file)));
            }
            "--stream" => {
                let v = value()?;
                let (name, file) = v
                    .split_once('=')
                    .ok_or_else(|| format!("--stream {v}: not <name>=<file>"))?;
                o.streams.push((name.to_string(), PathBuf::from(file)));
            }
            "--stream-frames" => {
                o.stream_frames = value()?
                    .parse()
                    .map_err(|e| format!("--stream-frames: {e}"))?
            }
            "--frames" => {
                o.frames = value()?
                    .split(',')
                    .map(|f| f.parse::<usize>().map_err(|e| format!("--frames {f}: {e}")))
                    .collect::<Result<_, _>>()?
            }
            "--sizes" => {
                o.sizes = value()?.split(',').map(size).collect::<Result<_, _>>()?;
            }
            "--control" => {
                let v = value()?;
                o.control = if v == "none" {
                    None
                } else {
                    let (frame, at) = v
                        .split_once(':')
                        .ok_or_else(|| format!("--control {v}: not <frame>:<w>x<h>"))?;
                    Some((
                        frame.parse().map_err(|e| format!("--control {v}: {e}"))?,
                        size(at)?,
                    ))
                };
            }
            "--kit" => o.kit = true,
            "--kit-sizes" => {
                o.kit_sizes = value()?
                    .split(',')
                    .map(|s| {
                        if s == "own" {
                            Ok(None)
                        } else {
                            size(s).map(Some)
                        }
                    })
                    .collect::<Result<_, _>>()?
            }
            "--stress" => o.stress = true,
            "--arms" => {
                o.arms = value()?
                    .split(',')
                    .map(|a| match a {
                        "exact" => Ok(Arm::Exact),
                        "approximate" => Ok(Arm::Approximate),
                        other => Err(format!("--arms {other}: exact or approximate")),
                    })
                    .collect::<Result<_, _>>()?
            }
            "--threads" => o.threads = value()?.parse().map_err(|e| format!("--threads: {e}"))?,
            "--reps" => o.reps = value()?.parse().map_err(|e| format!("--reps: {e}"))?,
            "--only" => o.only.push(value()?),
            "--contract" => o.contract = true,
            "--sweep" => o.sweep = true,
            "--bound-cost" => o.bound_cost = true,
            "--bound-depths" => {
                o.bound_depths = value()?
                    .split(',')
                    .map(|d| d.parse::<u32>().map_err(|e| format!("--bound-depths {d}: {e}")))
                    .collect::<Result<_, _>>()?
            }
            "--depth-probe" => o.depth_probe = true,
            "--pin-only" => o.pin_only = true,
            "--expect-revision" => o.expect_revision = Some(value()?),
            "--expect-pin" => o.expect_pin = Some(value()?),
            "--expect-affinity" => o.expect_affinity = Some(value()?),
            "--conservative" => o.conservative = true,
            _ => return Err(format!("{arg}: {USAGE}")),
        }
    }
    o.door = door.ok_or(USAGE)?;
    o.out = out.ok_or(USAGE)?;
    if o.threads == 0 {
        return Err("--threads must be at least 1".into());
    }
    if !o.streams.is_empty() && o.stream_frames == 0 {
        return Err("--stream-frames must be at least 1".into());
    }
    let mut names: Vec<&str> = o
        .official
        .iter()
        .chain(&o.streams)
        .map(|(n, _)| n.as_str())
        .collect();
    names.sort_unstable();
    if let Some(w) = names.windows(2).find(|w| w[0] == w[1]) {
        return Err(format!("the stream name {} is given twice", w[0]));
    }
    Ok(o)
}

fn arm_name(arm: Arm) -> &'static str {
    match arm {
        Arm::Exact => "exact",
        Arm::Approximate => "approximate",
    }
}

pub(crate) fn secs(d: Duration) -> f64 {
    d.as_secs_f64()
}

fn stats_json(s: &DrawStats) -> Value {
    json!({
        "fragments": s.fragments,
        "batches": s.batches,
        "discarded_batches": s.discarded_batches,
        "rounds": s.rounds,
        "split_tiles": s.split_tiles,
        "deepest": s.deepest,
        "undecided": s.undecided,
        "coverage": s.coverage,
        "exact_relations": s.exact_relations,
        "pool_records": s.pool_records,
        "record_bytes": s.record_bytes,
        "chunks": s.chunks,
        "table_bytes": s.table_bytes,
        "table_chunk_bytes": s.table_chunk_bytes,
        "upload_s": secs(s.upload),
        "draw_s": secs(s.draw),
        "counting_s": secs(s.counting),
        "count_setup_s": s.count_setup.map(secs),
        "count_pass_s": s.count_pass.map(secs),
        "count_readback_s": s.count_readback.map(secs),
        "binding_batches": s.binding_batches.iter()
            .map(|(b, pool, n)| json!({"binding_mib": b >> 20, "pool_records": pool, "batches": n}))
            .collect::<Vec<_>>(),
    })
}

/// One stream state to draw at one size.
struct Case {
    name: String,
    group: &'static str,
    source: String,
    frame: usize,
    stream: Stream,
    width: u32,
    height: u32,
    control: bool,
}

/// `stream` with its view drawn at `width` by `height`: the same scene, its pixels resized, as a
/// render at another quality draws it.
pub(crate) fn resized(stream: &Stream, width: u32, height: u32) -> Result<Stream, String> {
    let view = stream.view().ok_or("the stream holds no view")?;
    if (view.pixel_width, view.pixel_height) == (width, height) {
        return Ok(stream.clone());
    }
    let mut out = stream.clone();
    let mut delta = Delta::new(Time { num: 0, den: 1 }, u64::MAX);
    delta.version = XF_VERSION;
    delta.view = Some(View {
        pixel_width: width,
        pixel_height: height,
        ..view.clone()
    });
    out.apply(&delta)
        .map_err(|e| format!("the view at {width} x {height}: {e}"))?;
    Ok(out)
}

/// The objects the frame draws (before the overlay), and each face group's parts in order.
pub(crate) fn held(stream: &Stream) -> (Vec<u32>, BTreeMap<u32, Vec<u32>>) {
    let mut objects = Vec::new();
    let mut groups: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for entry in stream.order() {
        let Some(record) = stream.record(entry.slot) else {
            continue;
        };
        if is_overlay(record) {
            continue;
        }
        match &record.body {
            Body::Instances(body) => objects.extend(body.objects.iter().copied()),
            Body::FaceGroup(_) => {
                objects.push(record.object);
                groups.entry(record.object).or_default().push(entry.part);
            }
            _ => objects.push(record.object),
        }
    }
    objects.sort_unstable();
    objects.dedup();
    for parts in groups.values_mut() {
        parts.sort_unstable();
        parts.dedup();
    }
    (objects, groups)
}

/// The core's leaves of every pixel, pixels in row order, each pixel's bottom first, read in
/// bands of rows.
pub(crate) fn core_leaves(stream: &Stream, width: u32, height: u32) -> Result<Vec<LeafRow>, String> {
    let mut out = Vec::new();
    let mut y0 = 0;
    while y0 < height {
        let y1 = (y0 + BAND_ROWS).min(height);
        let report = stream
            .contributors(0, y0, width, y1)
            .map_err(|e| format!("the core's contributor report: {e}"))?;
        let mut pixels: Vec<_> = report.into_iter().collect();
        pixels.sort_by_key(|((x, y), _)| (*y, *x));
        for ((x, y), pixel) in pixels {
            for (i, leaf) in pixel.leaves.iter().enumerate() {
                let above = pixel.leaves[i + 1..]
                    .iter()
                    .any(|o| o.object != leaf.object);
                let bits = u32::from(leaf.shown) * SHOWN
                    | u32::from(above) * ABOVE
                    | u32::from(pixel.crossing) * CROSSING;
                out.push([x, y, leaf.object, leaf.part, bits]);
            }
        }
        y0 = y1;
    }
    Ok(out)
}

/// Whether the prepared frame lies inside the prototype's declared subset (C5.4.9's M1: a frame
/// holding only triangles and path layers of one colour), and what puts it outside.
fn declared(data: &PreparedData) -> Value {
    let mut outside = Vec::new();
    if !data.blocks.is_empty() {
        outside.push(format!("{} point blocks", data.blocks.len()));
    }
    let gradient = data.layers.iter().filter(|l| l.paint == 1).count();
    if gradient > 0 {
        outside.push(format!("{gradient} layers of a linear gradient"));
    }
    let lit = data.layers.iter().filter(|l| l.paint == 2).count();
    if lit > 0 {
        outside.push(format!("{lit} layers lit across a face"));
    }
    json!({"in_subset": outside.is_empty(), "outside": outside})
}

/// A cycle in a graph given as each node's successors, as its nodes in order.
fn find_cycle(next: &[Vec<usize>]) -> Option<Vec<usize>> {
    let n = next.len();
    let mut state = vec![0u8; n];
    let mut path: Vec<usize> = Vec::new();
    fn visit(
        v: usize,
        next: &[Vec<usize>],
        state: &mut [u8],
        path: &mut Vec<usize>,
    ) -> Option<Vec<usize>> {
        state[v] = 1;
        path.push(v);
        for &u in &next[v] {
            if state[u] == 1 {
                let at = path.iter().position(|&p| p == u).expect("on the path");
                return Some(path[at..].to_vec());
            }
            if state[u] == 0
                && let Some(c) = visit(u, next, state, path)
            {
                return Some(c);
            }
        }
        path.pop();
        state[v] = 2;
        None
    }
    (0..n).find_map(|v| {
        if state[v] == 0 {
            visit(v, next, &mut state, &mut path)
        } else {
            None
        }
    })
}

/// Whether the cycle stress exercises the cycle it stands for, from the drawer's own trace of its
/// resolve (`Drawer::draw_resolve_traced`, `TracedPixel::pairs`): each pixel's pairs decided
/// front and behind, read as one object in front of another. The three bands each pass over the
/// next and under the one before, so no one order of the three holds across the frame: the
/// witness is a cycle of three objects among the pairs the resolve decided, each edge at a pixel
/// named: a counterexample to a global sort, not a cyclic resolve in one pixel. A pixel whose own
/// pairs cycle is recorded too where one is found; this geometry is not built to make one (that
/// proof is task 5's deep non-transitive probe).
fn cycle_witness(
    drawer: &mut Drawer,
    data: &PreparedData,
    leaves: &[arachne_gpu::drawer::ReportedLeaf],
) -> Value {
    use std::collections::BTreeSet;
    let mut objects: BTreeMap<(u32, u32), BTreeSet<u32>> = BTreeMap::new();
    for l in leaves {
        objects.entry((l.x, l.y)).or_default().insert(l.object);
    }
    // For each pair of objects, a few pixels both cover: the first, the middle, the last.
    let mut by_pair: BTreeMap<(u32, u32), Vec<(u32, u32)>> = BTreeMap::new();
    for (&p, o) in &objects {
        let o: Vec<u32> = o.iter().copied().collect();
        for i in 0..o.len() {
            for j in i + 1..o.len() {
                by_pair.entry((o[i], o[j])).or_default().push(p);
            }
        }
    }
    let side = (f64::from(MOST_TRACED).sqrt()) as u32;
    let mut windows: BTreeSet<(u32, u32)> = BTreeSet::new();
    for pixels in by_pair.values() {
        for k in [0, pixels.len() / 2, pixels.len() - 1] {
            let (x, y) = pixels[k];
            windows.insert((x - x % side, y - y % side));
        }
    }
    let mut edges: BTreeMap<(u32, u32), (u32, u32)> = BTreeMap::new();
    let mut pixel_cycle = Value::Null;
    for &(x0, y0) in windows.iter().take(32) {
        let traced = match drawer.draw_resolve_traced(data, [x0, y0, x0 + side, y0 + side]) {
            Ok((_, t)) => t,
            Err(e) => return json!({"exercised": false, "error": e.to_string()}),
        };
        for (&(px, py), pixel) in &traced {
            let object = |i: usize| {
                data.entries
                    .get(pixel.entries[i].0 as usize)
                    .map(|e| e.object)
            };
            let mut next = vec![Vec::new(); pixel.entries.len()];
            for &(a, b, front, _) in &pixel.pairs {
                let Some(f) = front else { continue };
                let behind = if f == a { b } else { a };
                next[f].push(behind);
                if let (Some(fo), Some(bo)) = (object(f), object(behind))
                    && fo != bo
                {
                    edges.entry((fo, bo)).or_insert((px, py));
                }
            }
            if pixel_cycle.is_null()
                && let Some(cycle) = find_cycle(&next)
            {
                let distinct: BTreeSet<u32> = cycle.iter().filter_map(|&i| object(i)).collect();
                if distinct.len() >= 3 {
                    pixel_cycle = json!({"pixel": [px, py],
                        "objects": cycle.iter().map(|&i| object(i)).collect::<Vec<_>>()});
                }
            }
        }
    }
    // A cycle of three objects among the pairs decided: a over b, b over c, c over a (a pair
    // decided both ways, at two pixels, is no cycle of three by itself).
    let objects: Vec<u32> = edges
        .keys()
        .flat_map(|&(a, b)| [a, b])
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let over = |a: u32, b: u32| edges.contains_key(&(a, b));
    let cycle: Option<Vec<u32>> = objects.iter().find_map(|&a| {
        objects.iter().find_map(|&b| {
            objects
                .iter()
                .find(|&&c| a != b && b != c && a != c && over(a, b) && over(b, c) && over(c, a))
                .map(|&c| vec![a, b, c])
        })
    });
    let exercised = cycle.as_ref().is_some_and(|c| c.len() >= 3);
    let at = |a: u32, b: u32| edges.get(&(a, b)).map(|p| json!([p.0, p.1]));
    json!({
        "exercised": exercised,
        "cycle": cycle.as_ref().map(|c| (0..c.len()).map(|k| {
            let (a, b) = (c[k], c[(k + 1) % c.len()]);
            json!({"front": a, "behind": b, "at": at(a, b)})
        }).collect::<Vec<_>>()),
        "decided": edges.iter().map(|(&(a, b), p)| json!({"front": a, "behind": b, "at": [p.0, p.1]}))
            .collect::<Vec<_>>(),
        "windows_traced": windows.len().min(32),
        "pixel_cycle": pixel_cycle,
    })
}

fn drawer_leaves(leaves: &[arachne_gpu::drawer::ReportedLeaf]) -> Vec<LeafRow> {
    leaves
        .iter()
        .map(|l| {
            let bits = u32::from(l.shown) * SHOWN
                | u32::from(l.above) * ABOVE
                | u32::from(l.crossing) * CROSSING;
            [l.x, l.y, l.object, l.part, bits]
        })
        .collect()
}

/// Pixels whose leaves differ between two reports in row order, the pixels the drawer flagged
/// left out: `(pixels compared, pixels apart, first apart)`.
fn leaves_apart(core: &[LeafRow], ours: &[LeafRow], flags: &[u8], width: u32) -> (u64, u64, Value) {
    let groups = |rows: &[LeafRow]| {
        let mut out: Vec<((u32, u32), usize, usize)> = Vec::new();
        let mut start = 0;
        for i in 1..=rows.len() {
            if i == rows.len() || (rows[i][1], rows[i][0]) != (rows[start][1], rows[start][0]) {
                out.push(((rows[start][1], rows[start][0]), start, i));
                start = i;
            }
        }
        out
    };
    let (a, b) = (groups(core), groups(ours));
    let flagged =
        |(y, x): (u32, u32)| flags[(y * width + x) as usize] & (UNDECIDED | COVERAGE) != 0;
    let (mut i, mut j) = (0, 0);
    let (mut compared, mut apart) = (0u64, 0u64);
    let mut first = Value::Null;
    while i < a.len() || j < b.len() {
        let ka = a.get(i).map(|g| g.0);
        let kb = b.get(j).map(|g| g.0);
        let key = match (ka, kb) {
            (Some(x), Some(y)) => x.min(y),
            (Some(x), None) => x,
            (None, Some(y)) => y,
            (None, None) => break,
        };
        let ra = if ka == Some(key) {
            i += 1;
            &core[a[i - 1].1..a[i - 1].2]
        } else {
            &[][..]
        };
        let rb = if kb == Some(key) {
            j += 1;
            &ours[b[j - 1].1..b[j - 1].2]
        } else {
            &[][..]
        };
        if flagged(key) {
            continue;
        }
        compared += 1;
        if ra != rb {
            apart += 1;
            if first.is_null() {
                first = json!({"x": key.1, "y": key.0, "core": ra, "drawer": rb});
            }
        }
    }
    (compared, apart, first)
}

/// The object a row of the export draws for: its entry's member for an `instances` record's row,
/// else its entry's object.
fn row_object(data: &PreparedData, order: u32, sub: u32) -> u32 {
    let entry = &data.entries[order as usize];
    if entry.per_member > 0 {
        data.entry_objects[(entry.members[0] + sub / entry.per_member) as usize]
    } else {
        entry.object
    }
}

/// `data` without the rows that draw `object`, and how many rows went.
fn without(data: &PreparedData, object: u32) -> (PreparedData, usize) {
    let keep_t: Vec<bool> = data
        .triangles
        .iter()
        .map(|t| row_object(data, t.order, t.sub) != object)
        .collect();
    let keep_l: Vec<bool> = data
        .layers
        .iter()
        .map(|l| row_object(data, l.order, l.sub) != object)
        .collect();
    let keep_b: Vec<bool> = data
        .blocks
        .iter()
        .map(|b| row_object(data, b.order, 0) != object)
        .collect();
    let gone: usize = [&keep_t, &keep_l, &keep_b]
        .iter()
        .map(|k| k.iter().filter(|kept| !**kept).count())
        .sum();
    let mut out = data.clone();
    let mut it = keep_t.iter();
    out.triangles
        .retain(|_| *it.next().expect("one flag a row"));
    let mut it = keep_l.iter();
    out.layers.retain(|_| *it.next().expect("one flag a row"));
    let mut it = keep_b.iter();
    out.blocks.retain(|_| *it.next().expect("one flag a row"));
    (out, gone)
}

/// The control's object: among the objects the core shows on fewer pixels than half a cluster,
/// the one at the median of their shown pixels (ties by id), so that taking it out can move no
/// cluster; else the one shown on fewest pixels.
fn control_object(core: &[LeafRow], held: &[u32], cluster: f64) -> Option<(u32, u64)> {
    let mut shown: HashMap<u32, (u64, (u32, u32))> = HashMap::new();
    for row in core {
        if row[4] & SHOWN == 0 {
            continue;
        }
        let at = (row[0], row[1]);
        let entry = shown.entry(row[2]).or_insert((0, (u32::MAX, u32::MAX)));
        if entry.1 != at {
            entry.0 += 1;
            entry.1 = at;
        }
    }
    let mut all: Vec<(u64, u32)> = held
        .iter()
        .filter_map(|o| shown.get(o).map(|(n, _)| (*n, *o)))
        .filter(|(n, _)| *n > 0)
        .collect();
    all.sort_unstable();
    let small: Vec<(u64, u32)> = all
        .iter()
        .copied()
        .filter(|(n, _)| (*n as f64) < cluster / 2.0)
        .collect();
    let pick = if small.is_empty() {
        all.first().copied()
    } else {
        Some(small[small.len() / 2])
    };
    pick.map(|(n, o)| (o, n))
}

/// Whether the drawer's error is a typed refusal of the workload (`render.unsupported`), recorded
/// by name and no failure; any other (the device's, malformed input) is the harness's failure.
pub(crate) fn refused_by_drawer(e: &arachne_gpu::DrawError) -> bool {
    matches!(e, arachne_gpu::DrawError::Unsupported(_))
}

pub(crate) fn write_bytes(path: &Path, bytes: &[u8]) -> Result<(), String> {
    fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}

pub(crate) fn write_leaves(path: &Path, rows: &[LeafRow]) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(rows.len() * 20);
    for row in rows {
        for v in row {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    write_bytes(path, &bytes)
}

struct Run {
    o: Options,
    drawers: HashMap<(u32, u32), Drawer>,
    written: Vec<String>,
    /// This run's id, in its manifest and every case's record.
    id: String,
    /// The cases that failed (an error that is not a refusal) or whose comparison did.
    failures: Vec<String>,
    /// The bindings the exact arm's extra lap packs the frame's batches at: [`PROBED`] and the
    /// adapter's largest storage binding.
    bindings: [u64; 8],
}

impl Run {
    fn drawer(&mut self, width: u32, height: u32) -> Result<&mut Drawer, String> {
        if !self.drawers.contains_key(&(width, height)) {
            let opened = match self.o.door {
                DoorKind::Software => arachne_gpu::testing::software_drawer(width, height),
                DoorKind::Gpu => Drawer::open(width, height),
            }
            .map_err(|e| format!("a drawer of {width} x {height}: {e}"))?;
            self.drawers.insert((width, height), opened);
        }
        Ok(self.drawers.get_mut(&(width, height)).expect("just opened"))
    }

    fn wanted(&self, name: &str) -> bool {
        self.o.only.is_empty() || self.o.only.iter().any(|p| name.starts_with(p.as_str()))
    }

    /// One case: drawn, written, compared. A failure that is not a refusal is written as the
    /// case's error, and the run goes on.
    fn case(&mut self, case: Case) -> Result<(), String> {
        if !self.wanted(&case.name) {
            return Ok(());
        }
        let name = case.name.clone();
        let source = case.source.clone();
        let (group, frame, size) = (case.group, case.frame, [case.width, case.height]);
        if let Err(error) = self.case_inner(case) {
            eprintln!("case {name}: FAILED: {error}");
            self.failures.push(format!("{name}: {error}"));
            let record = json!({"run": self.id, "name": name, "group": group, "source": source,
                                "frame": frame, "size": size, "threads": self.o.threads,
                                "error": error});
            let path = self.o.out.join(format!("{name}.json"));
            write_bytes(
                &path,
                serde_json::to_string_pretty(&record)
                    .expect("json")
                    .as_bytes(),
            )?;
        }
        Ok(())
    }

    fn case_inner(&mut self, case: Case) -> Result<(), String> {
        let (w, h) = (case.width, case.height);
        let dir = self.o.out.clone();
        let file = |suffix: &str| dir.join(format!("{}.{suffix}", case.name));
        eprintln!("case {} ({w} x {h})", case.name);
        let started = Instant::now();
        let mut record = json!({
            "run": self.id,
            "name": case.name,
            "group": case.group,
            "source": case.source,
            "frame": case.frame,
            "size": [w, h],
            "threads": self.o.threads,
        });
        let (objects, groups) = held(&case.stream);
        let mut held_bytes = Vec::with_capacity(objects.len() * 4);
        for o in &objects {
            held_bytes.extend_from_slice(&o.to_le_bytes());
        }
        write_bytes(&file("held"), &held_bytes)?;
        record["objects"] = json!(objects.len());
        record["groups"] = json!(
            groups
                .iter()
                .map(|(o, p)| json!([o, p]))
                .collect::<Vec<_>>()
        );

        // The core: its prepared frame, its own draw of it, the export, its leaves.
        let t = Instant::now();
        let prepared = match case.stream.prepared(w, h) {
            Ok(p) => p,
            Err(e) => {
                let key = if matches!(e, arachne_core::stream::DrawError::Unsupported(_)) {
                    "refused"
                } else {
                    self.failures
                        .push(format!("{}: the core's preparation: {e}", case.name));
                    "error"
                };
                record["core"] = json!({"prepare_wall_s": secs(t.elapsed())});
                record["core"][key] = json!(e.to_string());
                return self.finish(&case.name, record, started, false);
            }
        };
        let prepare_wall = t.elapsed();
        let t = Instant::now();
        let rendered = prepared
            .rasterize(self.o.threads)
            .map_err(|e| format!("{}: the core's draw of its prepared frame: {e}", case.name))?;
        let rasterize = t.elapsed();
        let t = Instant::now();
        let data = prepared.export();
        let export = t.elapsed();
        let stages: Vec<Value> = prepared
            .stages()
            .iter()
            .map(|(n, d)| json!([n, secs(*d)]))
            .collect();
        let preparation = prepared.preparation();
        drop(prepared);
        write_bytes(&file("core.rgba"), &rendered.rgba)?;
        record["core"] = json!({
            "preparation_s": secs(preparation),
            "prepare_wall_s": secs(prepare_wall),
            "stages": stages,
            "rasterize_s": secs(rasterize),
            "whole_s": secs(preparation + rasterize),
            "export_s": secs(export),
            "rows": {"triangles": data.triangles.len(), "layers": data.layers.len(),
                     "blocks": data.blocks.len(), "edges": data.edges.len(),
                     "registry": data.registry.len(),
                     "registry_points": data.registry_points.len()},
            "labels": data.labels.is_some(),
            "needs": data.needs,
        });
        record["declared"] = declared(&data);

        // The core's leaves, read once an arm has drawn (a frame every arm refuses is compared
        // with nothing).
        let mut core: Option<Vec<LeafRow>> = None;
        let mut arms = serde_json::Map::new();
        let mut failed: Vec<String> = Vec::new();
        let bindings = self.bindings;
        for arm in self.o.arms.clone() {
            let name = arm_name(arm);
            let reps = self.o.reps;
            let drawer = self.drawer(w, h)?;
            drawer.set_arm(arm);
            let t = Instant::now();
            let reported = drawer.draw_reported(&data);
            let wall = t.elapsed();
            let reported = match reported {
                Ok(r) => r,
                Err(e) => {
                    let key = if refused_by_drawer(&e) {
                        "refused"
                    } else {
                        failed.push(format!("{} {name}: {e}", case.name));
                        "error"
                    };
                    let mut entry = json!({"wall_s": secs(wall)});
                    entry[key] = json!(e.to_string());
                    arms.insert(name.into(), entry);
                    continue;
                }
            };
            let ours = drawer_leaves(&reported.leaves);
            // A bound case also times the reported draw (its leaves' placement runs only there).
            // The frame drew once: a lap of it that does not is the harness's failure.
            let mut reported_timings = Vec::new();
            if case.group == "bound" {
                for _ in 0..reps {
                    let t = Instant::now();
                    match drawer.draw_reported(&data) {
                        Ok(r) => reported_timings
                            .push(json!({"wall_s": secs(t.elapsed()), "stats": stats_json(&r.drawn.stats)})),
                        Err(e) => {
                            failed.push(format!("{} {name}: a timed reported lap: {e}", case.name));
                            reported_timings.push(json!({"error": e.to_string()}))
                        }
                    }
                }
            }
            let mut timings = Vec::new();
            for _ in 0..reps {
                let t = Instant::now();
                match drawer.draw_data(&data) {
                    Ok(d) => timings
                        .push(json!({"wall_s": secs(t.elapsed()), "stats": stats_json(&d.stats)})),
                    // The frame drew once: a lap of it that does not is the harness's failure.
                    Err(e) => {
                        failed.push(format!("{} {name}: a timed lap: {e}", case.name));
                        timings.push(json!({"error": e.to_string()}))
                    }
                }
            }
            // One lap more, apart from the timed ones: the count's pass and its read-back
            // waited for apart, and the batches packed again at other bindings.
            let mut split_lap = Value::Null;
            let mut witness = Value::Null;
            if matches!(arm, Arm::Exact) {
                drawer.tune(Tuning {
                    split_count: true,
                    probe_bindings: bindings,
                    ..Default::default()
                });
                let t = Instant::now();
                split_lap = match drawer.draw_data(&data) {
                    Ok(d) => json!({"wall_s": secs(t.elapsed()), "stats": stats_json(&d.stats)}),
                    Err(e) => {
                        failed.push(format!("{} {name}: the split lap: {e}", case.name));
                        json!({"error": e.to_string()})
                    }
                };
                drawer.tune(Tuning::default());
                if case.name.starts_with("stress-cycle-of-three") {
                    witness = cycle_witness(drawer, &data, &reported.leaves);
                    if let Some(e) = witness.get("error") {
                        failed.push(format!("{} the witness's trace: {e}", case.name));
                    }
                }
            }
            if core.is_none() {
                let t = Instant::now();
                let leaves = core_leaves(&case.stream, w, h)?;
                record["core"]["leaves_s"] = json!(secs(t.elapsed()));
                record["core"]["leaves"] = json!(leaves.len());
                write_leaves(&file("core.leaves"), &leaves)?;
                core = Some(leaves);
            }
            let core = core.as_ref().expect("read just now");
            let drawn = &reported.drawn;
            let mut resolves_apart = 0u64;
            for p in 0..rendered.resolves.len() {
                if drawn.flags[p] & (UNDECIDED | COVERAGE) == 0
                    && drawn.resolves[p] != rendered.resolves[p]
                {
                    resolves_apart += 1;
                }
            }
            let (compared, apart, first) = leaves_apart(core, &ours, &drawn.flags, w);
            // A bound case's deepest pixel by the core's leaves: how many, how the drawer resolved
            // it (1 fast, 2 coverage, 3 sample), and whether its leaves meet a crossing.
            let deep_pixel = (case.group == "bound").then(|| {
                let mut per: HashMap<(u32, u32), u32> = HashMap::new();
                for row in core {
                    *per.entry((row[0], row[1])).or_default() += 1;
                }
                let (&(x, y), &leaves) = per.iter().max_by_key(|(at, n)| (**n, std::cmp::Reverse(**at)))?;
                let p = (y * w + x) as usize;
                let crossing = ours.iter().any(|r| r[0] == x && r[1] == y && r[4] & CROSSING != 0);
                Some(json!({"x": x, "y": y, "core_leaves": leaves, "resolve": drawn.resolves[p],
                            "crossing": crossing}))
            }).flatten();
            // What the deep pixel's own resolve did in its ranks, from a traced draw outside the
            // timed ones: which of the rank's paths the case reaches, counted. Only the trace's
            // resolve counts (the timed draws' does not), so its frame must be theirs.
            let mut deep_pixel = deep_pixel;
            if let Some(deep) = deep_pixel.as_mut()
                && let (Some(x), Some(y)) = (deep["x"].as_u64(), deep["y"].as_u64())
            {
                let (x, y) = (x as u32, y as u32);
                match drawer.draw_resolve_traced(&data, [x, y, x + 1, y + 1]) {
                    Ok((counted, traced)) => {
                        if counted.rgba != drawn.rgba
                            || counted.resolves != drawn.resolves
                            || counted.flags != drawn.flags
                        {
                            return Err(format!(
                                "{}: the trace's counting resolve drew another frame than the \
                                 drawer's own",
                                case.name
                            ));
                        }
                        let Some(t) = traced.get(&(x, y)) else {
                            return Err(format!(
                                "{}: the trace did not trace its deep pixel ({x}, {y})",
                                case.name
                            ));
                        };
                        let r = t.rank;
                        if r.calls == 0 {
                            return Err(format!(
                                "{}: the trace counted no rank at its deep pixel",
                                case.name
                            ));
                        }
                        deep["rank"] = json!({"calls": r.calls, "one_order": r.one_order,
                                              "picks": r.picks, "scans": r.scans,
                                              "fallbacks": r.fallbacks,
                                              "cycle_exits": r.cycle_exits,
                                              "traced_resolve": t.resolve,
                                              "same_frame": true});
                    }
                    Err(e) if refused_by_drawer(&e) => {
                        deep["rank"] = json!({"refused": e.to_string()})
                    }
                    Err(e) => {
                        failed.push(format!("{} {name}: the deep pixel's trace: {e}", case.name));
                        deep["rank"] = json!({"error": e.to_string()})
                    }
                }
            }
            write_bytes(&file(format!("{name}.rgba").as_str()), &drawn.rgba)?;
            write_bytes(&file(format!("{name}.flags").as_str()), &drawn.flags)?;
            write_leaves(&file(format!("{name}.leaves").as_str()), &ours)?;
            arms.insert(
                name.into(),
                json!({
                    "reported": {"wall_s": secs(wall), "stats": stats_json(&drawn.stats)},
                    "timings": timings,
                    "reported_timings": reported_timings,
                    "deep_pixel": deep_pixel,
                    "resolves_apart": resolves_apart,
                    "leaves": ours.len(),
                    "leaf_pixels_compared": compared,
                    "leaf_pixels_apart": apart,
                    "first_leaf_pixel_apart": first,
                    "split_lap": split_lap,
                    "cycle_witness": witness,
                }),
            );
        }
        record["arms"] = Value::Object(arms);

        // The extra batches' cost: the exact arm's frame again with the pool at a half and a
        // quarter of what the binding holds (more batches, nothing requested above the default),
        // for a line of wall time against batches.
        if self.o.sweep && core.is_some() && case.group == "official" && (w, h) == (1920, 1080) {
            let drawer = self.drawer(w, h)?;
            drawer.set_arm(Arm::Exact);
            let full = drawer.pool_records();
            let mut rows = Vec::new();
            for share in [1u64, 2, 4] {
                drawer.tune(arachne_gpu::drawer::Tuning {
                    pool_records: Some(full / share),
                    ..Default::default()
                });
                let t = Instant::now();
                rows.push(match drawer.draw_data(&data) {
                    Ok(d) => json!({"pool_records": full / share, "wall_s": secs(t.elapsed()),
                                    "stats": stats_json(&d.stats)}),
                    Err(e) if refused_by_drawer(&e) => {
                        json!({"pool_records": full / share, "refused": e.to_string()})
                    }
                    Err(e) => {
                        failed.push(format!("{} the sweep at {}: {e}", case.name, full / share));
                        json!({"pool_records": full / share, "error": e.to_string()})
                    }
                });
            }
            drawer.tune(arachne_gpu::drawer::Tuning::default());
            record["sweep"] = json!(rows);
        }

        if self.o.conservative && !data.triangles.is_empty() {
            let software = self.o.door == DoorKind::Software;
            record["conservative"] = match arachne_gpu::bench::conservative::measure(
                &data, software, 3,
            ) {
                Ok(arachne_gpu::bench::conservative::Reading::Unavailable { reason, adapter }) => {
                    json!({"unavailable": reason, "adapter": adapter})
                }
                Ok(arachne_gpu::bench::conservative::Reading::Measured {
                    adapter,
                    triangles,
                    box_pixels,
                    boxes,
                    conservative,
                    plain,
                }) => {
                    let side = |v: &arachne_gpu::bench::conservative::Visited| {
                        json!({"fragments": v.fragments,
                               "timing": "draw submission to completion; excludes its counter read-back",
                               "laps_s": v.laps.iter().map(|d| secs(*d)).collect::<Vec<_>>()})
                    };
                    json!({"adapter": adapter, "triangles": triangles, "box_pixels": box_pixels,
                           "boxes": side(&boxes), "conservative": side(&conservative),
                           "plain": side(&plain)})
                }
                Err(e) => {
                    failed.push(format!("{} the conservative bench device: {e}", case.name));
                    json!({"error": e})
                }
            };
        }

        // The synthetic depth probe: a see-through pixel of the frame's deepest count resolved
        // alone, beside a reference draw of one fragment. The exact arm drew the frame, so a probe
        // that does not draw is the harness's failure.
        let deepest = record["arms"]["exact"]["reported"]["stats"]["deepest"].as_u64();
        if self.o.depth_probe && case.group == "official" && let Some(depth) = deepest {
            record["depth_probe"] = match self.depth_probe(depth as u32) {
                Ok(row) => row,
                Err(e) => {
                    failed.push(format!("{} the depth probe: {e}", case.name));
                    json!({"depth": depth, "error": e})
                }
            };
        }

        let cluster = 0.0002 * f64::from(w) * f64::from(h);
        let control = match (&core, case.control) {
            (Some(core), true) => control_object(core, &objects, cluster),
            _ => None,
        };
        if case.control && core.is_none() {
            record["control"] = json!({"refused": "every arm refused the frame"});
        } else if let Some((object, shown)) = control {
            let (data, rows) = without(&data, object);
            let drawer = self.drawer(w, h)?;
            drawer.set_arm(Arm::Exact);
            let t = Instant::now();
            record["control"] = match drawer.draw_reported(&data) {
                Ok(r) => {
                    write_bytes(&file("control.rgba"), &r.drawn.rgba)?;
                    write_bytes(&file("control.flags"), &r.drawn.flags)?;
                    write_leaves(&file("control.leaves"), &drawer_leaves(&r.leaves))?;
                    json!({"object": object, "shown_pixels": shown, "rows_removed": rows,
                           "wall_s": secs(t.elapsed()), "stats": stats_json(&r.drawn.stats)})
                }
                Err(e) if refused_by_drawer(&e) => {
                    json!({"object": object, "refused": e.to_string()})
                }
                Err(e) => {
                    failed.push(format!("{} the control: {e}", case.name));
                    json!({"object": object, "error": e.to_string()})
                }
            };
        } else if case.control {
            record["control"] = json!({"refused": "no object the core shows"});
        }
        let drawn = core.is_some();
        self.failures.extend(failed);
        self.finish(&case.name, record, started, drawn)
    }

    /// One see-through pixel of `depth` fragments alone in a tile (`deep_pixel`), and the same
    /// draw of a single fragment (the reference): each the exact arm's median of `--reps` draws (at
    /// least three) after one untimed draw, the read-back's wait included.
    fn depth_probe(&mut self, depth: u32) -> Result<Value, String> {
        let reps = self.o.reps.max(3);
        let mut row = json!({"depth": depth});
        for (key, d) in [("probe", depth), ("reference", 1)] {
            let data = deep_pixel(0, d, Deep::Apart)?
                .prepared(BOUND_TILE, BOUND_TILE)
                .map_err(|e| format!("the depth probe's pixel of {d}: {e}"))?
                .export();
            let drawer = self.drawer(BOUND_TILE, BOUND_TILE)?;
            drawer.set_arm(Arm::Exact);
            let mut times = Vec::new();
            for _ in 0..=reps {
                let t = Instant::now();
                let drawn = drawer.draw_data(&data).map_err(|e| format!("the depth probe's pixel of {d}: {e}"))?;
                if drawn.stats.deepest != d {
                    return Err(format!("the depth probe's pixel holds {}, not {d}", drawn.stats.deepest));
                }
                times.push(secs(t.elapsed()));
            }
            // The first draw of a drawer pays its lazy compiles; it is not one of the reps.
            times.remove(0);
            let mut sorted = times.clone();
            sorted.sort_by(f64::total_cmp);
            row[key] = json!({"depth": d, "median_s": sorted[sorted.len() / 2], "times_s": times});
        }
        Ok(row)
    }

    /// Writes the case's record, runs the comparison, deletes the frames and leaves.
    fn finish(
        &mut self,
        name: &str,
        mut record: Value,
        started: Instant,
        drawn: bool,
    ) -> Result<(), String> {
        record["case_wall_s"] = json!(secs(started.elapsed()));
        let dir = self.o.out.clone();
        let path = dir.join(format!("{name}.json"));
        write_bytes(
            &path,
            serde_json::to_string_pretty(&record)
                .expect("json")
                .as_bytes(),
        )?;
        if drawn && let Some(command) = &self.o.compare {
            let t = Instant::now();
            let status = Command::new("sh")
                .arg("-c")
                .arg(format!("{command} {} {name}", dir.display()))
                .status()
                .map_err(|e| format!("{name}: the comparison could not start: {e}"))?;
            eprintln!(
                "case {name}: compared in {:.1}s ({status})",
                secs(t.elapsed())
            );
            // The comparison's own record must be this run's.
            let compared: Option<Value> =
                fs::read_to_string(dir.join(format!("{name}.compare.json")))
                    .ok()
                    .and_then(|t| serde_json::from_str(&t).ok());
            let ours = compared
                .as_ref()
                .is_some_and(|c| c["run"] == json!(self.id));
            record["compare_exit"] = json!(status.code());
            write_bytes(
                &path,
                serde_json::to_string_pretty(&record)
                    .expect("json")
                    .as_bytes(),
            )?;
            if !status.success() || !ours {
                eprintln!(
                    "case {name}: the comparison failed ({status}, this run's record: {ours}); its inputs are kept"
                );
                self.failures.push(format!(
                    "{name}: the comparison failed ({status}, this run's record: {ours})"
                ));
                self.written.push(name.to_string());
                return Ok(());
            }
        }
        if !self.o.keep {
            for entry in fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))? {
                let entry = entry.map_err(|e| e.to_string())?;
                let file = entry.file_name().to_string_lossy().into_owned();
                let ours = file.strip_prefix(name).and_then(|r| r.strip_prefix('.'));
                // Frames and leaves go; a side's flags stay when any pixel is flagged.
                let Some(rest) = ours else { continue };
                let drop = if rest.ends_with(".flags") {
                    fs::read(entry.path())
                        .map_err(|e| e.to_string())?
                        .iter()
                        .all(|&b| b == 0)
                } else {
                    rest.ends_with(".rgba") || rest.ends_with(".leaves") || rest == "held"
                };
                if drop {
                    fs::remove_file(entry.path()).map_err(|e| e.to_string())?;
                }
            }
        }
        eprintln!("case {name}: {:.1}s", secs(started.elapsed()));
        self.written.push(name.to_string());
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// The official streams and the fixture contract of the scale scenes.

fn shapes_of(deltas: &[Delta]) -> HashMap<Key, Shape> {
    let mut out = HashMap::new();
    for d in deltas {
        for s in &d.upload {
            out.entry(s.key()).or_insert_with(|| s.clone());
        }
    }
    out
}

fn theta_of(view: &View) -> Option<(f64, f64)> {
    match &view.camera {
        Camera::ThreeD(c) => Some((c.phi, c.theta)),
        _ => None,
    }
}

/// The scale scenes' fixture contract (C5.4.2's plan, "What a fixture is on disk" and the two
/// scale scenes): counts, size, instants, poses, geometry and the record's shape, as checks.
fn contract(name: &str, deltas: &[Delta], counts: &Value) -> Value {
    let mut checks: Vec<Value> = Vec::new();
    let mut check = |what: &str, ok: bool, found: Value| {
        checks.push(json!({"check": what, "ok": ok, "found": found}));
    };
    check(
        "frames: one warm-up and 100 timed",
        deltas.len() == 101,
        json!(deltas.len()),
    );
    let instants = deltas
        .iter()
        .enumerate()
        .all(|(k, d)| d.t.den != 0 && d.t.num * 15 == k as i64 * d.t.den);
    check(
        "instants: frame k at k/15 s",
        instants,
        json!(deltas.last().map(|d| [d.t.num, d.t.den])),
    );
    let Some(view) = deltas.first().and_then(|d| d.view.as_ref()) else {
        check("the first frame sets the view", false, Value::Null);
        return json!({"stream": name, "checks": checks});
    };
    check(
        "size: 1920 x 1080 (the timing mode)",
        (view.pixel_width, view.pixel_height) == (1920, 1080),
        json!([view.pixel_width, view.pixel_height]),
    );
    check(
        "frame: CE's 14.22 x 8 units, to 32-bit precision (the extracted scenes store it so)",
        (view.frame_width - 14.222222222222221).abs() < 1e-6
            && (view.frame_height - 8.0).abs() < 1e-6,
        json!([view.frame_width, view.frame_height]),
    );
    let first_pose = theta_of(view);
    let poses: Vec<Value> = deltas
        .iter()
        .enumerate()
        .filter_map(|(k, d)| {
            d.view
                .as_ref()
                .and_then(theta_of)
                .map(|(p, t)| json!([k, p, t]))
        })
        .collect();
    let shapes = shapes_of(deltas);
    let first = &deltas[0];
    let kinds: Vec<String> = first.set.iter().map(|r| r.kind.name()).collect();
    let n_sets = deltas.iter().filter(|d| !d.set.is_empty()).count();
    // The view's invariants: every view a frame sets is the first's but for the camera's turn.
    let unturned = |v: &View| {
        let mut v = v.clone();
        if let (Camera::ThreeD(c), Camera::ThreeD(f)) = (&mut v.camera, &view.camera) {
            c.theta = f.theta;
        }
        v
    };
    let changed: Vec<usize> = deltas
        .iter()
        .enumerate()
        .filter(|(_, d)| d.view.as_ref().is_some_and(|v| unturned(v) != *view))
        .map(|(k, _)| k)
        .collect();
    check(
        "view invariance: every frame's view the first's but for the camera's theta",
        changed.is_empty(),
        json!({"views": poses.len(), "differing_frames": changed}),
    );
    let instances_of = |d: &Delta| -> Option<Instances> {
        d.set.iter().find_map(|r| match &r.body {
            Body::Instances(i) => Some(i.clone()),
            _ => None,
        })
    };
    match name {
        "spheres" => {
            check(
                "pose: 3D camera at phi 1.05, theta -1.2, still (set once)",
                first_pose.is_some_and(|(p, t)| (p - 1.05).abs() < 1e-6 && (t + 1.2).abs() < 1e-6)
                    && poses.len() == 1,
                json!(poses.iter().take(3).collect::<Vec<_>>()),
            );
            let record = first.set.first();
            let members = record.and_then(|r| match &r.body {
                Body::Instances(i) => Some(i.objects.len()),
                _ => None,
            });
            check(
                "record: one instances record",
                kinds == ["instances"],
                json!(kinds),
            );
            check(
                "count: 10,000 placements",
                members == Some(10_000),
                json!(members),
            );
            // A UV sphere: every vertex at one distance from their centre, in 9 rings of 16
            // about one axis (the poles' rings repeated), and 2 x 16 x 7 triangles.
            let sphere = record.and_then(|r| r.geometry.shape_a).and_then(|k| shapes.get(&k)).map(|s| match s.data() {
                ShapeData::Mesh { positions, triangles, .. } => {
                    let n = positions.len().max(1) as f64;
                    let c: [f64; 3] = std::array::from_fn(|k| positions.iter().map(|p| p[k]).sum::<f64>() / n);
                    let radii: Vec<f64> = positions
                        .iter()
                        .map(|p| ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2)).sqrt())
                        .collect();
                    let r = radii.iter().copied().fold(0.0, f64::max);
                    let round = radii.iter().all(|x| (x - r).abs() <= 1e-6 * r.max(1.0));
                    let rings: Vec<Vec<usize>> = (0..3)
                        .map(|k| {
                            let mut levels: BTreeMap<i64, usize> = BTreeMap::new();
                            for p in positions {
                                *levels.entry(((p[k] - c[k]) * 1e6).round() as i64).or_default() += 1;
                            }
                            levels.into_values().collect()
                        })
                        .collect();
                    let uv = rings.iter().any(|l| l.len() == 9 && l.iter().all(|&m| m == 16));
                    let indexed = triangles.iter().all(|t| t.iter().all(|&i| (i as usize) < positions.len()));
                    json!({"vertices": positions.len(), "triangles": triangles.len(), "on_one_sphere": round,
                           "rings_of_16": uv, "indices_valid": indexed})
                }
                _ => json!("not a mesh"),
            });
            let ok = sphere.as_ref().is_some_and(|m| {
                m["vertices"] == json!(144)
                    && m["triangles"] == json!(224)
                    && m["on_one_sphere"] == json!(true)
                    && m["rings_of_16"] == json!(true)
                    && m["indices_valid"] == json!(true)
            });
            check(
                "decoded counts and index bounds: 144 vertices on one sphere in 9 rings of 16, 224 triangles, every index in bounds",
                ok,
                json!(sphere),
            );
            // Every placement new at every frame: placement i of frame k differs from frame k-1's.
            let mut unchanged = 0usize;
            let mut unset = 0usize;
            let mut prev: Option<Vec<Affine>> = None;
            for d in deltas {
                match instances_of(d) {
                    Some(i) => {
                        if let Some(p) = &prev {
                            unchanged +=
                                p.iter().zip(&i.placements).filter(|(a, b)| a == b).count()
                                    + p.len().abs_diff(i.placements.len());
                        }
                        prev = Some(i.placements);
                    }
                    None => unset += 1,
                }
            }
            check(
                "placement updates: each placement differs from its previous frame's, every frame",
                unchanged == 0 && unset == 0 && n_sets == deltas.len(),
                json!({"frames_setting_the_record": n_sets, "frames_without": unset, "placements_unchanged": unchanged}),
            );
        }
        "arrows" | "points" => {
            let turning = poses.iter().enumerate().all(|(k, p)| {
                let t = p[2].as_f64().unwrap_or(f64::NAN);
                (t - (-std::f64::consts::FRAC_PI_2 + 0.01 * k as f64)).abs() < 1e-6
            });
            check(
                "pose: 3D camera at phi 1.05, turning 0.01 rad a frame from theta -pi/2",
                first_pose.is_some_and(|(p, _)| (p - 1.05).abs() < 1e-6)
                    && turning
                    && poses.len() == deltas.len(),
                json!({"views": poses.len(), "first": poses.first(), "last": poses.last()}),
            );
            if name == "arrows" {
                check(
                    "record: one instances record",
                    kinds == ["instances"],
                    json!(kinds),
                );
                // The members decoded: each arrow its prototypes' period of members, every
                // prototype a path the stream uploads, the placements one a member.
                let decoded = instances_of(first).map(|i| {
                    let record = first.set.iter().find(|r| r.kind == RecordKind::Instances);
                    let mut prototypes: Vec<Option<Key>> = vec![record.and_then(|r| r.geometry.shape_a)];
                    prototypes.extend(i.parts.iter().map(|p| Some(p.shape)));
                    let paths = prototypes.iter().all(|k| {
                        k.and_then(|k| shapes.get(&k)).is_some_and(|s| matches!(s.data(), ShapeData::Path { .. }))
                    });
                    let period = i.period();
                    json!({"members": i.objects.len(), "placements": i.placements.len(), "period": period,
                           "arrows": i.objects.len() / period.max(1),
                           "whole_arrows": i.objects.len() % period.max(1) == 0,
                           "prototypes_are_uploaded_paths": paths,
                           "distinct_objects": i.objects.iter().collect::<std::collections::BTreeSet<_>>().len()})
                });
                let d = decoded.clone().unwrap_or(Value::Null);
                check(
                    "decoded counts: a whole period of members an arrow, one placement a member, each prototype an uploaded path",
                    d["whole_arrows"] == json!(true)
                        && d["prototypes_are_uploaded_paths"] == json!(true)
                        && d["members"] == d["placements"],
                    d.clone(),
                );
                check(
                    "the decoded arrows agree with the stored count and factoring",
                    d["arrows"] == counts["count"] && d["members"] == counts["factored"],
                    json!({"decoded": d["arrows"], "members": d["members"], "stored": counts}),
                );
                check(
                    "count: 10,000 arrows (decoded)",
                    d["arrows"] == json!(10_000),
                    d["arrows"].clone(),
                );
            } else {
                let points = first.set.iter().find(|r| r.kind == RecordKind::Points);
                let n = points
                    .and_then(|r| r.geometry.shape_a)
                    .and_then(|k| shapes.get(&k))
                    .map(|s| match s.data() {
                        ShapeData::Path { points } => points.len(),
                        _ => 0,
                    });
                check(
                    "record: one points record",
                    kinds == ["points"],
                    json!(kinds),
                );
                check(
                    "count: 100,000 points (decoded)",
                    n == Some(100_000),
                    json!(n),
                );
            }
        }
        _ => check("a scale scene this tool knows", false, json!(name)),
    }
    // What these checks do not reach: that the decoded geometry is the one the scene builds.
    let unverified = match name {
        "spheres" => Some("sphere connectivity: which vertices the triangles join"),
        "arrows" => {
            Some("arrow prototype identity: that the prototypes are the arrow's shaft and tip")
        }
        _ => None,
    };
    if let Some(what) = unverified {
        checks.push(
            json!({"check": format!("geometry identity unverified: {what}"), "ok": null,
                           "found": "not checked"}),
        );
    }
    json!({"stream": name, "counts": counts, "checks": checks})
}

fn official(run: &mut Run, name: &str, file: &Path) -> Result<Value, String> {
    let deltas = wire::read_file(file).map_err(|e| format!("{}: {e}", file.display()))?;
    let counts_path = file.with_extension("json");
    let counts: Value = fs::read_to_string(&counts_path)
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or(Value::Null);
    let checked = contract(name, &deltas, &counts);
    let mut frames = run.o.frames.clone();
    frames.sort_unstable();
    frames.dedup();
    let mut stream = Stream::new();
    let mut next = 0;
    for frame in frames {
        if frame >= deltas.len() {
            return Err(format!(
                "{name}: frame {frame} past its {} frames",
                deltas.len()
            ));
        }
        while next <= frame {
            stream
                .apply(&deltas[next])
                .map_err(|e| format!("{name}: frame {next}: {e}"))?;
            next += 1;
        }
        for &(w, h) in &run.o.sizes.clone() {
            let at = resized(&stream, w, h)?;
            run.case(Case {
                name: format!("official-{name}-{frame}-{w}x{h}"),
                group: "official",
                source: name.to_string(),
                frame,
                stream: at,
                width: w,
                height: h,
                control: run.o.control == Some((frame, (w, h))),
            })?;
        }
    }
    Ok(checked)
}

/// `count` frames of a stream of `total`, spread evenly, its first and last among them (every
/// frame when it has no more than `count`).
pub(crate) fn spread(total: usize, count: usize) -> Vec<usize> {
    if total <= count {
        return (0..total).collect();
    }
    if count == 1 {
        return vec![0];
    }
    let mut out: Vec<usize> = (0..count).map(|k| k * (total - 1) / (count - 1)).collect();
    out.dedup();
    out
}

/// A stream outside the scale scenes' contract (`--stream`), read before any case is drawn: its
/// deltas, the frames drawn of it, and its file's sha256.
struct Extra {
    name: String,
    deltas: Vec<Delta>,
    frames: Vec<usize>,
    sha256: String,
}

fn extra(name: &str, file: &Path, count: usize) -> Result<Extra, String> {
    let bytes = fs::read(file).map_err(|e| format!("--stream {name}: {e}"))?;
    let deltas = wire::read_file(file).map_err(|e| format!("--stream {name}: {e}"))?;
    if deltas.is_empty() {
        return Err(format!("--stream {name}: no frame"));
    }
    Ok(Extra {
        name: name.to_string(),
        frames: spread(deltas.len(), count),
        deltas,
        sha256: arachne_gpu::bench::hex_digest(&bytes),
    })
}

/// An `--stream`'s frames drawn at each size, as an official stream's are (no control).
fn extra_cases(run: &mut Run, s: &Extra) -> Result<(), String> {
    let mut stream = Stream::new();
    let mut next = 0;
    for &frame in &s.frames {
        while next <= frame {
            stream
                .apply(&s.deltas[next])
                .map_err(|e| format!("{}: frame {next}: {e}", s.name))?;
            next += 1;
        }
        for &(w, h) in &run.o.sizes.clone() {
            let name = format!("official-{}-{frame}-{w}x{h}", s.name);
            if !run.wanted(&name) {
                continue;
            }
            let at = resized(&stream, w, h)?;
            run.case(Case {
                name,
                group: "official",
                source: s.name.clone(),
                frame,
                stream: at,
                width: w,
                height: h,
                control: false,
            })?;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// The parity kit's fixtures.

fn kit(run: &mut Run) -> Result<(), String> {
    for probe in probes::all() {
        let mut stream = Stream::new();
        for (frame, delta) in probe.deltas.iter().enumerate() {
            stream
                .apply(delta)
                .map_err(|e| format!("{}: frame {frame}: {e}", probe.name))?;
            for at in run.o.kit_sizes.clone() {
                let (w, h) = at.unwrap_or((probe.width, probe.height));
                let name = if at.is_none() {
                    format!("kit-{}-{frame}", probe.name)
                } else {
                    format!("kit-{}-{frame}-{w}x{h}", probe.name)
                };
                run.case(Case {
                    name,
                    group: "kit",
                    source: probe.name.to_string(),
                    frame,
                    stream: resized(&stream, w, h)?,
                    width: w,
                    height: h,
                    control: false,
                })?;
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// The stress streams: the drawer's own order tests' scenes (`gpu/tests/drawer_order.rs`), and a
// pixel and a tile holding thousands of fragments.

const W: u32 = 160;
const H: u32 = 90;
const RED: [f64; 4] = [0.9, 0.2, 0.15, 0.55];
const BLUE: [f64; 4] = [0.15, 0.3, 0.9, 0.55];
const GREEN: [f64; 4] = [0.2, 0.75, 0.3, 0.55];

fn flat_view(width: u32, height: u32, background: [f64; 4]) -> View {
    View {
        pixel_width: width,
        pixel_height: height,
        frame_width: 14.222222222222221,
        frame_height: 8.0,
        frame_center: [0.0; 3],
        mapping_centre: [0.0; 3],
        background: Background::Color(background),
        camera: Camera::Flat,
        cairo_line_width_multiple: 0.01,
        use_z_index: true,
        light: LightModel::Ce,
        input_grid: 0.0,
    }
}

fn view() -> View {
    probes::view(W, H, 70f64.to_radians(), -40f64.to_radians())
}

fn stream_of(view: View, items: &[(Shape, Record)]) -> Result<Stream, String> {
    let order: Vec<u32> = items.iter().map(|(_, r)| r.slot).collect();
    let mut s = Stream::new();
    s.apply(&probes::first_delta(view, items, &order))
        .map_err(|e| e.to_string())?;
    Ok(s)
}

fn sheet(slot: u32, corners: [[f64; 3]; 4], n: usize, rgba: [f64; 4]) -> (Shape, Record) {
    let shape = probes::sheet(corners, n, n);
    let record = probes::mesh_record(slot, &shape, rgba, false);
    (shape, record)
}

fn line(slot: u32, points: &[[f64; 3]], rgba: [f64; 4], width: f64) -> (Shape, Record) {
    let shape = probes::polyline(points);
    let record = probes::stroke_record(slot, &shape, rgba, width);
    (shape, record)
}

pub(crate) fn stress() -> Result<Vec<(String, u32, u32, Stream)>, String> {
    let mut out: Vec<(String, u32, u32, Stream)> = Vec::new();
    let mut add = |name: &str, items: Vec<(Shape, Record)>| -> Result<(), String> {
        out.push((name.to_string(), W, H, stream_of(view(), &items)?));
        Ok(())
    };
    add(
        "crossing-sheets",
        vec![
            sheet(
                1,
                [
                    [-3.0, -2.0, -1.0],
                    [3.0, -2.0, 1.0],
                    [3.0, 2.0, 1.0],
                    [-3.0, 2.0, -1.0],
                ],
                3,
                RED,
            ),
            sheet(
                2,
                [
                    [-3.0, -2.0, 1.0],
                    [3.0, -2.0, -1.0],
                    [3.0, 2.0, -1.0],
                    [-3.0, 2.0, 1.0],
                ],
                3,
                BLUE,
            ),
        ],
    )?;
    // A ground far wider than the frame, reaching behind the eye, and a sheet crossing it.
    add(
        "through-the-eye",
        vec![
            sheet(
                1,
                [
                    [-80.0, -80.0, 0.0],
                    [80.0, -80.0, 0.0],
                    [80.0, 80.0, 0.0],
                    [-80.0, 80.0, 0.0],
                ],
                1,
                [0.6, 0.6, 0.6, 1.0],
            ),
            sheet(
                2,
                [
                    [-2.0, 0.0, -1.5],
                    [2.0, 0.0, -1.5],
                    [2.0, 0.0, 1.5],
                    [-2.0, 0.0, 1.5],
                ],
                2,
                BLUE,
            ),
        ],
    )?;
    for (name, lift) in [("line-on-mesh", 0.0), ("line-off-mesh", 0.1)] {
        add(
            name,
            vec![
                sheet(
                    1,
                    [
                        [-3.0, -2.0, 0.0],
                        [3.0, -2.0, 0.0],
                        [3.0, 2.0, 0.0],
                        [-3.0, 2.0, 0.0],
                    ],
                    2,
                    [0.2, 0.6, 0.3, 1.0],
                ),
                line(
                    2,
                    &[[-2.5, -1.5, lift], [0.0, 0.4, lift], [2.5, 1.5, lift]],
                    [1.0, 1.0, 1.0, 1.0],
                    4.0,
                ),
            ],
        )?;
    }
    for steps in [2.0, 200.0] {
        let z = steps * PLANE_GRID;
        add(
            &format!("faces-{steps}-steps-apart"),
            vec![
                sheet(
                    1,
                    [
                        [-2.0, -1.5, z],
                        [2.0, -1.5, z],
                        [2.0, 1.5, z],
                        [-2.0, 1.5, z],
                    ],
                    2,
                    RED,
                ),
                sheet(
                    2,
                    [
                        [-1.5, -2.0, 0.0],
                        [2.5, -2.0, 0.0],
                        [2.5, 1.0, 0.0],
                        [-1.5, 1.0, 0.0],
                    ],
                    2,
                    BLUE,
                ),
            ],
        )?;
    }
    // Three bands, each passing over the next and under the one before.
    let band = |slot: u32, turn: f64, rgba: [f64; 4]| {
        let (c, s) = (libm::cos(turn), libm::sin(turn));
        let at = |u: f64, v: f64, z: f64| [c * u - s * v, s * u + c * v, z];
        sheet(
            slot,
            [
                at(-2.6, 0.5, -0.6),
                at(2.6, 0.5, 0.6),
                at(2.6, 1.3, 0.6),
                at(-2.6, 1.3, -0.6),
            ],
            4,
            rgba,
        )
    };
    let third = std::f64::consts::TAU / 3.0;
    add(
        "cycle-of-three",
        vec![
            band(1, 0.0, RED),
            band(2, third, BLUE),
            band(3, 2.0 * third, GREEN),
        ],
    )?;
    // The same three bands seen from straight above, where every pair's crossing lies on the
    // screen: from the order tests' view, only two of the three overlap in the frame.
    let from_above = stream_of(
        probes::view(W, H, 0.0, -90f64.to_radians()),
        &[
            band(1, 0.0, RED),
            band(2, third, BLUE),
            band(3, 2.0 * third, GREEN),
        ],
    )?;
    let fan = |slot: u32, turn: f64, rgba: [f64; 4]| {
        let (c, s) = (libm::cos(turn), libm::sin(turn));
        sheet(
            slot,
            [
                [-2.0 * c, -2.0 * s, -1.5],
                [2.0 * c, 2.0 * s, -1.5],
                [2.0 * c, 2.0 * s, 1.5],
                [-2.0 * c, -2.0 * s, 1.5],
            ],
            2,
            rgba,
        )
    };
    add(
        "fan-of-three",
        vec![
            fan(1, 0.3, RED),
            fan(2, 0.3 + third / 2.0, BLUE),
            fan(3, 0.3 + third, GREEN),
        ],
    )?;
    let shared = [
        [-1.5, -1.0, 0.2],
        [1.5, -1.2, -0.1],
        [1.4, 1.3, 0.3],
        [-1.6, 1.1, 0.0],
    ];
    let a = Shape::new(ShapeData::Mesh {
        positions: shared.to_vec(),
        triangles: vec![[0, 1, 2], [0, 2, 3]],
        normals: None,
    });
    let mut b_points = shared.to_vec();
    b_points.push([2.8, 0.2, 1.0]);
    let b = Shape::new(ShapeData::Mesh {
        positions: b_points,
        triangles: vec![[0, 1, 2], [0, 2, 3], [1, 4, 2]],
        normals: None,
    });
    let ra = probes::mesh_record(1, &a, RED, false);
    let rb = probes::mesh_record(2, &b, BLUE, false);
    add("meshes-sharing-a-face", vec![(a, ra), (b, rb)])?;
    let ball = probes::sphere([0.2, -0.1, 0.3], 2.0, 10, 20);
    let rec = probes::mesh_record(1, &ball, [0.1, 0.2, 0.5, 1.0], true);
    let mut white = view();
    white.background = Background::Color([1.0, 1.0, 1.0, 1.0]);
    out.push((
        "inner-edges-over-white".into(),
        W,
        H,
        stream_of(white, &[(ball, rec)])?,
    ));
    let (w, h, s) = grazing()?;
    out.push(("stroke-over-own-fill-edge-on".into(), w, h, s));
    out.push((
        "lines-crossing-on-no-identity".into(),
        W,
        H,
        crossing_lines(3)?,
    ));
    let fan = Shape::new(ShapeData::Mesh {
        positions: vec![[0.0, 0.0, 0.0], [1.0e5, -3.0e4, 0.0], [2.0e4, 1.0e5, 0.0]],
        triangles: vec![[0, 1, 2]],
        normals: None,
    });
    let rec = probes::mesh_record(1, &fan, GREEN, false);
    out.push((
        "fan-past-the-guard-band".into(),
        W,
        H,
        stream_of(flat_view(W, H, [0.0, 0.0, 0.0, 1.0]), &[(fan, rec)])?,
    ));
    // A pixel holding thousands of fragments (2,000 see-through squares over one small region):
    // past the resolve's loop bound, it must be refused by name. A tile holding thousands (100
    // squares over the whole frame: 409,600 fragments in each whole tile, past the default
    // pool): it must be split and drawn.
    out.push(("pixel-of-2000".into(), W, H, stacked(2000, 0.6)?));
    out.push(("tile-of-100-deep".into(), W, H, stacked(100, 8.0)?));
    out.push(("cycle-of-three-from-above".into(), W, H, from_above));
    Ok(out)
}

/// The side of the drawer's tile, which the loop bound's rule is stated against
/// (`LOOP_BOUND = TILE * ORDINARY_DEPTH`).
pub(crate) const BOUND_TILE: u32 = arachne_gpu::drawer::LOOP_BOUND / arachne_gpu::drawer::ORDINARY_DEPTH;

/// How a deep pixel's own triangles lie.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Deep {
    /// On parallel planes well apart: one order, read in the 32-bit tier.
    Apart,
    /// On parallel planes a few steps of the plane grid apart: the exact tier decides the pairs
    /// the 32-bit tier leaves open (some of them, not every one).
    Near,
    /// Each through the pixel's centre at one depth, tilted toward its own direction of a full
    /// turn: at each order point one order, but the order points each pair is in front at
    /// disagree, so its leaves meet a crossing (and their placement loop is skipped); the pixel's
    /// rank in the colour stops at its first strong cycle.
    Fan,
    /// Each over one order point alone, in runs of consecutive draw order per point, nearer the
    /// later drawn, but for one triple whose depth goes against the draw order: two fragments
    /// share no order point, so their order is weak (the later drawn in front), and the triple
    /// makes the pixel's orders no one order, with no strong cycle. The rank's pick loop then runs
    /// to the end, each candidate's scan finding its blocker (a later fragment of its own point)
    /// late in what is left: cubic, without the early exit of a strong cycle; the leaves' rank and
    /// placement likewise, with no crossing.
    Weak,
}

/// One tile's frame, seen from straight above: `ordinary` see-through triangles at parallel
/// planes well apart, each covering the whole tile (each pixel then holds `ordinary` fragments),
/// and `deep` see-through triangles inside one pixel alone, each covering some of its order
/// points, laid as `kind` says. The deep pixel holds `ordinary + deep`.
pub(crate) fn deep_pixel(ordinary: u32, deep: u32, kind: Deep) -> Result<Stream, String> {
    let side = BOUND_TILE;
    let view = probes::view(side, side, 0.0, -90f64.to_radians());
    let focal = 20.0;
    // The world's units of one pixel at the plane through the origin, and the centre of the pixel
    // right of and below the frame's centre (which lies on a pixel corner).
    let unit = view.frame_width / f64::from(side);
    let centre = [0.5 * unit, -0.5 * unit];
    let tri = |slot: u32, corners: [[f64; 3]; 3]| {
        let shape = Shape::new(ShapeData::Mesh {
            positions: corners.to_vec(),
            triangles: vec![[0, 1, 2]],
            normals: None,
        });
        let c = f64::from(slot % 7) / 7.0;
        let record = probes::mesh_record(slot, &shape, [c, 1.0 - c, 0.5, 0.3], false);
        (shape, record)
    };
    let mut items = Vec::new();
    for k in 0..ordinary {
        let z = -0.95 + 1.9 * f64::from(k) / f64::from(ordinary.max(2) - 1);
        let slot = items.len() as u32 + 1;
        items.push(tri(slot, [[-8.0, -8.0, z], [24.0, -8.0, z], [-8.0, 24.0, z]]));
    }
    // Each small triangle's corners lie at most 0.48 of a pixel from the pixel's centre once
    // projected (each corner scaled back by the projection's factor at its own depth).
    let step = match kind {
        Deep::Near => 3.0 * PLANE_GRID,
        _ => 1.8 / f64::from(deep.max(1)),
    };
    for i in 0..deep {
        let turn = std::f64::consts::TAU * f64::from(i) / f64::from(deep.max(1));
        let (c, s) = (libm::cos(turn), libm::sin(turn));
        let depth = |dx: f64, dy: f64| match kind {
            // A slope of 0.05 world units a pixel, toward the triangle's own direction.
            Deep::Fan => 0.05 * (c * dx + s * dy),
            // Nearer the later drawn (the camera looks down from +z), but the first of the triple
            // nearer than its third.
            Deep::Weak => -0.4 + 0.8 * if i == 0 { 2.5 } else { f64::from(i) } / f64::from(deep.max(1)),
            _ => -0.9 + step * f64::from(i),
        };
        let at = |dx: f64, dy: f64| {
            let z = depth(dx, dy);
            let k = unit * (focal - z) / focal;
            [(centre[0] / unit + dx) * k, (centre[1] / unit + dy) * k, z]
        };
        let corners = match kind {
            Deep::Fan => [at(-0.48, -0.48), at(0.48, -0.48), at(0.0, 0.48)],
            Deep::Weak => {
                // Order point `p` at (offset + 1/2) / 16 of a pixel from its centre, y down
                // (`composite::SAMPLE_OFFSETS`); `at` takes y up.
                let p = weak_point(i, deep);
                let o = SAMPLE_OFFSETS[p];
                let (ox, oy) = ((f64::from(o[0]) + 0.5) / 16.0, -(f64::from(o[1]) + 0.5) / 16.0);
                [at(ox - 0.04, oy - 0.03), at(ox + 0.04, oy - 0.03), at(ox, oy + 0.04)]
            }
            _ => [at(-0.4, -0.35), at(0.4, -0.35), at(0.0, 0.45)],
        };
        let slot = items.len() as u32 + 1;
        items.push(tri(slot, corners));
    }
    stream_of(view, &items)
}

/// `Deep::Weak`'s order point for its `i`-th of `count` fragments: the triple first (points 15,
/// 14, 15), then runs of consecutive fragments, one run a point.
fn weak_point(i: u32, count: u32) -> usize {
    match i {
        0 | 2 => 15,
        1 => 14,
        _ => ((i - 3) as usize * 16) / (count.max(4) - 3) as usize,
    }
}

/// The loop bound's price: the ordinary tile (every pixel at [`ORDINARY_DEPTH`]); for each depth
/// of `--bound-depths`, the same tile with one pixel at that depth (`tile-deep-<d>`) and that
/// pixel alone (`pixel-alone-<d>`); and at the bound, the deep pixel's planes a few steps of the
/// plane grid apart (`tile-deep-near-<N>`), fanned (`tile-deep-fan-<N>`, `pixel-alone-fan-<N>`)
/// and weak (`tile-deep-weak-<N>`, `pixel-alone-weak-<N>`): see [`Deep`].
fn bound_cost(depths: &[u32]) -> Result<Vec<(String, Stream)>, String> {
    use arachne_gpu::drawer::{LOOP_BOUND, ORDINARY_DEPTH};
    let mut out = vec![("tile-ordinary".to_string(), deep_pixel(ORDINARY_DEPTH, 0, Deep::Apart)?)];
    for &d in depths {
        let extra = d.saturating_sub(ORDINARY_DEPTH);
        out.push((format!("tile-deep-{d}"), deep_pixel(ORDINARY_DEPTH, extra, Deep::Apart)?));
        out.push((format!("pixel-alone-{d}"), deep_pixel(0, d, Deep::Apart)?));
    }
    let n = LOOP_BOUND;
    let extra = n - ORDINARY_DEPTH;
    out.push((format!("tile-deep-near-{n}"), deep_pixel(ORDINARY_DEPTH, extra, Deep::Near)?));
    out.push((format!("tile-deep-fan-{n}"), deep_pixel(ORDINARY_DEPTH, extra, Deep::Fan)?));
    out.push((format!("pixel-alone-fan-{n}"), deep_pixel(0, n, Deep::Fan)?));
    out.push((format!("tile-deep-weak-{n}"), deep_pixel(ORDINARY_DEPTH, extra, Deep::Weak)?));
    out.push((format!("pixel-alone-weak-{n}"), deep_pixel(0, n, Deep::Weak)?));
    Ok(out)
}

fn square_points(half: f64) -> Vec<[f64; 3]> {
    let c = [
        [-half, -half, 0.0],
        [half, -half, 0.0],
        [half, half, 0.0],
        [-half, half, 0.0],
    ];
    let mut points = Vec::new();
    for i in 0..4 {
        let (a, b) = (c[i], c[(i + 1) % 4]);
        let lerp = |t: f64| {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ]
        };
        points.extend([a, lerp(1.0 / 3.0), lerp(2.0 / 3.0), b]);
    }
    points
}

/// `count` see-through squares of half side about `half`, stacked on a flat frame.
fn stacked(count: u32, half: f64) -> Result<Stream, String> {
    let mut items = Vec::new();
    for i in 0..count {
        let shape = Shape::new(ShapeData::Path {
            points: square_points(half + 0.0004 * f64::from(i % 7)),
        });
        let mut r = Record::new(RecordKind::Path, i + 1, 100 + i + 1);
        r.geometry.shape_a = Some(shape.key());
        let c = f64::from(i % 5) / 5.0;
        r.paint.fill = Paint::One([c, 1.0 - c, 0.5, 0.3]);
        items.push((shape, r));
    }
    stream_of(flat_view(W, H, [0.0, 0.0, 0.0, 1.0]), &items)
}

/// The path layers of [`piles`] and their half side in pixels. The piles are drawn by
/// `drawer_diag` alone.
#[allow(dead_code)]
pub(crate) const PILE_LAYERS: u32 = 27;
#[allow(dead_code)]
const PILE_HALF: f64 = 32.0;

/// A pile layer's outline in pixels about its centre: the square of [`PILE_HALF`]'s half side, or,
/// with `teeth`, a comb: that square with `teeth - 1` slots cut 85% of its height, each as wide as
/// a tooth, so that every row through the slots crosses `2 * teeth` sides.
#[allow(dead_code)]
fn pile_outline(teeth: u32) -> Vec<[f64; 2]> {
    let h = PILE_HALF;
    if teeth == 0 {
        return vec![[-h, -h], [h, -h], [h, h], [-h, h]];
    }
    let w = 2.0 * h / f64::from(2 * teeth - 1);
    let cut = -h + 2.0 * h * 0.85;
    let mut out = vec![[-h, h], [-h, -h]];
    for k in 0..teeth {
        let x0 = -h + 2.0 * f64::from(k) * w;
        let x1 = x0 + w;
        if k > 0 {
            out.extend([[x0, cut], [x0, -h]]);
        }
        out.push([x1, -h]);
        if k + 1 < teeth {
            out.push([x1, cut]);
        }
    }
    out.push([h, h]);
    out
}

/// Path layers in piles, the shape of a frame whose path pixels lie deep: [`PILE_LAYERS`]
/// see-through layers, each [`pile_outline`]'s square (`teeth` 0) or comb, turned so that every
/// side is slanted (its pixels take the exact coverage), `pile` to a pile, each layer of a pile
/// moved and turned a little from the one before. Every arrangement of one outline draws the same
/// layers, so the coverage work is the same in each; what changes is how many layers a pixel
/// holds: up to `pile`. A comb of 5 teeth sends nearly every pixel of its box through the exact
/// coverage (a row of 8 or more edges), each about 1,600 soft binary64 operations, against about
/// 500 for the square's edge pixels alone.
#[allow(dead_code)]
pub(crate) fn piles(pile: u32, teeth: u32, width: u32, height: u32) -> Result<Stream, String> {
    let view = flat_view(width, height, [0.0, 0.0, 0.0, 1.0]);
    let px = view.frame_width / f64::from(width);
    let count = PILE_LAYERS.div_ceil(pile);
    let cols = count.min(9);
    let rows = count.div_ceil(cols);
    let (fw, fh) = (f64::from(width), f64::from(height));
    let outline = pile_outline(teeth);
    let mut items = Vec::new();
    for i in 0..PILE_LAYERS {
        let (p, j) = (i / pile, i % pile);
        // The pile's centre in pixels from the frame's centre, y up.
        let cx = (f64::from(p % cols) + 0.5) * fw / f64::from(cols) - 0.5 * fw;
        let cy = 0.5 * fh - (f64::from(p / cols) + 0.5) * fh / f64::from(rows);
        let shift = f64::from(j) - 0.5 * f64::from(pile - 1);
        let (ox, oy) = (cx + 0.7 * shift, cy + 0.45 * shift);
        let turn = 0.5 + 0.037 * f64::from(j);
        let (c, s) = (libm::cos(turn), libm::sin(turn));
        let at = |[u, v]: [f64; 2]| [(ox + c * u - s * v) * px, (oy + s * u + c * v) * px, 0.0];
        let n = outline.len();
        let mut points = Vec::new();
        for k in 0..n {
            let (a, b) = (at(outline[k]), at(outline[(k + 1) % n]));
            let lerp = |t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, 0.0];
            points.extend([a, lerp(1.0 / 3.0), lerp(2.0 / 3.0), b]);
        }
        let shape = Shape::new(ShapeData::Path { points });
        let mut r = Record::new(RecordKind::Path, i + 1, 100 + i + 1);
        r.geometry.shape_a = Some(shape.key());
        let tint = f64::from(i % 5) / 5.0;
        r.paint.fill = Paint::One([tint, 1.0 - tint, 0.5, 0.3]);
        items.push((shape, r));
    }
    stream_of(view, &items)
}

/// One thin path layer filled with a linear gradient, the shape of a frame's thinnest layers: a
/// rectangle from 0.25 to 1.75 pixels below the top of an odd row near the frame's middle, so that
/// its box is two rows tall from that odd row and every 2x2 quad touching it holds a pixel above
/// or below it, and from column 40.25 to 55.25 short of the right side; red to an opaque green
/// across it (the last stop's green and alpha make the words a row table read past its top lands
/// on: the stop block's last two).
#[allow(dead_code)]
pub(crate) fn thin_gradient(width: u32, height: u32) -> Result<Stream, String> {
    let view = flat_view(width, height, [0.0, 0.0, 0.0, 1.0]);
    let px = view.frame_width / f64::from(width);
    let (fw, fh) = (f64::from(width), f64::from(height));
    let row = f64::from((height / 2) | 1);
    let (top, bottom, left, right) = (row + 0.25, row + 1.75, 40.25, fw - 55.25);
    // A point in pixels from the frame's top left corner, in units about its centre, y up.
    let at = |x: f64, y: f64| [(x - 0.5 * fw) * px, (0.5 * fh - y) * px, 0.0];
    let corners = [at(left, top), at(right, top), at(right, bottom), at(left, bottom)];
    let mut points = Vec::new();
    for k in 0..4 {
        let (a, b) = (corners[k], corners[(k + 1) % 4]);
        let lerp = |t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, 0.0];
        points.extend([a, lerp(1.0 / 3.0), lerp(2.0 / 3.0), b]);
    }
    let shape = Shape::new(ShapeData::Path { points });
    let mut r = Record::new(RecordKind::Path, 1, 101);
    r.geometry.shape_a = Some(shape.key());
    r.paint.fill = Paint::Two([[0.9, 0.1, 0.1, 1.0], [0.2, 0.6, 0.1, 1.0]]);
    r.paint.gradient = Some([at(left, row + 1.0), at(right, row + 1.0)]);
    stream_of(view, &[(shape, r)])
}

fn crossing_lines(frame: u32) -> Result<Stream, String> {
    const GRID: f64 = 1.0 / 16384.0;
    let mut view = probes::view(W, H, 0.0, -90f64.to_radians());
    view.input_grid = GRID;
    let turn = 0.3 + 0.07 * f64::from(frame);
    let lift = 0.3 + 0.37 * GRID * f64::from(frame);
    let (c, sn) = (libm::cos(turn), libm::sin(turn));
    let line = |dir: [f64; 2], rise: f64| -> Vec<[f64; 3]> {
        let at = |t: f64| [t * dir[0], t * dir[1], lift + rise * GRID * t];
        [at(-2.0), at(-2.0 / 3.0), at(2.0 / 3.0), at(2.0)]
            .iter()
            .map(|p| p.map(|v| (v / GRID).round() * GRID + 0.0))
            .collect()
    };
    let items: Vec<(Shape, Record)> = [
        (line([c, sn], 0.71), 1u32, RED),
        (line([-sn, c], -0.53), 2, BLUE),
    ]
    .into_iter()
    .map(|(points, slot, rgba)| {
        let shape = Shape::new(ShapeData::Path { points });
        let mut r = probes::stroke_record(slot, &shape, [rgba[0], rgba[1], rgba[2], 1.0], 20.0);
        r.planes = Some(vec![arachne_core::depth::Planarity::Curve.code()]);
        (shape, r)
    })
    .collect();
    stream_of(view, &items)
}

fn grazing() -> Result<(u32, u32, Stream), String> {
    let view = View {
        camera: Camera::ThreeD(ThreeDCamera {
            phi: 1.3089969158172607,
            theta: 0.5235987901687622,
            gamma: 0.0,
            focal_distance: 20.0,
            zoom: 1.0,
            exponential_projection: false,
            light_source: [-7.0, -9.0, 10.0],
            shading_factor: 0.2,
            should_apply_shading: false,
        }),
        frame_width: 14.233333587646484,
        input_grid: 6.103515625e-05,
        ..flat_view(854, 480, [0.0, 0.0, 0.0, 1.0])
    };
    let grid = 6.103515625e-05;
    let octa = 0.70709228515625;
    let corners = [[0.0, -octa, 0.0], [0.0, 0.0, -octa], [octa, 0.0, 0.0]];
    let mut ring = corners.to_vec();
    ring.push(corners[0]);
    let mut points = Vec::new();
    for w in ring.windows(2) {
        let (a, b) = (w[0], w[1]);
        let at = |t: f64| std::array::from_fn(|k| a[k] + (b[k] - a[k]) * t);
        points.extend([a, at(1.0 / 3.0), at(2.0 / 3.0), b]);
    }
    let decided = arachne_core::depth::WorldPlane::decide(&points, false).code();
    let shape = Shape::new(ShapeData::Path {
        points: points
            .iter()
            .map(|p| p.map(|v| (v / grid).round_ties_even() * grid + 0.0))
            .collect(),
    });
    let mut r = probes::stroke_record(7, &shape, [0.1, 0.2, 0.9, 1.0], 4.0);
    r.paint.fill = Paint::One([0.9, 0.1, 0.1, 1.0]);
    r.planes = Some(vec![decided]);
    Ok((854, 480, stream_of(view, &[(shape, r)])?))
}

// ---------------------------------------------------------------------------------------------

fn main() {
    if let Err(e) = run() {
        eprintln!("drawer_measure: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let o = options()?;
    // A run never joins another's files: its directory is new or empty.
    if fs::read_dir(&o.out).is_ok_and(|mut d| d.next().is_some()) {
        return Err(format!(
            "{}: not empty; a run writes into a directory of its own",
            o.out.display()
        ));
    }
    fs::create_dir_all(&o.out).map_err(|e| format!("{}: {e}", o.out.display()))?;
    let expect_revision = o.expect_revision.clone();
    let expect_pin = o.expect_pin.clone();
    let expect_affinity = o.expect_affinity.clone();
    let id = format!(
        "{}-{}-{}",
        &env!("ARACHNE_GPU_BUILT_AT")[..12.min(env!("ARACHNE_GPU_BUILT_AT").len())],
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    );
    let run_id = id.clone();
    let mut run = Run {
        o,
        drawers: HashMap::new(),
        written: Vec::new(),
        id,
        failures: Vec::new(),
        bindings: [0; 8],
    };
    // The pin before anything is drawn: the device a first drawer opens (its pipelines are made
    // here, once for the process: on a software adapter that is Mesa's compile of every shader).
    let t = Instant::now();
    let first = run.drawer(W, H)?;
    let opened = t.elapsed();
    let pin = first.pin();
    let largest = first.report().limits.max_storage_buffer_binding_size;
    let built_at = env!("ARACHNE_GPU_BUILT_AT");
    let affinity = fs::read_to_string("/proc/self/status").ok().and_then(|t| {
        t.lines().find_map(|l| {
            l.strip_prefix("Cpus_allowed_list:")
                .map(|v| v.trim().to_string())
        })
    });
    println!(
        "PIN: adapter={:?} backend={} driver={:?} wgpu={}",
        pin.adapter, pin.backend, pin.driver, pin.wgpu
    );
    println!("BUILT AT: {built_at}");
    println!("CPUS: {}", affinity.as_deref().unwrap_or("unknown"));
    println!("DEVICE:\n{}", first.report());
    println!("pipelines made in {:.1}s", secs(opened));
    if let Some(want) = &expect_revision
        && want != built_at
    {
        return Err(format!(
            "built at {built_at}, the sitting asked for {want}: refusing"
        ));
    }
    if let Some(want) = &expect_pin {
        let admitted: Value =
            serde_json::from_str(want).map_err(|e| format!("--expect-pin: not JSON: {e}"))?;
        let ours = [
            ("adapter", &pin.adapter),
            ("backend", &pin.backend),
            ("driver", &pin.driver),
            ("wgpu", &pin.wgpu),
        ];
        if !ours
            .iter()
            .all(|(k, v)| admitted[*k].as_str() == Some(v.as_str()))
        {
            return Err(format!(
                "this drawer's device is not the admitted pin {admitted}: refusing"
            ));
        }
        println!("PIN: the admitted pin");
    }
    if let Some(want) = &expect_affinity
        && affinity.as_deref() != Some(want.as_str())
    {
        return Err(format!(
            "running on CPUs {}, the sitting asked for {want}: refusing",
            affinity.as_deref().unwrap_or("unknown")
        ));
    }
    let _ = std::io::stdout().flush();
    let header = json!({
        "run": run_id,
        "pin": {"adapter": pin.adapter, "backend": pin.backend, "driver": pin.driver, "wgpu": pin.wgpu},
        "pin_admitted": expect_pin.is_some(),
        "built_at": built_at,
        "affinity": affinity,
        "software": first.software(),
        "device": first.report().to_string(),
        "pipelines_s": secs(opened),
        "loop_bound": arachne_gpu::drawer::LOOP_BOUND,
        "largest_binding": largest,
        "pool_records": {"exact": pool_of(first, Arm::Exact), "approximate": pool_of(first, Arm::Approximate)},
    });
    write_bytes(
        &run.o.out.join("device.json"),
        serde_json::to_string_pretty(&header)
            .expect("json")
            .as_bytes(),
    )?;
    run.bindings[..PROBED.len()].copy_from_slice(&PROBED);
    if !PROBED.contains(&largest) {
        run.bindings[PROBED.len()] = largest;
    }
    if run.o.pin_only {
        return Ok(());
    }

    // Every case this run is to draw, before any is drawn.
    let extras: Vec<Extra> = run
        .o
        .streams
        .iter()
        .map(|(name, file)| extra(name, file, run.o.stream_frames))
        .collect::<Result<_, _>>()?;
    let stressed = if run.o.stress { stress()? } else { Vec::new() };
    let bounded = if run.o.bound_cost {
        bound_cost(&run.o.bound_depths)?
    } else {
        Vec::new()
    };
    let mut expected: Vec<Value> = Vec::new();
    let mut expect = |run: &Run, name: String, group: &str, control: bool| {
        if run.wanted(&name) {
            expected.push(json!({"name": name, "group": group, "control": control}));
        }
    };
    for (name, _) in &run.o.official {
        for &frame in &run.o.frames {
            for &(w, h) in &run.o.sizes {
                expect(
                    &run,
                    format!("official-{name}-{frame}-{w}x{h}"),
                    "official",
                    run.o.control == Some((frame, (w, h))),
                );
            }
        }
    }
    for s in &extras {
        for &frame in &s.frames {
            for &(w, h) in &run.o.sizes {
                expect(&run, format!("official-{}-{frame}-{w}x{h}", s.name), "official", false);
            }
        }
    }
    for (name, ..) in &stressed {
        expect(&run, format!("stress-{name}"), "stress", false);
    }
    for (name, _) in &bounded {
        expect(&run, format!("bound-{name}"), "bound", false);
    }
    if run.o.kit {
        for probe in probes::all() {
            for frame in 0..probe.deltas.len() {
                for at in &run.o.kit_sizes {
                    let name = match at {
                        None => format!("kit-{}-{frame}", probe.name),
                        Some((w, h)) => format!("kit-{}-{frame}-{w}x{h}", probe.name),
                    };
                    expect(&run, name, "kit", false);
                }
            }
        }
    }
    expected.sort_by(|a, b| a["name"].as_str().cmp(&b["name"].as_str()));
    expected.dedup_by(|a, b| a["name"] == b["name"]);
    // A run that draws nothing, or an --only that names nothing, measures nothing it was asked to.
    let names: Vec<&str> = expected.iter().filter_map(|c| c["name"].as_str()).collect();
    if let Some(p) = run
        .o
        .only
        .iter()
        .find(|p| !names.iter().any(|n| n.starts_with(p.as_str())))
    {
        return Err(format!("--only {p} matches no case of this run: refusing"));
    }
    if names.is_empty() {
        return Err("this run is to draw no case: refusing".into());
    }
    let manifest = json!({
        "run": run.id,
        "arms": run.o.arms.iter().map(|a| arm_name(*a)).collect::<Vec<_>>(),
        "compare": run.o.compare.is_some(),
        "only": run.o.only,
        "sweep": run.o.sweep,
        "conservative": run.o.conservative,
        "depth_probe": run.o.depth_probe,
        "streams": extras.iter()
            .map(|s| json!({"name": s.name, "frames_total": s.deltas.len(), "frames": s.frames,
                            "sha256": s.sha256}))
            .collect::<Vec<_>>(),
        "cases": expected,
    });
    write_bytes(
        &run.o.out.join("manifest.json"),
        serde_json::to_string_pretty(&manifest)
            .expect("json")
            .as_bytes(),
    )?;

    let mut contracts = Vec::new();
    for (name, file) in run.o.official.clone() {
        contracts.push(official(&mut run, &name, &file)?);
    }
    for s in &extras {
        extra_cases(&mut run, s)?;
    }
    if run.o.contract {
        write_bytes(
            &run.o.out.join("contract.json"),
            serde_json::to_string_pretty(&json!(contracts))
                .expect("json")
                .as_bytes(),
        )?;
    }
    for (name, w, h, stream) in stressed {
        run.case(Case {
            name: format!("stress-{name}"),
            group: "stress",
            source: name.clone(),
            frame: 0,
            stream,
            width: w,
            height: h,
            control: false,
        })?;
    }
    if run.o.kit {
        kit(&mut run)?;
    }
    for (name, stream) in bounded {
        run.case(Case {
            name: format!("bound-{name}"),
            group: "bound",
            source: name.clone(),
            frame: 0,
            stream,
            width: BOUND_TILE,
            height: BOUND_TILE,
            control: false,
        })?;
    }
    eprintln!("drawer_measure: {} cases", run.written.len());
    if !run.failures.is_empty() {
        return Err(format!(
            "{} cases failed:\n  {}",
            run.failures.len(),
            run.failures.join("\n  ")
        ));
    }
    Ok(())
}

fn pool_of(drawer: &mut Drawer, arm: Arm) -> u64 {
    let was = drawer.arm();
    drawer.set_arm(arm);
    let pool = drawer.pool_records();
    drawer.set_arm(was);
    pool
}
