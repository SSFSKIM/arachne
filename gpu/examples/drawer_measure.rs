//! The drawer's measurement (the throwaway branch that never lands): frames drawn by the core and
//! by the drawer from one prepared frame, each side's pixels and leaves from one draw, written per
//! case for the comparison that runs after each case (`--compare`, `gpu/ci/measure_compare.py`).
//!
//!     drawer_measure --door software|gpu --out <dir> [--compare <command>] [--keep]
//!         [--official <name>=<file.xf>]... [--frames 0,50,100] [--sizes 854x480,1920x1080]
//!         [--control <frame>:<width>x<height>] [--kit] [--kit-sizes own,480x270] [--stress]
//!         [--arms exact,approximate] [--threads 2] [--reps 3] [--only <prefix>]...
//!         [--contract] [--sweep] [--bound-cost] [--bound-depths 118,228,512] [--depth-probe]
//!         [--pin-only] [--expect-revision <sha>] [--admitted <file>]
//!
//! It prints first the pin it observes and the revision it was built at, then the device's report
//! (adapter, driver, features, limits, downlevel flags), and refuses (before drawing anything) a
//! build of another revision than `--expect-revision` or a device no approved pin of `--admitted`
//! (the admitted list) matches field for field; `--pin-only` stops there. Each case is one stream state at one size:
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
//! of the scale scenes and writes `contract.json`. `--kit` draws every frame of every fixture of
//! the parity kit (`arachne_core::probes::all`) at its own size and at the `--kit-sizes` given;
//! `--stress` the stress streams. `--sweep` draws each official 1080p frame again with the pool
//! at a half and a quarter of the binding, for the cost of a batch. `--bound-cost` prices the
//! resolve's loop bound against the rule that sets it (`arachne_gpu::drawer::LOOP_BOUND`): one
//! tile drawn whole with every pixel at the ordinary depth, and for each of `--bound-depths` the
//! same tile with one pixel at that depth and that pixel alone; at the bound also the pixel's
//! planes a few steps of the plane grid apart, fanned about its centre so that its leaves meet a
//! crossing (the leaves' rank through cycles), and laid over one order point each so that its
//! orders are weak and no one order (the rank's pick loop run to its end, in the colour and the
//! leaves, and the leaves' placement). Each bound case also times the reported draw (the leaves),
//! and reports what its deep pixel's ranks did, counted from a traced draw outside the timed
//! ones: only a trace draws with the resolve that counts, whose frame must equal the timed draws'.
//! `--depth-probe` gives each official frame the exact arm drew a synthetic depth
//! probe: one see-through pixel of the frame's deepest count drawn alone in a tile, beside the
//! same draw of one fragment (a reference draw). It is not the frame's own deepest pixel, whose
//! resolve is not timed apart.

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
use arachne_gpu::drawer::{Arm, COVERAGE, DrawStats, Drawer, UNDECIDED};
use serde_json::{Value, json};

const USAGE: &str = "usage: drawer_measure --door software|gpu --out <dir> [--compare <command>] \
                     [--keep] [--official <name>=<file.xf>]... [--frames 0,50,100] \
                     [--sizes 854x480,1920x1080] [--control <frame>:<w>x<h>] [--kit] \
                     [--kit-sizes own,480x270] [--stress] [--arms exact,approximate] \
                     [--threads 2] [--reps 3] [--only <prefix>]... [--contract] [--sweep] \
                     [--bound-cost] [--bound-depths 118,228,512] [--depth-probe] [--pin-only] \
                     [--expect-revision <sha>] [--admitted <file>]";

/// Rows of the core's contributor report read per call: each call lowers the whole frame again,
/// and a call's report of every pixel it covers is held at once.
const BAND_ROWS: u32 = 192;

const SHOWN: u32 = 1;
const ABOVE: u32 = 2;
const CROSSING: u32 = 4;

type LeafRow = [u32; 5];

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
    admitted: Option<PathBuf>,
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
        admitted: None,
    };
    let mut door = None;
    let mut out = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        let mut value = || args.next().ok_or_else(|| format!("{arg} needs a value: {USAGE}"));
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
                    Some((frame.parse().map_err(|e| format!("--control {v}: {e}"))?, size(at)?))
                };
            }
            "--kit" => o.kit = true,
            "--kit-sizes" => {
                o.kit_sizes = value()?
                    .split(',')
                    .map(|s| if s == "own" { Ok(None) } else { size(s).map(Some) })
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
            "--admitted" => o.admitted = Some(PathBuf::from(value()?)),
            _ => return Err(format!("{arg}: {USAGE}")),
        }
    }
    o.door = door.ok_or(USAGE)?;
    o.out = out.ok_or(USAGE)?;
    if o.threads == 0 {
        return Err("--threads must be at least 1".into());
    }
    Ok(o)
}

fn arm_name(arm: Arm) -> &'static str {
    match arm {
        Arm::Exact => "exact",
        Arm::Approximate => "approximate",
    }
}

fn secs(d: Duration) -> f64 {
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
fn resized(stream: &Stream, width: u32, height: u32) -> Result<Stream, String> {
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
    out.apply(&delta).map_err(|e| format!("the view at {width} x {height}: {e}"))?;
    Ok(out)
}

/// The objects the frame draws (before the overlay), and each face group's parts in order.
fn held(stream: &Stream) -> (Vec<u32>, BTreeMap<u32, Vec<u32>>) {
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
fn core_leaves(stream: &Stream, width: u32, height: u32) -> Result<Vec<LeafRow>, String> {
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
                let above = pixel.leaves[i + 1..].iter().any(|o| o.object != leaf.object);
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
    let flagged = |(y, x): (u32, u32)| flags[(y * width + x) as usize] & (UNDECIDED | COVERAGE) != 0;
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
    let keep_t: Vec<bool> =
        data.triangles.iter().map(|t| row_object(data, t.order, t.sub) != object).collect();
    let keep_l: Vec<bool> =
        data.layers.iter().map(|l| row_object(data, l.order, l.sub) != object).collect();
    let keep_b: Vec<bool> = data.blocks.iter().map(|b| row_object(data, b.order, 0) != object).collect();
    let gone: usize = [&keep_t, &keep_l, &keep_b]
        .iter()
        .map(|k| k.iter().filter(|kept| !**kept).count())
        .sum();
    let mut out = data.clone();
    let mut it = keep_t.iter();
    out.triangles.retain(|_| *it.next().expect("one flag a row"));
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
    let small: Vec<(u64, u32)> =
        all.iter().copied().filter(|(n, _)| (*n as f64) < cluster / 2.0).collect();
    let pick = if small.is_empty() { all.first().copied() } else { Some(small[small.len() / 2]) };
    pick.map(|(n, o)| (o, n))
}

fn write_bytes(path: &Path, bytes: &[u8]) -> Result<(), String> {
    fs::write(path, bytes).map_err(|e| format!("{}: {e}", path.display()))
}

fn write_leaves(path: &Path, rows: &[LeafRow]) -> Result<(), String> {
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
            let record = json!({"name": name, "group": group, "source": source, "frame": frame,
                                "size": size, "threads": self.o.threads, "error": error});
            let path = self.o.out.join(format!("{name}.json"));
            write_bytes(&path, serde_json::to_string_pretty(&record).expect("json").as_bytes())?;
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
        record["groups"] = json!(groups.iter().map(|(o, p)| json!([o, p])).collect::<Vec<_>>());

        // The core: its prepared frame, its own draw of it, the export, its leaves.
        let t = Instant::now();
        let prepared = match case.stream.prepared(w, h) {
            Ok(p) => p,
            Err(e) => {
                record["core"] = json!({"refused": e.to_string(), "prepare_wall_s": secs(t.elapsed())});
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
        let stages: Vec<Value> =
            prepared.stages().iter().map(|(n, d)| json!([n, secs(*d)])).collect();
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

        // The core's leaves, read once an arm has drawn (a frame every arm refuses is compared
        // with nothing).
        let mut core: Option<Vec<LeafRow>> = None;
        let mut arms = serde_json::Map::new();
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
                    arms.insert(name.into(), json!({"refused": e.to_string(), "wall_s": secs(wall)}));
                    continue;
                }
            };
            let ours = drawer_leaves(&reported.leaves);
            // A bound case also times the reported draw (its leaves' placement runs only there).
            let mut reported_timings = Vec::new();
            if case.group == "bound" {
                for _ in 0..reps {
                    let t = Instant::now();
                    match drawer.draw_reported(&data) {
                        Ok(r) => reported_timings
                            .push(json!({"wall_s": secs(t.elapsed()), "stats": stats_json(&r.drawn.stats)})),
                        Err(e) => reported_timings.push(json!({"refused": e.to_string()})),
                    }
                }
            }
            let mut timings = Vec::new();
            for _ in 0..reps {
                let t = Instant::now();
                match drawer.draw_data(&data) {
                    Ok(d) => timings.push(json!({"wall_s": secs(t.elapsed()), "stats": stats_json(&d.stats)})),
                    Err(e) => timings.push(json!({"refused": e.to_string()})),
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
                if drawn.flags[p] & (UNDECIDED | COVERAGE) == 0 && drawn.resolves[p] != rendered.resolves[p] {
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
                        if let Some(t) = traced.get(&(x, y)) {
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
                    }
                    Err(e) => deep["rank"] = json!({"refused": e.to_string()}),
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
                    Err(e) => json!({"pool_records": full / share, "refused": e.to_string()}),
                });
            }
            drawer.tune(arachne_gpu::drawer::Tuning::default());
            record["sweep"] = json!(rows);
        }

        // The synthetic depth probe: a see-through pixel of the frame's deepest count resolved
        // alone, beside a reference draw of one fragment.
        let deepest = record["arms"]["exact"]["reported"]["stats"]["deepest"].as_u64();
        if self.o.depth_probe && case.group == "official" && let Some(depth) = deepest {
            record["depth_probe"] = self.depth_probe(depth as u32)?;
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
                Err(e) => json!({"object": object, "refused": e.to_string()}),
            };
        } else if case.control {
            record["control"] = json!({"refused": "no object the core shows"});
        }
        let drawn = core.is_some();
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
    fn finish(&mut self, name: &str, mut record: Value, started: Instant, drawn: bool) -> Result<(), String> {
        record["case_wall_s"] = json!(secs(started.elapsed()));
        let dir = self.o.out.clone();
        let path = dir.join(format!("{name}.json"));
        write_bytes(&path, serde_json::to_string_pretty(&record).expect("json").as_bytes())?;
        if drawn && let Some(command) = &self.o.compare {
            let t = Instant::now();
            let status = Command::new("sh")
                .arg("-c")
                .arg(format!("{command} {} {name}", dir.display()))
                .status()
                .map_err(|e| format!("{name}: the comparison could not start: {e}"))?;
            eprintln!("case {name}: compared in {:.1}s ({status})", secs(t.elapsed()));
            if !status.success() {
                eprintln!("case {name}: the comparison failed; its inputs are kept");
                self.written.push(name.to_string());
                return Ok(());
            }
        }
        if !self.o.keep {
            for entry in fs::read_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))? {
                let entry = entry.map_err(|e| e.to_string())?;
                let file = entry.file_name().to_string_lossy().into_owned();
                let ours = file.strip_prefix(name).and_then(|r| r.strip_prefix('.'));
                if let Some(rest) = ours
                    && (rest.ends_with(".rgba") || rest.ends_with(".flags") || rest.ends_with(".leaves")
                        || rest == "held")
                {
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
    check("frames: one warm-up and 100 timed", deltas.len() == 101, json!(deltas.len()));
    let instants = deltas
        .iter()
        .enumerate()
        .all(|(k, d)| d.t.den != 0 && d.t.num * 15 == k as i64 * d.t.den);
    check("instants: frame k at k/15 s", instants, json!(deltas.last().map(|d| [d.t.num, d.t.den])));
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
        (view.frame_width - 14.222222222222221).abs() < 1e-6 && (view.frame_height - 8.0).abs() < 1e-6,
        json!([view.frame_width, view.frame_height]),
    );
    let first_pose = theta_of(view);
    let poses: Vec<Value> = deltas
        .iter()
        .enumerate()
        .filter_map(|(k, d)| d.view.as_ref().and_then(theta_of).map(|(p, t)| json!([k, p, t])))
        .collect();
    let shapes = shapes_of(deltas);
    let first = &deltas[0];
    let kinds: Vec<String> = first.set.iter().map(|r| r.kind.name()).collect();
    let n_sets = deltas.iter().filter(|d| !d.set.is_empty()).count();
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
            check("record: one instances record", kinds == ["instances"], json!(kinds));
            check("count: 10,000 placements", members == Some(10_000), json!(members));
            let mesh = record.and_then(|r| r.geometry.shape_a).and_then(|k| shapes.get(&k)).map(|s| match s.data() {
                ShapeData::Mesh { positions, triangles, .. } => json!([positions.len(), triangles.len()]),
                _ => json!("not a mesh"),
            });
            check(
                "geometry: a UV sphere of 144 vertices and 224 triangles",
                mesh == Some(json!([144, 224])),
                json!(mesh),
            );
            let moved = deltas.windows(2).all(|w| {
                let place = |d: &Delta| {
                    d.set.first().and_then(|r| match &r.body {
                        Body::Instances(i) => Some(i.placements.clone()),
                        _ => None,
                    })
                };
                match (place(&w[0]), place(&w[1])) {
                    (Some(a), Some(b)) => a.len() == b.len() && a != b,
                    _ => false,
                }
            });
            check("every frame sets every placement anew", moved && n_sets == deltas.len(), json!(n_sets));
        }
        "arrows" | "points" => {
            let turning = poses.iter().enumerate().all(|(k, p)| {
                let t = p[2].as_f64().unwrap_or(f64::NAN);
                (t - (-std::f64::consts::FRAC_PI_2 + 0.01 * k as f64)).abs() < 1e-6
            });
            check(
                "pose: 3D camera at phi 1.05, turning 0.01 rad a frame from theta -pi/2",
                first_pose.is_some_and(|(p, _)| (p - 1.05).abs() < 1e-6) && turning && poses.len() == deltas.len(),
                json!({"views": poses.len(), "first": poses.first(), "last": poses.last()}),
            );
            if name == "arrows" {
                let instances: Vec<&Record> =
                    first.set.iter().filter(|r| r.kind == RecordKind::Instances).collect();
                let members: Vec<usize> = instances
                    .iter()
                    .filter_map(|r| match &r.body {
                        Body::Instances(i) => Some(i.objects.len()),
                        _ => None,
                    })
                    .collect();
                check("record: one instances record", kinds == ["instances"], json!(kinds));
                check("count: 10,000 arrows", counts["count"] == json!(10_000), counts.clone());
                let factored = counts["factored"].clone();
                check(
                    "every arrow's shape factored into the instances record",
                    factored.as_u64().is_some_and(|f| f > 0) && counts["instances"] == json!(1),
                    json!({"members": members, "factored": factored}),
                );
            } else {
                let points = first.set.iter().find(|r| r.kind == RecordKind::Points);
                let n = points.and_then(|r| r.geometry.shape_a).and_then(|k| shapes.get(&k)).map(|s| match s.data() {
                    ShapeData::Path { points } => points.len(),
                    _ => 0,
                });
                check("record: one points record", kinds == ["points"], json!(kinds));
                check("count: 100,000 points", n == Some(100_000), json!(n));
            }
        }
        _ => check("a scale scene this tool knows", false, json!(name)),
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
            return Err(format!("{name}: frame {frame} past its {} frames", deltas.len()));
        }
        while next <= frame {
            stream.apply(&deltas[next]).map_err(|e| format!("{name}: frame {next}: {e}"))?;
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

// ---------------------------------------------------------------------------------------------
// The parity kit's fixtures.

fn kit(run: &mut Run) -> Result<(), String> {
    for probe in probes::all() {
        let mut stream = Stream::new();
        for (frame, delta) in probe.deltas.iter().enumerate() {
            stream.apply(delta).map_err(|e| format!("{}: frame {frame}: {e}", probe.name))?;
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
    s.apply(&probes::first_delta(view, items, &order)).map_err(|e| e.to_string())?;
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

fn stress() -> Result<Vec<(String, u32, u32, Stream)>, String> {
    let mut out: Vec<(String, u32, u32, Stream)> = Vec::new();
    let mut add = |name: &str, items: Vec<(Shape, Record)>| -> Result<(), String> {
        out.push((name.to_string(), W, H, stream_of(view(), &items)?));
        Ok(())
    };
    add(
        "crossing-sheets",
        vec![
            sheet(1, [[-3.0, -2.0, -1.0], [3.0, -2.0, 1.0], [3.0, 2.0, 1.0], [-3.0, 2.0, -1.0]], 3, RED),
            sheet(2, [[-3.0, -2.0, 1.0], [3.0, -2.0, -1.0], [3.0, 2.0, -1.0], [-3.0, 2.0, 1.0]], 3, BLUE),
        ],
    )?;
    // A ground far wider than the frame, reaching behind the eye, and a sheet crossing it.
    add(
        "through-the-eye",
        vec![
            sheet(1, [[-80.0, -80.0, 0.0], [80.0, -80.0, 0.0], [80.0, 80.0, 0.0], [-80.0, 80.0, 0.0]], 1, [0.6, 0.6, 0.6, 1.0]),
            sheet(2, [[-2.0, 0.0, -1.5], [2.0, 0.0, -1.5], [2.0, 0.0, 1.5], [-2.0, 0.0, 1.5]], 2, BLUE),
        ],
    )?;
    for (name, lift) in [("line-on-mesh", 0.0), ("line-off-mesh", 0.1)] {
        add(
            name,
            vec![
                sheet(1, [[-3.0, -2.0, 0.0], [3.0, -2.0, 0.0], [3.0, 2.0, 0.0], [-3.0, 2.0, 0.0]], 2, [0.2, 0.6, 0.3, 1.0]),
                line(2, &[[-2.5, -1.5, lift], [0.0, 0.4, lift], [2.5, 1.5, lift]], [1.0, 1.0, 1.0, 1.0], 4.0),
            ],
        )?;
    }
    for steps in [2.0, 200.0] {
        let z = steps * PLANE_GRID;
        add(
            &format!("faces-{steps}-steps-apart"),
            vec![
                sheet(1, [[-2.0, -1.5, z], [2.0, -1.5, z], [2.0, 1.5, z], [-2.0, 1.5, z]], 2, RED),
                sheet(2, [[-1.5, -2.0, 0.0], [2.5, -2.0, 0.0], [2.5, 1.0, 0.0], [-1.5, 1.0, 0.0]], 2, BLUE),
            ],
        )?;
    }
    // Three bands, each passing over the next and under the one before.
    let band = |slot: u32, turn: f64, rgba: [f64; 4]| {
        let (c, s) = (libm::cos(turn), libm::sin(turn));
        let at = |u: f64, v: f64, z: f64| [c * u - s * v, s * u + c * v, z];
        sheet(slot, [at(-2.6, 0.5, -0.6), at(2.6, 0.5, 0.6), at(2.6, 1.3, 0.6), at(-2.6, 1.3, -0.6)], 4, rgba)
    };
    let third = std::f64::consts::TAU / 3.0;
    add("cycle-of-three", vec![band(1, 0.0, RED), band(2, third, BLUE), band(3, 2.0 * third, GREEN)])?;
    let fan = |slot: u32, turn: f64, rgba: [f64; 4]| {
        let (c, s) = (libm::cos(turn), libm::sin(turn));
        sheet(slot, [[-2.0 * c, -2.0 * s, -1.5], [2.0 * c, 2.0 * s, -1.5], [2.0 * c, 2.0 * s, 1.5], [-2.0 * c, -2.0 * s, 1.5]], 2, rgba)
    };
    add("fan-of-three", vec![fan(1, 0.3, RED), fan(2, 0.3 + third / 2.0, BLUE), fan(3, 0.3 + third, GREEN)])?;
    let shared = [[-1.5, -1.0, 0.2], [1.5, -1.2, -0.1], [1.4, 1.3, 0.3], [-1.6, 1.1, 0.0]];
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
    out.push(("inner-edges-over-white".into(), W, H, stream_of(white, &[(ball, rec)])?));
    let (w, h, s) = grazing()?;
    out.push(("stroke-over-own-fill-edge-on".into(), w, h, s));
    out.push(("lines-crossing-on-no-identity".into(), W, H, crossing_lines(3)?));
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
    Ok(out)
}

/// The side of the drawer's tile, which the loop bound's rule is stated against
/// (`LOOP_BOUND = TILE * ORDINARY_DEPTH`).
const BOUND_TILE: u32 = arachne_gpu::drawer::LOOP_BOUND / arachne_gpu::drawer::ORDINARY_DEPTH;

/// How a deep pixel's own triangles lie.
#[derive(Clone, Copy, PartialEq)]
enum Deep {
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
fn deep_pixel(ordinary: u32, deep: u32, kind: Deep) -> Result<Stream, String> {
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
    let c = [[-half, -half, 0.0], [half, -half, 0.0], [half, half, 0.0], [-half, half, 0.0]];
    let mut points = Vec::new();
    for i in 0..4 {
        let (a, b) = (c[i], c[(i + 1) % 4]);
        let lerp = |t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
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
    let items: Vec<(Shape, Record)> = [(line([c, sn], 0.71), 1u32, RED), (line([-sn, c], -0.53), 2, BLUE)]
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
        points: points.iter().map(|p| p.map(|v| (v / grid).round_ties_even() * grid + 0.0)).collect(),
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
    fs::create_dir_all(&o.out).map_err(|e| format!("{}: {e}", o.out.display()))?;
    let mut run = Run { o, drawers: HashMap::new(), written: Vec::new() };
    // The pin before anything is drawn: the device a first drawer opens (its pipelines are made
    // here, once for the process: on a software adapter that is Mesa's compile of every shader).
    let expect_revision = run.o.expect_revision.clone();
    let admitted = run.o.admitted.clone();
    let t = Instant::now();
    let first = run.drawer(W, H)?;
    let opened = t.elapsed();
    let pin = first.pin();
    let built_at = env!("ARACHNE_GPU_BUILT_AT");
    println!("PIN: adapter={:?} backend={} driver={:?} wgpu={}", pin.adapter, pin.backend, pin.driver, pin.wgpu);
    println!("BUILT AT: {built_at}");
    println!("DEVICE:\n{}", first.report());
    println!("pipelines made in {:.1}s", secs(opened));
    if let Some(want) = &expect_revision
        && want != built_at
    {
        return Err(format!("built at {built_at}, the sitting asked for {want}: refusing"));
    }
    if let Some(path) = &admitted {
        let doc: Value = fs::read_to_string(path)
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .ok_or_else(|| format!("{}: not a pin list", path.display()))?;
        let ours = [&pin.adapter, &pin.backend, &pin.driver, &pin.wgpu];
        let matches = doc["pins"].as_array().is_some_and(|pins| {
            pins.iter().any(|p| {
                ["adapter", "backend", "driver", "wgpu"]
                    .iter()
                    .zip(ours)
                    .all(|(k, v)| p[*k].as_str() == Some(v.as_str()))
                    && p["approved_by"].as_str().is_some_and(|a| !a.is_empty())
            })
        });
        if !matches {
            return Err(format!("no approved pin of {} matches this device: refusing", path.display()));
        }
        println!("PIN ADMITTED by {}", path.display());
    }
    let _ = std::io::stdout().flush();
    let header = json!({
        "pin": {"adapter": pin.adapter, "backend": pin.backend, "driver": pin.driver, "wgpu": pin.wgpu},
        "built_at": built_at,
        "software": first.software(),
        "device": first.report().to_string(),
        "pipelines_s": secs(opened),
        "loop_bound": arachne_gpu::drawer::LOOP_BOUND,
        "pool_records": {"exact": pool_of(first, Arm::Exact), "approximate": pool_of(first, Arm::Approximate)},
    });
    write_bytes(
        &run.o.out.join("device.json"),
        serde_json::to_string_pretty(&header).expect("json").as_bytes(),
    )?;
    if run.o.pin_only {
        return Ok(());
    }
    let mut contracts = Vec::new();
    for (name, file) in run.o.official.clone() {
        contracts.push(official(&mut run, &name, &file)?);
    }
    if run.o.contract {
        write_bytes(
            &run.o.out.join("contract.json"),
            serde_json::to_string_pretty(&json!(contracts)).expect("json").as_bytes(),
        )?;
    }
    if run.o.stress {
        for (name, w, h, stream) in stress()? {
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
    }
    if run.o.kit {
        kit(&mut run)?;
    }
    if run.o.bound_cost {
        for (name, stream) in bound_cost(&run.o.bound_depths.clone())? {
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
    }
    eprintln!("drawer_measure: {} cases", run.written.len());
    Ok(())
}

fn pool_of(drawer: &mut Drawer, arm: Arm) -> u64 {
    let was = drawer.arm();
    drawer.set_arm(arm);
    let pool = drawer.pool_records();
    drawer.set_arm(was);
    pool
}
