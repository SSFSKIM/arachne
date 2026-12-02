//! The drawer's diagnosis (the measurement branch, never merged): what its cost is made of. None
//! of what it draws instead of the drawer's own resolve is a drawer; every such frame is a
//! measurement (`arachne_gpu::drawer::diag`).
//!
//!     drawer_diag shape --out <file.json>
//!     drawer_diag pipes
//!     drawer_diag compile --pipe <name> --door software|gpu [--draw]
//!     drawer_diag warm --door software|gpu --out <dir> [--compare <command>] [--keep]
//!         [--steps split,ladder,wg,peel,peel64,baseline,counts,empty-fragment,discard-first,
//!                  iterations,gradient-c0,...,gradient-c5,bounds]
//!         [--groups b,deep,official,kit,stress,piles,thin]
//!         [--only <prefix>]... [--reps 3] [--arms exact,approximate] [--kit-sizes own,480x270]
//!         [--depths 118,228,512] [--peel 1,2,4,8,16,32,0] [--official <name>=<file.xf>]...
//!         [--frames 0,50,100] [--peel-frame 50] [--size 1920x1080] [--threads 2]
//!         [--deadline <unix seconds>] [--expect-revision <sha>] [--expect-pin <json>]
//!         [--expect-affinity <cpus>] [--probe <a probe step>]...
//!         [--split-draws] [--chunk-bytes <n>] [--layers <ranges>|none] [--per-layer]
//!         [--scissor x,y,w,h] [--dump-layer <ranges>]
//!
//! - **shape**: each pipeline the drawer makes and each controlled variant (`diag::variants`),
//!   parsed and validated by naga as wgpu does, its overrides applied for each entry point as wgpu
//!   applies them (which also drops what the entry point never reaches); per entry point its
//!   functions, statements and emitted expressions, its loops (those of a constant trip count of at
//!   most [`UNROLL_MOST`] apart), its size with every call inlined and with those loops also
//!   unrolled (an estimate of what a driver that inlines and unrolls compiles), each with the share
//!   of the soft binary64 functions (`f64.wgsl`'s), its private and function memory, and its
//!   SPIR-V's words as wgpu's Vulkan backend writes it (with its bounds checks and loop bounding)
//!   and without those checks; and the lines of each source file.
//! - **pipes**: the pipelines' names, in `diag::variants`' order.
//! - **compile**: one pipeline made alone in this process (`diag::compile`): its module, its
//!   pipeline, and with `--draw` its first draw or dispatch; prints one line `COMPILE <json>`.
//! - **warm**: frames drawn on a device of its own that writes timestamps where it can
//!   (`Drawer::open_timed`), each case after one untimed draw:
//!   - `split`: `--reps` draws timed whole, then `--reps` with every pass submitted and waited for
//!     alone (`Tuning::split_passes`), each step's wall time and, where the device writes
//!     timestamps, its GPU time;
//!   - `ladder`: the resolve cut after each of its steps or with a step replaced (`diag::PROLOGUE`
//!     to `diag::ENUM`), each timed by its passes; the whole resolve through the diagnosis's module
//!     checked equal to the drawer's own frame;
//!   - `wg`: the resolve as a compute pass, a workgroup a pixel (`diag::WORKGROUP`), its colours
//!     checked against the drawer's own frame and timed;
//!   - `peel`: each `--peel` K's frame (`diag::PEEL`, 0 for every fragment), ordered by the planes
//!     read in 32 bits (`peel-K`), written beside the core's frame and leaves and the drawer's own
//!     frame for `--compare`, run as `<command> <dir> <case>` (`gpu/ci/diag_compare.py`);
//!   - `peel64`: the same, ordered by the core's own depths (`diag::OWN`, `peel64-K`, its own
//!     pipeline; a step apart because a process that drew it died twice on its first case, the
//!     cause not found, while the pipeline compiles and draws alone);
//!   - `baseline`: the frame's triangles drawn the conventional way
//!     (`arachne_gpu::bench::baseline`), a baseline, not a proposal;
//!   - `counts`: each official frame's per-pixel fragment counts from the drawer's count pass
//!     (`Drawer::pixel_counts`): their histogram, the deepest pixels, and of its deep pixels which
//!     mesh triangles reach them, read on the CPU from the prepared frame;
//!   - the probes, drawn only when named (`--steps` or `--probe`), each after an arm's split laps
//!     with list pipelines of its own (`diag::Probe`): `empty-fragment` and `discard-first`, the
//!     split laps with every fragment discarded by an empty entry or on its own entry's first line
//!     (what the count and list passes cost outside their fragment stage's work); `iterations`,
//!     one split draw with every loop of the list module counted, with the bounds a path layer's
//!     loops read, the fragments by producer and by layer, and the vertex stages' quads
//!     (`diag::counted_lists`; its frame checked equal to the arm's own); `gradient-c0` to
//!     `gradient-c5`, the split laps with a path layer's gradient colour cut short
//!     (`diag::GRADIENT_CUTS`: a constant, the row's lookup and run scan, the run's position, the
//!     walker's stop scan, the whole path, the whole behind the row's bound), the last two drawn
//!     once more, their frame checked against the arm's own and the core's; `bounds`, each path
//!     layer replayed at the pixels a 2x2 quad touching its box holds outside it, where a GPU
//!     runs helper invocations (`Drawer::replay_bounds`), with the drawer's gradient path and
//!     behind the row's bound, every read of its chunk checked against the layer's own words (a
//!     read outside them behind the bound fails the run).
//!
//!   Every case records its frame's equality with the core's (`equality`: equal, the widest gap
//!   in a channel, the pixels past 1/255) and each path layer's paint, box, edges and bands
//!   (`layers`). `--split-draws` stamps each count and list pass's draws apart in the split laps
//!   (`Tuning::split_draws`; `--chunk-bytes` cuts each producer into more draws); `--layers`
//!   draws only those of a frame's layers (its triangles and blocks kept; `none`, none);
//!   `--per-layer` draws each layer alone (nothing else), one split lap each arm; `--scissor`
//!   draws the count and list passes inside one rectangle. A frame drawn in part is not compared.
//!   `--dump-layer` writes those layers (indices into the frame's) as the drawer packs the frame
//!   drawn (`Drawer::dump_layer`): header, stops, row table, runs, and what the gradient's row
//!   lookup reads at the rows above and below the box under each bounds policy.
//!
//!   The cases, in this order: `b` the parity kit's orbit at frame 0 at its own size and at the
//!   `--kit-sizes` (every step); `deep` the loop bound's tiles and lone pixels (an ordinary tile,
//!   a pixel alone at each `--depths`, a fan of `LOOP_BOUND` in a tile, a weak pixel of
//!   `LOOP_BOUND` alone; every step but the baseline); `official` each `--official` stream's
//!   counts at `--frames` and its `--peel-frame` drawn (split once, peel, baseline); `kit` every
//!   other kit frame at its own size and `stress` the stress streams (peel only); `piles` the same
//!   27 path layers at 854x480 in piles of 1, 6, 14 and 27, then 27 heavier ones (combs whose
//!   every row of 8 or more edges takes the exact coverage) in piles of 1 and 27 (split only: how
//!   the count and list passes go with a pixel's depth at the same coverage work); `thin` one
//!   thin layer of a linear gradient whose box is two rows tall from an odd row, its last stop
//!   opaque (`measure::thin_gradient`; split and the probes). Each case writes
//!   `<case>.json`; the run writes `device.json` first and `run.json` last, and exits nonzero
//!   when a case failed (an error that is not a refusal) or its comparison did. Past
//!   `--deadline` no case starts; each one not drawn is named in `run.json`.
//!
//!   With `DIAG_TRACE` set, each draw is named on stderr before and after it.

// The unit tests reach only the shape's and the composition's helpers.
#![cfg_attr(test, allow(dead_code))]

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use arachne_core::composite::SAMPLE_OFFSETS;
use arachne_core::prepared::{PreparedData, TriangleRow};
use arachne_core::probes;
use arachne_core::stream::Stream;
use arachne_core::xf::wire;
use arachne_gpu::bench::baseline;
use arachne_gpu::drawer::diag;
use arachne_gpu::drawer::{Arm, DrawStats, Drawer, Drawn, LOOP_BOUND, ORDINARY_DEPTH, Tuning};
use serde_json::{Value, json};

#[allow(dead_code, unused_imports)]
#[path = "drawer_measure.rs"]
mod measure;

use measure::{
    BOUND_TILE, Deep, PILE_LAYERS, core_leaves, deep_pixel, held, piles, refused_by_drawer, resized,
    secs, stress, write_bytes, write_leaves,
};

const USAGE: &str = "usage: drawer_diag shape --out <file.json> | pipes | compile --pipe <name> \
                     --door software|gpu [--draw] | warm --door software|gpu --out <dir> \
                     [--compare <command>] [--keep] [--steps ...] [--groups ...] \
                     [--only <prefix>]... \
                     [--reps 3] [--arms exact] [--kit-sizes own,480x270] [--depths 118,228,512] \
                     [--peel 1,2,4,8,16,32,0] [--official <name>=<file.xf>]... [--frames 0,50,100] \
                     [--peel-frame 50] [--size 1920x1080] [--threads 2] [--deadline <unix s>] \
                     [--expect-revision <sha>] [--expect-pin <json>] [--expect-affinity <cpus>] \
                     [--probe <probe step>]... [--split-draws] \
                     [--chunk-bytes <n>] [--layers <ranges>|none] [--per-layer] \
                     [--scissor x,y,w,h] [--dump-layer <ranges>]";

/// The longest loop of a constant trip count the shape's estimate unrolls.
const UNROLL_MOST: u64 = 64;

/// The fragments a pixel holds from which its composition is read (`counts`), and how many of the
/// deepest such pixels are read.
const DEEP_FLOOR: u64 = 64;
const DEEP_READ: usize = 4096;

/// The resolve's cuts, in the order they are drawn.
const LADDER: [(u32, &str); 9] = [
    (diag::PROLOGUE, "prologue"),
    (diag::LIST, "list"),
    (diag::SETUP, "setup"),
    (diag::ORDERS, "orders"),
    (diag::PAIRS, "pairs"),
    (diag::FULL, "full"),
    (diag::F32, "f32"),
    (diag::FLAT, "flat"),
    (diag::ENUM, "enumerate"),
];

const STEPS: [&str; 17] = [
    "split",
    "ladder",
    "wg",
    "peel",
    "peel64",
    "baseline",
    "counts",
    "empty-fragment",
    "discard-first",
    "iterations",
    "gradient-c0",
    "gradient-c1",
    "gradient-c2",
    "gradient-c3",
    "gradient-c4",
    "gradient-c5",
    "bounds",
];
/// The steps drawn only when named: each makes pipelines of its own (`diag::Probe`, the bounds
/// replay).
const PROBE_STEPS: [&str; 10] = [
    "empty-fragment",
    "discard-first",
    "iterations",
    "gradient-c0",
    "gradient-c1",
    "gradient-c2",
    "gradient-c3",
    "gradient-c4",
    "gradient-c5",
    "bounds",
];
const GROUPS: [&str; 7] = ["b", "deep", "official", "kit", "stress", "piles", "thin"];
/// The thin case's frame: its one layer's box two rows tall from an odd row
/// (`measure::thin_gradient`).
const THIN_SIZE: (u32, u32) = (256, 144);
/// The gradient cuts whose frames are compared with the arm's own and the core's: the whole
/// path, and the whole behind the row's bound (`diag::GRADIENT_CUTS`).
const WHOLE_CUTS: [usize; 2] = [4, 5];

fn main() {
    if let Err(e) = run() {
        eprintln!("drawer_diag: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some((command, rest)) = args.split_first() else {
        return Err(USAGE.into());
    };
    match command.as_str() {
        "shape" => shape_command(rest),
        "pipes" => {
            for v in diag::variants() {
                let kind = if v.default { "default" } else { "variant" };
                println!("{}\t{kind}\t{:?}\t{}", v.name, v.layout, v.what);
            }
            Ok(())
        }
        "compile" => compile_command(rest),
        "warm" => warm_command(rest),
        _ => Err(USAGE.into()),
    }
}

fn value(args: &[String], i: &mut usize, flag: &str) -> Result<String, String> {
    *i += 1;
    args.get(*i)
        .cloned()
        .ok_or_else(|| format!("{flag} needs a value"))
}

fn list<T: std::str::FromStr>(text: &str, flag: &str) -> Result<Vec<T>, String> {
    text.split(',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<T>().map_err(|_| format!("{flag}: {s}")))
        .collect()
}

fn size(text: &str) -> Result<(u32, u32), String> {
    let (w, h) = text
        .split_once('x')
        .ok_or_else(|| format!("{text}: not <width>x<height>"))?;
    Ok((
        w.parse().map_err(|_| format!("{text}: width"))?,
        h.parse().map_err(|_| format!("{text}: height"))?,
    ))
}

/// `--door`: whether it is the software adapter's.
fn door(text: &str) -> Result<bool, String> {
    match text {
        "software" => Ok(true),
        "gpu" => Ok(false),
        _ => Err(format!("--door {text}: software or gpu")),
    }
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

fn write_json(path: &Path, value: &Value) -> Result<(), String> {
    write_bytes(
        path,
        serde_json::to_string_pretty(value).expect("json").as_bytes(),
    )
}

// ---------------------------------------------------------------------------------------------
// shape

fn shape_command(args: &[String]) -> Result<(), String> {
    let mut out = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out = Some(PathBuf::from(value(args, &mut i, "--out")?)),
            other => return Err(format!("shape: unknown argument {other}")),
        }
        i += 1;
    }
    let out = out.ok_or("shape: --out")?;
    let shape = shape()?;
    for v in shape["variants"].as_array().into_iter().flatten() {
        if let Some(e) = v.get("error") {
            println!("SHAPE {}: {e}", v["name"]);
            continue;
        }
        for s in v["stages"].as_array().into_iter().flatten() {
            println!(
                "SHAPE {} {}: functions {} (soft binary64 {}), size {} (soft {}), loops {} \
                 (constant {}), inlined {} (soft {}), unrolled {} (soft {}), SPIR-V {} words \
                 ({} unchecked)",
                v["name"].as_str().unwrap_or(""),
                s["entry"].as_str().unwrap_or(""),
                s["functions"],
                s["soft_functions"],
                s["size"],
                s["soft_size"],
                s["loops"],
                s["const_loops"],
                s["inlined"],
                s["soft_inlined"],
                s["unrolled"],
                s["soft_unrolled"],
                s["spirv_words"],
                s["spirv_words_unchecked"],
            );
        }
    }
    write_json(&out, &shape)
}

/// The names of the functions `text` declares (a line beginning `fn <name>(`).
fn fn_names(text: &str) -> HashSet<String> {
    text.lines()
        .filter_map(|l| l.trim_start().strip_prefix("fn "))
        .filter_map(|r| r.split('(').next())
        .map(|n| n.trim().to_string())
        .filter(|n| !n.is_empty())
        .collect()
}

fn file_lines(name: &str, text: &str) -> Value {
    let code = text
        .lines()
        .filter(|l| {
            let t = l.trim();
            !t.is_empty() && !t.starts_with("//")
        })
        .count();
    json!({"file": name, "lines": text.lines().count(), "code_lines": code,
           "functions": fn_names(text).len()})
}

/// `module` parsed and validated as wgpu validates a shader (every capability allowed: the
/// drawer's shaders ask for none).
fn validated(source: &str) -> Result<(naga::Module, naga::valid::ModuleInfo), String> {
    let module =
        naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
    let info = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .map_err(|e| e.to_string())?;
    Ok((module, info))
}

/// wgpu's Vulkan backend's SPIR-V options (`wgpu-hal`'s adapter: SPIR-V 1.6 on a Vulkan 1.3
/// device, indices restricted, buffers left to the device's robust buffer access, loops bounded)
/// with `checked`; without, every check off (what an unchecked module would compile). Each
/// binding is written at its own group and number, as wgpu's layout maps them.
fn spv_options(checked: bool) -> naga::back::spv::Options<'static> {
    use naga::proc::BoundsCheckPolicy as B;
    naga::back::spv::Options {
        lang_version: (1, 6),
        flags: naga::back::spv::WriterFlags::LABEL_VARYINGS
            | naga::back::spv::WriterFlags::FORCE_POINT_SIZE,
        fake_missing_bindings: true,
        bounds_check_policies: naga::proc::BoundsCheckPolicies {
            index: if checked { B::Restrict } else { B::Unchecked },
            buffer: B::Unchecked,
            image_load: B::Unchecked,
            binding_array: B::Unchecked,
        },
        force_loop_bounding: checked,
        ..Default::default()
    }
}

fn shape() -> Result<Value, String> {
    if !diag::files_are_the_drawers() {
        return Err("the diagnosis's file lists are not the drawer's modules".into());
    }
    let mut soft = fn_names(diag::RESOLVE_FILES[0].1);
    soft.extend(fn_names(diag::F64_STUB));
    let mut files = BTreeMap::new();
    for (name, text) in diag::LIST_FILES.iter().chain(diag::RESOLVE_FILES.iter()) {
        files.insert(name.to_string(), file_lines(name, text));
    }
    for (name, text) in [
        ("diag.wgsl", diag::DIAG),
        ("f64_stub.wgsl", diag::F64_STUB),
        ("private_resolve.wgsl", diag::PRIVATE_RESOLVE),
    ] {
        files.insert(name.to_string(), file_lines(name, text));
    }
    let mut variants = Vec::new();
    for v in diag::variants() {
        let mut record = json!({
            "name": v.name, "what": v.what, "default": v.default,
            "constants": v.constants.iter().map(|(k, x)| json!([k, x])).collect::<Vec<_>>(),
            "files": v.files.iter().map(|(n, _)| *n).collect::<Vec<_>>(),
            "source_lines": v.source.lines().count(),
        });
        let (module, info) = match validated(&v.source) {
            Ok(m) => m,
            Err(e) => {
                record["error"] = json!(e);
                variants.push(record);
                continue;
            }
        };
        let mut constants = naga::back::PipelineConstants::default();
        for (k, x) in &v.constants {
            constants.insert((*k).to_string(), *x);
        }
        let entries: Vec<(naga::ShaderStage, &str)> = match v.layout {
            diag::Layout::Compute => vec![(naga::ShaderStage::Compute, v.entry)],
            _ => vec![
                (naga::ShaderStage::Vertex, v.vertex.expect("a vertex stage")),
                (naga::ShaderStage::Fragment, v.entry),
            ],
        };
        let mut stages = Vec::new();
        for (stage, entry) in entries {
            match stage_shape(&module, &info, &constants, stage, entry, &soft) {
                Ok(s) => stages.push(s),
                Err(e) => record["error"] = json!(format!("{entry}: {e}")),
            }
        }
        record["stages"] = json!(stages);
        variants.push(record);
    }
    Ok(json!({
        "unroll_most": UNROLL_MOST,
        "soft_functions_declared": soft.len(),
        "files": files.into_values().collect::<Vec<_>>(),
        "variants": variants,
    }))
}

/// One entry point's shape: its overrides applied as wgpu applies them, then its SPIR-V written
/// with and without wgpu's checks.
fn stage_shape(
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    constants: &naga::back::PipelineConstants,
    stage: naga::ShaderStage,
    entry: &str,
    soft: &HashSet<String>,
) -> Result<Value, String> {
    let (m, i) = naga::back::pipeline_constants::process_overrides(
        module,
        info,
        Some((stage, entry)),
        constants,
    )
    .map_err(|e| format!("overrides: {e}"))?;
    let mut s = module_shape(&m, soft);
    let options = naga::back::spv::PipelineOptions {
        shader_stage: stage,
        entry_point: entry.to_string(),
    };
    for (key, checked) in [("spirv_words", true), ("spirv_words_unchecked", false)] {
        let words = naga::back::spv::write_vec(&m, &i, &spv_options(checked), Some(&options))
            .map_err(|e| format!("SPIR-V: {e}"))?;
        s[key] = json!(words.len());
    }
    s["entry"] = json!(entry);
    s["stage"] = json!(format!("{stage:?}"));
    Ok(s)
}

/// What one function's body holds: statements and emitted expressions (`size`, and `unrolled`
/// with each loop of a constant trip count of at most [`UNROLL_MOST`] counted that many times),
/// its loops, and its calls with the times an unrolled body makes each.
#[derive(Default)]
struct Walk {
    statements: u64,
    emitted: u64,
    size: u64,
    unrolled: u64,
    loops: u64,
    const_loops: u64,
    calls: Vec<(naga::Handle<naga::Function>, u64)>,
}

/// A loop's constant trip count, where its body begins as the WGSL front end lowers a `for` whose
/// condition is a local variable against a constant (`if !(i < n) { break; }`; its start taken as
/// 0).
fn trip(m: &naga::Module, f: &naga::Function, body: &naga::Block) -> Option<u64> {
    let first = body
        .iter()
        .find(|s| !matches!(s, naga::Statement::Emit(_)))?;
    let naga::Statement::If {
        condition,
        accept,
        reject,
    } = first
    else {
        return None;
    };
    if !accept.is_empty()
        || reject.len() != 1
        || !matches!(reject.first(), Some(naga::Statement::Break))
    {
        return None;
    }
    let naga::Expression::Binary { op, left, right } = &f.expressions[*condition] else {
        return None;
    };
    let naga::Expression::Load { pointer } = &f.expressions[*left] else {
        return None;
    };
    if !matches!(f.expressions[*pointer], naga::Expression::LocalVariable(_)) {
        return None;
    }
    let literal = |l: &naga::Literal| match *l {
        naga::Literal::U32(v) => Some(u64::from(v)),
        naga::Literal::I32(v) if v >= 0 => Some(v as u64),
        _ => None,
    };
    let n = match &f.expressions[*right] {
        naga::Expression::Literal(l) => literal(l)?,
        naga::Expression::Constant(c) => match &m.global_expressions[m.constants[*c].init] {
            naga::Expression::Literal(l) => literal(l)?,
            _ => return None,
        },
        _ => return None,
    };
    match op {
        naga::BinaryOperator::Less => Some(n),
        naga::BinaryOperator::LessEqual => Some(n + 1),
        _ => None,
    }
}

fn walk(m: &naga::Module, f: &naga::Function, block: &naga::Block, times: u64, w: &mut Walk) {
    for s in block.iter() {
        w.statements += 1;
        w.size += 1;
        w.unrolled = w.unrolled.saturating_add(times);
        match s {
            naga::Statement::Emit(r) => {
                let n = r.index_range().len() as u64;
                w.emitted += n;
                w.size += n;
                w.unrolled = w.unrolled.saturating_add(n.saturating_mul(times));
            }
            naga::Statement::Block(b) => walk(m, f, b, times, w),
            naga::Statement::If { accept, reject, .. } => {
                walk(m, f, accept, times, w);
                walk(m, f, reject, times, w);
            }
            naga::Statement::Switch { cases, .. } => {
                for c in cases {
                    walk(m, f, &c.body, times, w);
                }
            }
            naga::Statement::Loop {
                body, continuing, ..
            } => {
                w.loops += 1;
                let k = match trip(m, f, body) {
                    Some(t) if t <= UNROLL_MOST => {
                        w.const_loops += 1;
                        t.max(1)
                    }
                    _ => 1,
                };
                walk(m, f, body, times.saturating_mul(k), w);
                walk(m, f, continuing, times.saturating_mul(k), w);
            }
            naga::Statement::Call { function, .. } => w.calls.push((*function, times)),
            _ => {}
        }
    }
}

/// A function's size with its calls inlined, and unrolled too, and the soft binary64 functions'
/// share of each.
#[derive(Clone, Copy, Default)]
struct Inlined {
    inlined: u64,
    unrolled: u64,
    soft_inlined: u64,
    soft_unrolled: u64,
}

fn inlined(
    w: &Walk,
    is_soft: bool,
    done: &HashMap<naga::Handle<naga::Function>, Inlined>,
) -> Inlined {
    let mut out = Inlined {
        inlined: w.size,
        unrolled: w.unrolled,
        ..Default::default()
    };
    for (callee, times) in &w.calls {
        let c = done[callee];
        out.inlined = out.inlined.saturating_add(c.inlined);
        out.unrolled = out.unrolled.saturating_add(times.saturating_mul(c.unrolled));
        out.soft_inlined = out.soft_inlined.saturating_add(c.soft_inlined);
        out.soft_unrolled = out
            .soft_unrolled
            .saturating_add(times.saturating_mul(c.soft_unrolled));
    }
    if is_soft {
        out.soft_inlined = out.inlined;
        out.soft_unrolled = out.unrolled;
    }
    out
}

/// One entry point's module (its overrides applied, compacted to what it reaches): see `shape`.
fn module_shape(m: &naga::Module, soft: &HashSet<String>) -> Value {
    let mut done: HashMap<naga::Handle<naga::Function>, Inlined> = HashMap::new();
    let (mut statements, mut emitted, mut size, mut loops, mut const_loops, mut calls) =
        (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut soft_functions, mut soft_size) = (0u64, 0u64);
    // naga orders a callee before its callers.
    for (h, f) in m.functions.iter() {
        let mut w = Walk::default();
        walk(m, f, &f.body, 1, &mut w);
        let is_soft = f.name.as_deref().is_some_and(|n| soft.contains(n));
        if is_soft {
            soft_functions += 1;
            soft_size += w.size;
        }
        statements += w.statements;
        emitted += w.emitted;
        size += w.size;
        loops += w.loops;
        const_loops += w.const_loops;
        calls += w.calls.len() as u64;
        let i = inlined(&w, is_soft, &done);
        done.insert(h, i);
    }
    let mut entry = Inlined::default();
    for ep in &m.entry_points {
        let mut w = Walk::default();
        walk(m, &ep.function, &ep.function.body, 1, &mut w);
        statements += w.statements;
        emitted += w.emitted;
        size += w.size;
        loops += w.loops;
        const_loops += w.const_loops;
        calls += w.calls.len() as u64;
        entry = inlined(&w, false, &done);
    }
    let (private, function) = memory(m);
    json!({
        "functions": m.functions.len(),
        "soft_functions": soft_functions,
        "statements": statements,
        "emitted_expressions": emitted,
        "size": size,
        "soft_size": soft_size,
        "loops": loops,
        "const_loops": const_loops,
        "call_sites": calls,
        "inlined": entry.inlined,
        "soft_inlined": entry.soft_inlined,
        "unrolled": entry.unrolled,
        "soft_unrolled": entry.soft_unrolled,
        "private_bytes": private,
        "function_bytes": function,
    })
}

/// The bytes a module keeps in the private address space, and the most its functions' own
/// variables hold at once along a chain of calls from an entry point, as naga lays them out.
fn memory(m: &naga::Module) -> (u32, u32) {
    let mut layouter = naga::proc::Layouter::default();
    if layouter.update(m.to_ctx()).is_err() {
        return (0, 0);
    }
    let private = m
        .global_variables
        .iter()
        .filter(|(_, g)| g.space == naga::AddressSpace::Private)
        .map(|(_, g)| layouter[g.ty].size)
        .sum();
    let own = |f: &naga::Function| -> u32 {
        f.local_variables
            .iter()
            .map(|(_, l)| layouter[l.ty].size)
            .sum()
    };
    let mut deepest: HashMap<naga::Handle<naga::Function>, u32> = HashMap::new();
    let chain = |f: &naga::Function, deepest: &HashMap<naga::Handle<naga::Function>, u32>| {
        let mut w = Walk::default();
        walk(m, f, &f.body, 1, &mut w);
        own(f) + w.calls.iter().map(|(h, _)| deepest[h]).max().unwrap_or(0)
    };
    for (h, f) in m.functions.iter() {
        let d = chain(f, &deepest);
        deepest.insert(h, d);
    }
    let function = m
        .entry_points
        .iter()
        .map(|e| chain(&e.function, &deepest))
        .max()
        .unwrap_or(0);
    (private, function)
}

// ---------------------------------------------------------------------------------------------
// compile

fn compile_command(args: &[String]) -> Result<(), String> {
    let (mut pipe, mut software, mut draw) = (None, None, false);
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--pipe" => pipe = Some(value(args, &mut i, "--pipe")?),
            "--door" => software = Some(door(&value(args, &mut i, "--door")?)?),
            "--draw" => draw = true,
            other => return Err(format!("compile: unknown argument {other}")),
        }
        i += 1;
    }
    let pipe = pipe.ok_or("compile: --pipe")?;
    let software = software.ok_or("compile: --door")?;
    let v = diag::variants()
        .into_iter()
        .find(|v| v.name == pipe)
        .ok_or_else(|| format!("no pipeline named {pipe}"))?;
    let t = Instant::now();
    let r = diag::compile(&pipe, software, draw)?;
    let line = json!({
        "name": pipe, "what": v.what, "default": v.default, "entry": v.entry,
        "adapter": r.adapter, "driver": r.driver, "software": r.software,
        "timestamps": r.timestamps, "module_s": secs(r.module), "pipeline_s": secs(r.pipeline),
        "first_draw_s": r.first_draw.map(secs), "process_s": secs(t.elapsed()),
    });
    println!("COMPILE {line}");
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// warm

struct WarmOptions {
    software: bool,
    out: PathBuf,
    compare: Option<String>,
    keep: bool,
    steps: HashSet<String>,
    groups: HashSet<String>,
    only: Vec<String>,
    reps: usize,
    arms: Vec<Arm>,
    kit_sizes: Vec<Option<(u32, u32)>>,
    depths: Vec<u32>,
    peel: Vec<u32>,
    official: Vec<(String, PathBuf)>,
    frames: Vec<usize>,
    peel_frame: usize,
    size: (u32, u32),
    threads: usize,
    deadline: Option<u64>,
    expect_revision: Option<String>,
    expect_pin: Option<String>,
    expect_affinity: Option<String>,
    /// Only these of each frame's layers drawn (its triangles and blocks kept); each layer
    /// drawn alone after the split; the count and list passes inside this rectangle alone.
    layers: Option<Vec<usize>>,
    per_layer: bool,
    scissor: Option<[u32; 4]>,
    /// These layers (indices into the frame's) dumped as the drawer packs the frame drawn
    /// (`Drawer::dump_layer`).
    dump_layers: Vec<usize>,
    /// The split laps' passes' draws stamped apart (`Tuning::split_draws`), each producer's
    /// chunk cut at these bytes (`Tuning::chunk_bytes`).
    split_draws: bool,
    chunk_bytes: Option<u64>,
}

fn warm_options(args: &[String]) -> Result<WarmOptions, String> {
    let all = |names: &[&str]| names.iter().map(|s| s.to_string()).collect::<HashSet<_>>();
    let mut o = WarmOptions {
        software: true,
        out: PathBuf::new(),
        compare: None,
        keep: false,
        steps: STEPS
            .iter()
            .filter(|s| !PROBE_STEPS.contains(s))
            .map(|s| s.to_string())
            .collect(),
        groups: all(&GROUPS),
        only: Vec::new(),
        reps: 3,
        arms: vec![Arm::Exact],
        kit_sizes: vec![None, Some((480, 270))],
        depths: vec![118, 228, 512],
        peel: vec![1, 2, 4, 8, 16, 32, 0],
        official: Vec::new(),
        frames: vec![0, 50, 100],
        peel_frame: 50,
        size: (1920, 1080),
        threads: 2,
        deadline: None,
        expect_revision: None,
        expect_pin: None,
        expect_affinity: None,
        layers: None,
        per_layer: false,
        scissor: None,
        dump_layers: Vec::new(),
        split_draws: false,
        chunk_bytes: None,
    };
    let (mut door_set, mut out_set) = (false, false);
    // `--probe`'s steps, added to `--steps` wherever either stands.
    let mut probe_steps = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let flag = args[i].clone();
        match flag.as_str() {
            "--door" => {
                o.software = door(&value(args, &mut i, &flag)?)?;
                door_set = true;
            }
            "--out" => {
                o.out = PathBuf::from(value(args, &mut i, &flag)?);
                out_set = true;
            }
            "--compare" => o.compare = Some(value(args, &mut i, &flag)?),
            "--keep" => o.keep = true,
            "--steps" | "--groups" => {
                let given: HashSet<String> = list::<String>(&value(args, &mut i, &flag)?, &flag)?
                    .into_iter()
                    .collect();
                let known = if flag == "--steps" { &STEPS[..] } else { &GROUPS[..] };
                if let Some(bad) = given.iter().find(|s| !known.contains(&s.as_str())) {
                    return Err(format!("{flag}: {bad}"));
                }
                if flag == "--steps" {
                    o.steps = given;
                } else {
                    o.groups = given;
                }
            }
            "--only" => o.only.push(value(args, &mut i, &flag)?),
            "--reps" => {
                o.reps = value(args, &mut i, &flag)?
                    .parse()
                    .map_err(|_| "--reps".to_string())?
            }
            "--arms" => {
                o.arms = list::<String>(&value(args, &mut i, &flag)?, &flag)?
                    .iter()
                    .map(|a| match a.as_str() {
                        "exact" => Ok(Arm::Exact),
                        "approximate" => Ok(Arm::Approximate),
                        _ => Err(format!("--arms: {a}")),
                    })
                    .collect::<Result<_, _>>()?
            }
            "--kit-sizes" => {
                o.kit_sizes = list::<String>(&value(args, &mut i, &flag)?, &flag)?
                    .iter()
                    .map(|s| if s == "own" { Ok(None) } else { size(s).map(Some) })
                    .collect::<Result<_, _>>()?
            }
            "--depths" => o.depths = list(&value(args, &mut i, &flag)?, &flag)?,
            "--peel" => o.peel = list(&value(args, &mut i, &flag)?, &flag)?,
            "--official" => {
                let v = value(args, &mut i, &flag)?;
                let (name, file) = v
                    .split_once('=')
                    .ok_or_else(|| format!("--official {v}: <name>=<file>"))?;
                o.official.push((name.to_string(), PathBuf::from(file)));
            }
            "--frames" => o.frames = list(&value(args, &mut i, &flag)?, &flag)?,
            "--peel-frame" => {
                o.peel_frame = value(args, &mut i, &flag)?
                    .parse()
                    .map_err(|_| "--peel-frame".to_string())?
            }
            "--size" => o.size = size(&value(args, &mut i, &flag)?)?,
            "--threads" => {
                o.threads = value(args, &mut i, &flag)?
                    .parse()
                    .map_err(|_| "--threads".to_string())?
            }
            "--deadline" => {
                o.deadline = Some(
                    value(args, &mut i, &flag)?
                        .parse()
                        .map_err(|_| "--deadline".to_string())?,
                )
            }
            "--expect-revision" => o.expect_revision = Some(value(args, &mut i, &flag)?),
            "--expect-pin" => o.expect_pin = Some(value(args, &mut i, &flag)?),
            "--expect-affinity" => o.expect_affinity = Some(value(args, &mut i, &flag)?),
            "--layers" => o.layers = Some(layer_set(&value(args, &mut i, &flag)?)?),
            "--per-layer" => o.per_layer = true,
            "--probe" => {
                let p = value(args, &mut i, &flag)?;
                if !PROBE_STEPS.contains(&p.as_str()) {
                    return Err(format!("--probe {p}: one of {}", PROBE_STEPS.join(", ")));
                }
                probe_steps.push(p);
            }
            "--split-draws" => o.split_draws = true,
            "--chunk-bytes" => {
                o.chunk_bytes = Some(
                    value(args, &mut i, &flag)?
                        .parse()
                        .map_err(|_| "--chunk-bytes".to_string())?,
                )
            }
            "--scissor" => o.scissor = Some(rect(&value(args, &mut i, &flag)?)?),
            "--dump-layer" => o.dump_layers = layer_set(&value(args, &mut i, &flag)?)?,
            other => return Err(format!("warm: unknown argument {other}\n{USAGE}")),
        }
        i += 1;
    }
    if !door_set || !out_set {
        return Err(format!("warm: --door and --out are required\n{USAGE}"));
    }
    o.steps.extend(probe_steps);
    if o.reps == 0 {
        return Err("--reps: at least 1".into());
    }
    Ok(o)
}

/// `--layers`: `none`, or layer indices and inclusive ranges (`0-3,7`), ascending, once each.
fn layer_set(text: &str) -> Result<Vec<usize>, String> {
    if text == "none" {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    for part in text.split(',') {
        let bad = || format!("--layers {text}: indices and ranges (0-3,7), or none");
        let (a, b) = match part.split_once('-') {
            Some((a, b)) => (a, b),
            None => (part, part),
        };
        let (a, b): (usize, usize) = (a.parse().map_err(|_| bad())?, b.parse().map_err(|_| bad())?);
        if b < a {
            return Err(bad());
        }
        out.extend(a..=b);
    }
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// `--scissor x,y,width,height`.
fn rect(text: &str) -> Result<[u32; 4], String> {
    let v: Vec<u32> = list(text, "--scissor")?;
    match v[..] {
        [x, y, w, h] if w > 0 && h > 0 => Ok([x, y, w, h]),
        _ => Err(format!("--scissor {text}: x,y,width,height")),
    }
}

/// `data` with only its layers `keep` (indices into its layers), its triangles and blocks kept
/// unless `alone`.
fn with_layers(data: &PreparedData, keep: &[usize], alone: bool) -> PreparedData {
    let mut out = data.clone();
    out.layers = keep.iter().filter_map(|&k| data.layers.get(k).cloned()).collect();
    if alone {
        out.triangles.clear();
        out.blocks.clear();
    }
    out
}

/// Each layer's paint, box, outline and depth, as the drawer uploads it.
fn layer_rows(data: &PreparedData) -> Value {
    let rows: Vec<Value> = data
        .layers
        .iter()
        .enumerate()
        .map(|(k, l)| {
            let paint = ["solid", "gradient", "lit"]
                .get(usize::from(l.paint))
                .copied()
                .unwrap_or("unknown");
            let depth = if l.depth == 0 { "plane" } else { "curve" };
            json!({
                "layer": k, "order": l.order, "sub": l.sub, "paint": paint, "box": l.bbox,
                "edges": l.edges[1] - l.edges[0], "flats": l.flats[1] - l.flats[0],
                "bands": l.bands[1] - l.bands[0], "depth": depth, "opaque": l.opaque,
            })
        })
        .collect();
    json!(rows)
}

/// The drawer's frame against the core's: equal, its widest gap in a channel, and its pixels a
/// channel of which is more than 1 apart (past 1/255).
fn equality(ours: &[u8], core: &[u8]) -> Value {
    if ours.len() != core.len() {
        return json!({"equals_core": false, "error": "frames of different sizes"});
    }
    let mut widest = 0u8;
    let mut past = 0u64;
    for (a, b) in ours.chunks_exact(4).zip(core.chunks_exact(4)) {
        let gap = a.iter().zip(b).map(|(x, y)| x.abs_diff(*y)).max().unwrap_or(0);
        widest = widest.max(gap);
        past += u64::from(gap > 1);
    }
    json!({"equals_core": ours == core, "widest_gap": widest, "pixels_past_1": past})
}

/// The split laps' tuning: every pass apart, and with `--split-draws` each pass's draws.
fn split_tuning(o: &WarmOptions) -> Tuning {
    Tuning {
        split_passes: true,
        split_draws: o.split_draws,
        chunk_bytes: o.chunk_bytes,
        ..Default::default()
    }
}

/// A row of `names` and their `values`.
fn named(names: &[&str], values: &[u32]) -> Value {
    Value::Object(
        names
            .iter()
            .zip(values)
            .map(|(n, v)| (n.to_string(), json!(v)))
            .collect(),
    )
}

/// One pass's counts from a counted draw: per site its most and where, its sum and its
/// invocations; per producer its fragments; its vertex stages' quads; each layer it reached
/// (`layer`: its index in the frame, before `--layers`).
fn counts_json(c: &diag::PassCounts, kept: Option<&[usize]>) -> Value {
    let sites: serde_json::Map<String, Value> = c
        .sites
        .iter()
        .map(|s| {
            let v = json!({"max": s.max, "at": s.at, "sum": s.sum, "invocations": s.invocations});
            (s.site.clone(), v)
        })
        .collect();
    let fragments: serde_json::Map<String, Value> = diag::PRODUCERS
        .iter()
        .zip(&c.fragments)
        .map(|(p, f)| (p.to_string(), named(&diag::KIND_WORDS, f)))
        .collect();
    let vertex = c.vertex.as_ref().map(|v| {
        diag::PRODUCERS
            .iter()
            .zip(v)
            .map(|(p, w)| (p.to_string(), named(&diag::VERTEX_WORDS, w)))
            .collect::<serde_json::Map<String, Value>>()
    });
    let layers: Vec<Value> = c
        .layers
        .iter()
        .map(|(k, w)| {
            let mut row = named(&diag::LAYER_PROBE, w);
            let k = *k as usize;
            row["layer"] = json!(kept.map_or(Some(k), |keep| keep.get(k).copied()));
            row
        })
        .collect();
    json!({"sites": sites, "fragments": fragments, "vertex": vertex, "layers": layers})
}

/// Each split pass's draws' GPU times (`Drawer::take_draw_times`).
fn draws_json(draws: &[(String, Vec<(String, Duration)>)]) -> Value {
    json!(draws
        .iter()
        .map(|(pass, d)| json!({"pass": pass,
                                "draws": d.iter().map(|(l, t)| json!([l, secs(*t)])).collect::<Vec<_>>()}))
        .collect::<Vec<_>>())
}

/// One draw with the counted list pipelines (`diag::Probe::Counted`), every pass split: per pass,
/// each loop site and bound reached, its most in one invocation and where, its sum; the
/// fragments by producer; the vertex stages' quads; each layer's. `own`: this arm's frame, which
/// the counted pipelines must draw unchanged.
fn iteration_draw(
    drawer: &mut Drawer,
    data: &PreparedData,
    own: &[u8],
    tuning: Tuning,
    kept: Option<&[usize]>,
) -> Result<Value, String> {
    drawer.set_probe(Some(diag::Probe::Counted), data.layers.len());
    let vertex = drawer.counts_vertices();
    drawer.tune(tuning);
    let drawn = timed_draw(drawer, data, "counted");
    let counts = drawer.take_counts();
    let draws = drawer.take_draw_times();
    drawer.set_probe(None, 0);
    drawer.tune(Tuning::default());
    let (wall, d) = drawn?;
    let mut passes = serde_json::Map::new();
    for c in &counts {
        let key = if passes.contains_key(&c.pass) {
            format!("{} ({})", c.pass, passes.len())
        } else {
            c.pass.clone()
        };
        passes.insert(key, counts_json(c, kept));
    }
    Ok(json!({"wall_s": wall, "same_frame": d.rgba == own, "vertex_counted": vertex,
              "lap": lap_json(Duration::from_secs_f64(wall), &d.stats),
              "draws": draws_json(&draws), "passes": passes}))
}

/// `reps` split laps with a probe's list pipelines (`diag::Probe::DiscardFirst` or
/// `EmptyFragment`): what the count and list passes cost without their fragment stage's work.
fn probe_laps(
    drawer: &mut Drawer,
    data: &PreparedData,
    reps: usize,
    tuning: Tuning,
    probe: diag::Probe,
) -> Result<Value, String> {
    drawer.set_probe(Some(probe), 0);
    let laps = split_laps(drawer, data, reps, tuning);
    drawer.set_probe(None, 0);
    Ok(json!(laps?))
}

/// `reps` split laps with gradient cut `cut`'s list pipelines (`diag::Probe::Gradient`); with
/// `own`, one more draw, its frame against the arm's own and, with `core`, the core's.
fn gradient_laps(
    drawer: &mut Drawer,
    data: &PreparedData,
    reps: usize,
    tuning: Tuning,
    cut: usize,
    own: Option<&[u8]>,
    core: Option<&[u8]>,
) -> Value {
    drawer.set_probe(Some(diag::Probe::Gradient(cut as u8)), 0);
    let laps = split_laps(drawer, data, reps, tuning);
    let frame = own.map(|_| drawer.draw_data(data));
    drawer.set_probe(None, 0);
    let mut out = match laps {
        Ok(laps) => json!({"cut": cut, "what": diag::GRADIENT_CUTS[cut], "laps": laps}),
        Err(e) => return json!({"cut": cut, "error": e}),
    };
    match (frame, own) {
        (Some(Ok(d)), Some(own)) => {
            out["same_frame"] = json!(d.rgba == own);
            if let Some(core) = core {
                out["equality"] = equality(&d.rgba, core);
            }
        }
        (Some(Err(e)), _) => out["frame_error"] = json!(e.to_string()),
        _ => {}
    }
    out
}

/// The bounds replay (`Drawer::replay_bounds`) of the frame's layers in each arm, with the
/// drawer's gradient path (cut 4) and behind the row's bound (cut 5): per arm and cut each layer
/// whose replay read anything outside its own words, and the totals; and what breaks the bound
/// the cut 5 module is to hold (a pixel reading outside its layer), one line each.
fn bounds_replay(
    drawer: &mut Drawer,
    data: &PreparedData,
    arms: &[Arm],
    kept: Option<&[usize]>,
) -> Result<(Value, Vec<String>), String> {
    let mut out = serde_json::Map::new();
    let mut broken = Vec::new();
    for &arm in arms {
        drawer.set_arm(arm);
        let mut cuts = serde_json::Map::new();
        for cut in WHOLE_CUTS {
            let t = Instant::now();
            let layers = drawer
                .replay_bounds(data, cut, None)
                .map_err(|e| format!("the bounds replay ({}, cut {cut}): {e}", arm_name(arm)))?;
            let frame_layer = |k: usize| kept.map_or(k, |keep| keep[k]);
            let total = |f: fn(&diag::LayerBounds) -> u32| -> u64 {
                layers.iter().map(|l| u64::from(f(l))).sum()
            };
            let offending: Vec<Value> = layers
                .iter()
                .filter(|l| l.row_past + l.stray + l.past_chunk > 0)
                .map(|l| {
                    json!({"layer": frame_layer(l.layer), "box": l.bbox, "paint": l.paint,
                           "pixels": l.pixels, "row_past": l.row_past, "stray": l.stray,
                           "past_chunk": l.past_chunk, "reads_most": l.reads_most,
                           "reads_at": l.reads_at,
                           "pixels_kept": l.offending.iter().map(|p| json!({
                               "x": p[0], "y": p[1], "reads": p[2], "stray": p[3],
                               "first_stray": p[4], "past_chunk": p[5], "row_past": p[6],
                           })).collect::<Vec<_>>()})
                })
                .collect();
            let most = layers.iter().max_by_key(|l| l.reads_most);
            if cut == 5 {
                for l in layers.iter().filter(|l| l.row_past + l.stray + l.past_chunk > 0) {
                    broken.push(format!(
                        "the bounds replay ({}): layer {} read outside its words behind the \
                         row's bound ({} row, {} stray, {} past the chunk of {} pixels)",
                        arm_name(arm),
                        frame_layer(l.layer),
                        l.row_past,
                        l.stray,
                        l.past_chunk,
                        l.pixels
                    ));
                }
            }
            cuts.insert(
                format!("c{cut}"),
                json!({
                    "wall_s": secs(t.elapsed()), "layers": layers.len(),
                    "pixels": total(|l| l.pixels), "row_past": total(|l| l.row_past),
                    "stray": total(|l| l.stray), "past_chunk": total(|l| l.past_chunk),
                    "reads_most": most.map(|l| json!({"reads": l.reads_most, "at": l.reads_at,
                                                      "layer": frame_layer(l.layer)})),
                    "offending": offending,
                }),
            );
        }
        out.insert(arm_name(arm).to_string(), Value::Object(cuts));
    }
    drawer.set_arm(Arm::Exact);
    Ok((Value::Object(out), broken))
}

/// A layer's dump (`diag::LayerDump`), `layer` its index in the frame.
fn dump_json(d: &diag::LayerDump, layer: usize) -> Value {
    let h = &d.header;
    let stops: Vec<Value> = d
        .stops
        .get(1..)
        .unwrap_or_default()
        .chunks(3)
        .map(|s| {
            json!({"position": s[0] as i32, "rgba16": [s[1] & 0xffff, s[1] >> 16, s[2] & 0xffff,
                   s[2] >> 16], "words": s})
        })
        .collect();
    let runs: Vec<Value> = d
        .runs
        .iter()
        .map(|row| {
            json!(row
                .iter()
                .map(|r| json!({
                    "start": r[0], "t": (u64::from(r[1]) | u64::from(r[2]) << 32) as i64,
                    "step_words": [r[3], r[4], r[5]],
                }))
                .collect::<Vec<_>>())
        })
        .collect();
    let outside: Vec<Value> = d
        .outside
        .iter()
        .map(|o| {
            json!({
                "row": o.row,
                "reads": o.reads.iter().map(|(i, v)| json!({"index": i, "word": v}))
                    .collect::<Vec<_>>(),
                "policies": o.policies.iter().map(|p| json!({
                    "policy": p.policy, "first": p.first, "count": p.count, "at": p.at,
                    "at_in_chunk": p.at_in_chunk, "scans": p.scans,
                })).collect::<Vec<_>>(),
            })
        })
        .collect();
    json!({
        "layer": layer, "drawn_as": d.layer, "chunk": d.chunk, "chunk_words": d.chunk_words,
        "last_word": d.last_word, "header_at": d.header_at, "header": h,
        "box": [h[0] & 0xffff, h[0] >> 16, h[1] & 0xffff, h[1] >> 16],
        "kind": h[2] & 255, "opaque": (h[2] >> 8) & 255, "colour": h[3], "paint": h[4],
        "runs_block": h[5], "band0": h[6], "bands": h[7], "bands_list": h[8], "edges": h[9],
        "entries": h[10], "data": d.data, "stop_count": d.stops.first(), "stops": stops,
        "rows": d.rows, "runs": runs, "outside": outside,
    })
}

/// One stream state at one size, and the steps it is drawn for.
struct Case {
    name: String,
    group: &'static str,
    stream: Stream,
    width: u32,
    height: u32,
    split: bool,
    ladder: bool,
    wg: bool,
    peel: bool,
    baseline: bool,
}

struct Warm {
    o: WarmOptions,
    drawers: HashMap<(u32, u32), Drawer>,
    id: String,
    written: Vec<String>,
    skipped: Vec<String>,
    failures: Vec<String>,
    /// Why the diagnosis's module cannot be drawn with, if it cannot (its steps are then not run).
    diag_error: Option<String>,
}

fn arm_name(arm: Arm) -> &'static str {
    match arm {
        Arm::Exact => "exact",
        Arm::Approximate => "approximate",
    }
}

fn stats_json(s: &DrawStats) -> Value {
    json!({
        "fragments": s.fragments, "batches": s.batches, "rounds": s.rounds,
        "split_tiles": s.split_tiles, "deepest": s.deepest, "undecided": s.undecided,
        "coverage": s.coverage, "exact_relations": s.exact_relations,
        "pool_records": s.pool_records, "record_bytes": s.record_bytes,
        "upload_s": secs(s.upload), "draw_s": secs(s.draw),
    })
}

/// The step a split draw's pass is one of (`Tuning::split_passes`' names).
fn category(name: &str) -> &'static str {
    if name.starts_with("upload") {
        "upload"
    } else if name.starts_with("work buffer") {
        "zero"
    } else if name.starts_with("count set-up") {
        "count_setup"
    } else if name == "count pass" {
        "count_pass"
    } else if name.starts_with("count read-back") {
        "count_readback"
    } else if name.starts_with("tiles and batches") {
        "packing"
    } else if name.ends_with(": list pass") {
        "list"
    } else if name.ends_with(": resolve") {
        "resolve"
    } else if name.contains(" set-up (CPU: membership") {
        "round_setup"
    } else if name.ends_with("batch counts read back") {
        "batch_readback"
    } else if name.ends_with("leaves read back") {
        "leaves_readback"
    } else if name.starts_with("frame read back") {
        "frame_readback"
    } else {
        "other"
    }
}

/// One timed draw: its wall time, its stats, and under `split_passes` each step summed by
/// [`category`] (its GPU time where every pass of it has one) and each pass.
fn lap_json(wall: Duration, stats: &DrawStats) -> Value {
    let mut by: BTreeMap<&'static str, (f64, Option<f64>, u32)> = BTreeMap::new();
    for p in &stats.passes {
        let e = by.entry(category(&p.name)).or_insert((0.0, Some(0.0), 0));
        e.0 += secs(p.wall);
        e.1 = match (e.1, p.gpu) {
            (Some(a), Some(g)) => Some(a + secs(g)),
            _ => None,
        };
        e.2 += 1;
    }
    let steps: serde_json::Map<String, Value> = by
        .iter()
        .map(|(k, (w, g, n))| (k.to_string(), json!({"wall_s": w, "gpu_s": g, "passes": n})))
        .collect();
    json!({
        "wall_s": secs(wall),
        "draw_s": secs(stats.draw),
        "upload_s": secs(stats.upload),
        "fragments": stats.fragments,
        "batches": stats.batches,
        "rounds": stats.rounds,
        "deepest": stats.deepest,
        "steps": steps,
        "passes": stats.passes.iter()
            .map(|p| json!([p.name, secs(p.wall), p.gpu.map(secs)]))
            .collect::<Vec<_>>(),
    })
}

/// `reps` draws of `data` under `tuning` (`split_passes`), each a [`lap_json`] with its draws'
/// times where `split_draws` stamped them apart.
fn split_laps(
    drawer: &mut Drawer,
    data: &PreparedData,
    reps: usize,
    tuning: Tuning,
) -> Result<Vec<Value>, String> {
    drawer.tune(tuning);
    drawer.take_draw_times();
    let mut laps = Vec::new();
    let mut result = Ok(());
    for _ in 0..reps {
        let t = Instant::now();
        match drawer.draw_data(data) {
            Ok(d) => {
                let mut lap = lap_json(t.elapsed(), &d.stats);
                let draws = drawer.take_draw_times();
                if !draws.is_empty() {
                    lap["draws"] = draws_json(&draws);
                }
                laps.push(lap);
            }
            Err(e) => {
                result = Err(format!("a split lap: {e}"));
                break;
            }
        }
    }
    drawer.tune(Tuning::default());
    result.map(|()| laps)
}

/// A timed draw of `data`, its wall time and the frame.
fn timed_draw(
    drawer: &mut Drawer,
    data: &PreparedData,
    what: &str,
) -> Result<(f64, Drawn), String> {
    // `DIAG_TRACE` names each draw before and after it on stderr: where a process that dies
    // inside a draw (a driver's crash) died.
    let trace = std::env::var_os("DIAG_TRACE").is_some();
    if trace {
        eprintln!("  draw {what} ...");
    }
    let t = Instant::now();
    let d = drawer
        .draw_data(data)
        .map_err(|e| format!("{what}: {e}"))?;
    if trace {
        eprintln!("  draw {what}: {:.1}s", secs(t.elapsed()));
    }
    Ok((secs(t.elapsed()), d))
}

fn baseline_json(r: &baseline::Reading) -> Value {
    let laps = |l: &[baseline::Lap]| {
        l.iter()
            .map(|lap| {
                json!({"wall_s": secs(lap.wall),
                       "passes": lap.passes.iter().map(|(n, g)| json!([n, g.map(secs)]))
                           .collect::<Vec<_>>()})
            })
            .collect::<Vec<_>>()
    };
    json!({
        "adapter": r.adapter, "timestamps": r.timestamps, "triangles": r.triangles,
        "opaque_triangles": r.opaque_triangles, "layers": r.layers, "blocks": r.blocks,
        "opaque_first_s": secs(r.opaque_first), "opaque": laps(&r.opaque),
        "wboit_first_s": secs(r.wboit_first), "wboit": laps(&r.wboit),
    })
}

impl Warm {
    fn drawer(&mut self, width: u32, height: u32) -> Result<&mut Drawer, String> {
        if !self.drawers.contains_key(&(width, height)) {
            let d = Drawer::open_timed(self.o.software, width, height)
                .map_err(|e| format!("a drawer of {width} x {height}: {e}"))?;
            self.drawers.insert((width, height), d);
        }
        Ok(self.drawers.get_mut(&(width, height)).expect("just opened"))
    }

    fn wanted(&self, name: &str) -> bool {
        self.o.only.is_empty() || self.o.only.iter().any(|p| name.starts_with(p.as_str()))
    }

    fn step(&self, name: &str) -> bool {
        self.o.steps.contains(name)
            && (self.diag_error.is_none() || !matches!(name, "ladder" | "wg" | "peel" | "peel64"))
    }

    fn past_deadline(&self) -> bool {
        self.o.deadline.is_some_and(|d| now_unix() >= d)
    }

    /// One case drawn, written and compared; a failure that is not a refusal is written as its
    /// error and the run goes on.
    fn case(&mut self, case: Case) -> Result<(), String> {
        if !self.wanted(&case.name) {
            return Ok(());
        }
        if self.past_deadline() {
            eprintln!("case {}: not drawn (the deadline)", case.name);
            self.skipped.push(case.name);
            return Ok(());
        }
        let started = Instant::now();
        let name = case.name.clone();
        match self.case_inner(&case) {
            Ok((mut record, sides)) => {
                record["case_wall_s"] = json!(secs(started.elapsed()));
                if let Some(broken) = record["bounds_broken"].as_array() {
                    for b in broken {
                        let what = b.as_str().unwrap_or_default();
                        eprintln!("case {name}: BOUND: {what}");
                        self.failures.push(format!("{name}: {what}"));
                    }
                }
                self.finish(&name, record, &sides)
            }
            Err(e) => {
                eprintln!("case {name}: FAILED: {e}");
                self.failures.push(format!("{name}: {e}"));
                let record = json!({"run": self.id, "name": name, "group": case.group,
                                    "size": [case.width, case.height], "error": e,
                                    "case_wall_s": secs(started.elapsed())});
                write_json(&self.o.out.join(format!("{name}.json")), &record)
            }
        }
    }

    fn case_inner(&mut self, case: &Case) -> Result<(Value, Vec<String>), String> {
        let (w, h) = (case.width, case.height);
        let dir = self.o.out.clone();
        let file = |suffix: &str| dir.join(format!("{}.{suffix}", case.name));
        eprintln!("case {} ({w} x {h})", case.name);
        let mut record = json!({"run": self.id, "name": case.name, "group": case.group,
                                "size": [w, h], "threads": self.o.threads});
        let mut sides: Vec<String> = Vec::new();

        // The core: its prepared frame and its own draw of it.
        let t = Instant::now();
        let prepared = match case.stream.prepared(w, h) {
            Ok(p) => p,
            Err(e) => {
                if matches!(e, arachne_core::stream::DrawError::Unsupported(_)) {
                    record["core"] = json!({"refused": e.to_string()});
                    return Ok((record, sides));
                }
                return Err(format!("the core's preparation: {e}"));
            }
        };
        let prepare_wall = t.elapsed();
        let t = Instant::now();
        let rendered = prepared
            .rasterize(self.o.threads)
            .map_err(|e| format!("the core's draw: {e}"))?;
        let rasterize = t.elapsed();
        let mut data = prepared.export();
        let preparation = prepared.preparation();
        drop(prepared);
        record["layers"] = layer_rows(&data);
        if let Some(keep) = &self.o.layers {
            data = with_layers(&data, keep, false);
            record["kept_layers"] = json!(keep);
        }
        let whole = self.o.layers.is_none() && self.o.scissor.is_none();
        record["core"] = json!({
            "preparation_s": secs(preparation), "prepare_wall_s": secs(prepare_wall),
            "rasterize_s": secs(rasterize), "whole_s": secs(preparation + rasterize),
            "rows": {"triangles": data.triangles.len(), "layers": data.layers.len(),
                     "blocks": data.blocks.len()},
        });
        let families: Vec<(&str, u32)> = [("peel", 0u32), ("peel64", diag::OWN)]
            .into_iter()
            .filter(|(family, _)| case.peel && self.step(family))
            .collect();
        let peel = !families.is_empty();

        let reps = self.o.reps;
        let arms = self.o.arms.clone();
        let keeps = self.o.peel.clone();
        let software = self.o.software;
        let (split, ladder, wg, baseline_step) = (
            case.split && self.step("split"),
            case.ladder && self.step("ladder"),
            case.wg && self.step("wg"),
            case.baseline && self.step("baseline"),
        );
        let iterations = split && self.step("iterations");
        let bounds = self.step("bounds");
        let gradient_cuts: Vec<usize> = (0..diag::GRADIENT_CUTS.len())
            .filter(|c| split && self.step(&format!("gradient-c{c}")))
            .collect();
        let dump_layers = self.o.dump_layers.clone();
        let probes: Vec<(&str, diag::Probe)> = [
            ("empty_fragment", "empty-fragment", diag::Probe::EmptyFragment),
            ("discard_first", "discard-first", diag::Probe::DiscardFirst),
        ]
        .into_iter()
        .filter(|(_, step, _)| split && self.step(step))
        .map(|(key, _, probe)| (key, probe))
        .collect();
        let tuning = split_tuning(&self.o);
        let plain = Tuning {
            split_passes: true,
            ..Default::default()
        };
        let per_layer = self.o.per_layer;
        let kept = self.o.layers.clone();
        let scissor = self.o.scissor;
        // An official frame's draws on a software adapter take minutes: one lap of each.
        let reps = if case.group == "official" { 1 } else { reps };
        let drawer = self.drawer(w, h)?;
        drawer.set_diag(None);
        drawer.tune(Tuning::default());
        drawer.set_arm(Arm::Exact);
        drawer.set_scissor(scissor);

        // The drawer's own frame, its first draw on this drawer untimed by the laps.
        let t = Instant::now();
        let s0 = match drawer.draw_data(&data) {
            Ok(d) => d,
            Err(e) => {
                let key = if refused_by_drawer(&e) { "refused" } else { "error" };
                record["drawer"] = json!({"wall_s": secs(t.elapsed())});
                record["drawer"][key] = json!(e.to_string());
                if key == "error" {
                    return Err(format!("the drawer: {e}"));
                }
                return Ok((record, sides));
            }
        };
        record["drawer"] = json!({"first_s": secs(t.elapsed()), "stats": stats_json(&s0.stats)});
        record["equality"] = if whole {
            equality(&s0.rgba, &rendered.rgba)
        } else {
            json!({"equals_core": null, "why": "a part of the frame drawn (--layers or --scissor)"})
        };
        // The core's leaves only once the drawer has drawn the frame (as the measurement reads
        // them): a frame the drawer refuses, a pixel past its bound, can hold more leaves than
        // the runner's memory.
        if peel {
            write_bytes(&file("core.rgba"), &rendered.rgba)?;
            let (objects, groups) = held(&case.stream);
            let mut bytes = Vec::with_capacity(objects.len() * 4);
            for o in &objects {
                bytes.extend_from_slice(&o.to_le_bytes());
            }
            write_bytes(&file("held"), &bytes)?;
            record["objects"] = json!(objects.len());
            record["groups"] = json!(groups.iter().map(|(o, p)| json!([o, p])).collect::<Vec<_>>());
            let t = Instant::now();
            let leaves = core_leaves(&case.stream, w, h)?;
            record["core"]["leaves_s"] = json!(secs(t.elapsed()));
            write_leaves(&file("core.leaves"), &leaves)?;
            write_bytes(&file("drawer.rgba"), &s0.rgba)?;
            sides.push("drawer".into());
        }
        let core_rgba = (whole && gradient_cuts.iter().any(|c| WHOLE_CUTS.contains(c)))
            .then(|| rendered.rgba.clone());
        drop(rendered);
        if !dump_layers.is_empty() {
            record["dump"] = json!(
                dump_layers
                    .iter()
                    .map(|&n| {
                        let drawn = kept.as_ref().map_or(Some(n), |keep| {
                            keep.iter().position(|&k| k == n)
                        });
                        match drawn {
                            None => json!({"layer": n, "error": "not among the layers drawn"}),
                            Some(at) => match drawer.dump_layer(&data, at) {
                                Ok(d) => dump_json(&d, n),
                                Err(e) => json!({"layer": n, "error": e.to_string()}),
                            },
                        }
                    })
                    .collect::<Vec<_>>()
            );
            record["dump_policy"] = json!(diag::BOUNDS_POLICY);
        }

        if split {
            let mut out = serde_json::Map::new();
            for &arm in &arms {
                drawer.set_arm(arm);
                let mut entry = json!({});
                let mut arm_frame = None;
                if !matches!(arm, Arm::Exact) {
                    let (s, first) = timed_draw(drawer, &data, "the first draw")?;
                    entry["first_s"] = json!(s);
                    arm_frame = Some(first.rgba);
                }
                let mut whole_laps = Vec::new();
                for _ in 0..reps {
                    whole_laps.push(timed_draw(drawer, &data, "a timed lap")?.0);
                }
                entry["plain_s"] = json!(whole_laps);
                entry["split"] = json!(split_laps(drawer, &data, reps, tuning)?);
                for &(key, probe) in &probes {
                    entry[key] = match probe_laps(drawer, &data, reps, tuning, probe) {
                        Ok(laps) => laps,
                        Err(e) => json!({"error": e}),
                    };
                }
                for &cut in &gradient_cuts {
                    let own = arm_frame.as_deref().unwrap_or(s0.rgba.as_slice());
                    let compared = WHOLE_CUTS.contains(&cut).then_some(own);
                    let core = compared.and(core_rgba.as_deref());
                    entry[format!("gradient_c{cut}")] =
                        gradient_laps(drawer, &data, reps, tuning, cut, compared, core);
                }
                if iterations {
                    let own = arm_frame.as_deref().unwrap_or(s0.rgba.as_slice());
                    entry["iterations"] =
                        iteration_draw(drawer, &data, own, tuning, kept.as_deref())?;
                }
                out.insert(arm_name(arm).to_string(), entry);
            }
            drawer.set_arm(Arm::Exact);
            record["split"] = Value::Object(out);
        }

        if per_layer && !data.layers.is_empty() {
            let trace = std::env::var_os("DIAG_TRACE").is_some();
            let mut sweep = Vec::new();
            for &arm in &arms {
                drawer.set_arm(arm);
                for k in 0..data.layers.len() {
                    let layer = kept.as_ref().map_or(k, |keep| keep[k]);
                    if trace {
                        eprintln!("  layer {layer} alone ({}) ...", arm_name(arm));
                    }
                    let one = with_layers(&data, &[k], true);
                    let laps = match split_laps(drawer, &one, 1, plain) {
                        Ok(laps) => json!(laps),
                        Err(e) => json!({"error": e}),
                    };
                    sweep.push(json!({"arm": arm_name(arm), "layer": layer, "split": laps}));
                }
            }
            drawer.set_arm(Arm::Exact);
            record["per_layer"] = json!(sweep);
        }

        if ladder {
            let mut out = serde_json::Map::new();
            for (code, label) in LADDER {
                drawer.set_diag(Some((code, 0)));
                let (first_s, first) = timed_draw(drawer, &data, label)?;
                let mut entry = json!({"code": code, "first_s": first_s});
                if code == diag::FULL {
                    entry["equals_drawer"] =
                        json!(first.rgba == s0.rgba && first.resolves == s0.resolves);
                }
                entry["split"] = json!(split_laps(drawer, &data, reps, plain)?);
                out.insert(label.to_string(), entry);
            }
            drawer.set_diag(None);
            record["ladder"] = Value::Object(out);
        }

        if wg {
            drawer.set_diag(Some((diag::WORKGROUP, 0)));
            let (first_s, first) = timed_draw(drawer, &data, "the workgroup resolve")?;
            let colours = first
                .stats
                .diag_out
                .as_ref()
                .ok_or("the workgroup resolve wrote no colours")?;
            let (mut compared, mut mismatched, mut first_apart) = (0u64, 0u64, Value::Null);
            for p in 0..(w * h) as usize {
                if s0.resolves[p] == 0 {
                    continue;
                }
                compared += 1;
                let ours = u32::from_le_bytes(s0.rgba[4 * p..4 * p + 4].try_into().expect("4"));
                if colours[p] != ours {
                    if mismatched == 0 {
                        first_apart = json!({"x": p as u32 % w, "y": p as u32 / w,
                                             "drawer": ours, "workgroup": colours[p]});
                    }
                    mismatched += 1;
                }
            }
            let laps = split_laps(drawer, &data, reps, plain)?;
            drawer.set_diag(None);
            record["workgroup"] = json!({"first_s": first_s, "compared": compared,
                                         "mismatched": mismatched, "first_apart": first_apart,
                                         "split": laps});
        }

        if peel {
            let mut out = serde_json::Map::new();
            // Each K ordered by the planes read in 32 bits (`peel-K`), then by the core's own
            // 64-bit depths (`peel64-K`), of the steps this run draws.
            for (family, flag) in families {
                for &keep in &keeps {
                    drawer.set_diag(Some((diag::PEEL, keep | flag)));
                    let side = if keep == 0 {
                        format!("{family}-all")
                    } else {
                        format!("{family}-{keep}")
                    };
                    let (first_s, d) = timed_draw(drawer, &data, &side)?;
                    write_bytes(&file(&format!("{side}.rgba")), &d.rgba)?;
                    let mut entry = json!({"keep": keep, "first_s": first_s});
                    if case.split {
                        entry["split"] = json!(split_laps(drawer, &data, 1, plain)?);
                    }
                    out.insert(side.clone(), entry);
                    sides.push(side);
                }
            }
            drawer.set_diag(None);
            record["peel"] = Value::Object(out);
        }

        if baseline_step {
            record["baseline"] = match baseline::measure(&data, software, reps) {
                Ok(r) => baseline_json(&r),
                Err(e) => return Err(format!("the baseline: {e}")),
            };
        }
        if bounds {
            let (out, broken) = bounds_replay(drawer, &data, &arms, kept.as_deref())?;
            record["bounds"] = out;
            record["bounds_broken"] = json!(broken);
        }
        record["sides"] = json!(sides);
        Ok((record, sides))
    }

    /// Writes the case's record, runs its comparison, deletes its frames and leaves.
    fn finish(&mut self, name: &str, mut record: Value, sides: &[String]) -> Result<(), String> {
        let dir = self.o.out.clone();
        let path = dir.join(format!("{name}.json"));
        write_json(&path, &record)?;
        if !sides.is_empty()
            && let Some(command) = &self.o.compare
        {
            let t = Instant::now();
            let status = Command::new("sh")
                .arg("-c")
                .arg(format!("{command} {} {name}", dir.display()))
                .status()
                .map_err(|e| format!("{name}: the comparison could not start: {e}"))?;
            eprintln!("case {name}: compared in {:.1}s ({status})", secs(t.elapsed()));
            let compared: Option<Value> =
                fs::read_to_string(dir.join(format!("{name}.compare.json")))
                    .ok()
                    .and_then(|t| serde_json::from_str(&t).ok());
            let ours = compared.as_ref().is_some_and(|c| c["run"] == json!(self.id));
            record["compare_exit"] = json!(status.code());
            write_json(&path, &record)?;
            if !status.success() || !ours {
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
                let Some(rest) = file.strip_prefix(name).and_then(|r| r.strip_prefix('.')) else {
                    continue;
                };
                if rest.ends_with(".rgba") || rest.ends_with(".leaves") || rest == "held" {
                    fs::remove_file(entry.path()).map_err(|e| e.to_string())?;
                }
            }
        }
        self.written.push(name.to_string());
        Ok(())
    }

    /// An official frame's per-pixel fragment counts (`counts`), written as `<name>.json`.
    fn counts(&mut self, name: &str, frame: usize, stream: &Stream) -> Result<(), String> {
        if !self.wanted(name) {
            return Ok(());
        }
        if self.past_deadline() {
            self.skipped.push(name.to_string());
            return Ok(());
        }
        eprintln!("counts {name}");
        let (w, h) = self.o.size;
        let started = Instant::now();
        let result = (|| -> Result<Value, String> {
            let prepared = stream
                .prepared(w, h)
                .map_err(|e| format!("the core's preparation: {e}"))?;
            let data = prepared.export();
            drop(prepared);
            let drawer = self.drawer(w, h)?;
            drawer.set_diag(None);
            drawer.set_arm(Arm::Exact);
            let t = Instant::now();
            let counts = drawer
                .pixel_counts(&data)
                .map_err(|e| format!("the drawer's count: {e}"))?;
            let count_s = secs(t.elapsed());
            let t = Instant::now();
            let mut report = depth_report(&data, &counts, w);
            report["count_s"] = json!(count_s);
            report["composition_s"] = json!(secs(t.elapsed()));
            Ok(report)
        })();
        let mut record = json!({"run": self.id, "name": name, "group": "counts", "frame": frame,
                                "size": [w, h]});
        match result {
            Ok(report) => record["counts"] = report,
            Err(e) => {
                eprintln!("counts {name}: FAILED: {e}");
                self.failures.push(format!("{name}: {e}"));
                record["error"] = json!(e);
            }
        }
        record["case_wall_s"] = json!(secs(started.elapsed()));
        write_json(&self.o.out.join(format!("{name}.json")), &record)?;
        self.written.push(name.to_string());
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// The deep pixels' composition

/// A triangle's area inside pixel `(x, y)`, in square pixels: its corners (1/256 pixel) clipped to
/// the pixel's square.
fn area_in_pixel(corners: &[[i64; 2]; 3], x: u32, y: u32) -> f64 {
    let mut poly: Vec<[f64; 2]> = corners
        .iter()
        .map(|c| [c[0] as f64 / 256.0, c[1] as f64 / 256.0])
        .collect();
    let (x0, y0) = (f64::from(x), f64::from(y));
    // Each side of the square: inside where `sign * (p[axis] - bound) >= 0`.
    let sides = [(0, x0, 1.0), (0, x0 + 1.0, -1.0), (1, y0, 1.0), (1, y0 + 1.0, -1.0)];
    for (axis, bound, sign) in sides {
        let side = |p: [f64; 2]| sign * (p[axis] - bound);
        let mut next = Vec::with_capacity(poly.len() + 2);
        for i in 0..poly.len() {
            let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
            let (sa, sb) = (side(a), side(b));
            if sa >= 0.0 {
                next.push(a);
            }
            if (sa >= 0.0) != (sb >= 0.0) {
                let t = sa / (sa - sb);
                next.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
            }
        }
        poly = next;
        if poly.len() < 3 {
            return 0.0;
        }
    }
    let mut twice = 0.0;
    for i in 0..poly.len() {
        let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
        twice += a[0] * b[1] - b[0] * a[1];
    }
    (twice / 2.0).abs()
}

/// The order points of pixel `(x, y)` a triangle covers, by its edge functions as the core reads
/// them (each point at `(offset + 1/2) / 16` of a pixel from its centre).
fn points_covered(t: &TriangleRow, x: u32, y: u32) -> u32 {
    let mut n = 0;
    for o in SAMPLE_OFFSETS {
        let px = i128::from(x) * 256 + 128 + i128::from(o[0]) * 16 + 8;
        let py = i128::from(y) * 256 + 128 + i128::from(o[1]) * 16 + 8;
        if t.edges.iter().all(|e| {
            i128::from(e[0]) * py + i128::from(e[1]) * px + i128::from(e[2]) + i128::from(e[3])
                >= 0
        }) {
            n += 1;
        }
    }
    n
}

/// Whether corner `c` (1/256 pixel) lies in pixel `(x, y)`'s closed square.
fn corner_in(c: [i64; 2], x: u32, y: u32) -> bool {
    let (x0, y0) = (i64::from(x) * 256, i64::from(y) * 256);
    (x0..=x0 + 256).contains(&c[0]) && (y0..=y0 + 256).contains(&c[1])
}

/// What reaches one deep pixel: of the mesh triangles whose area inside it is not zero, how many,
/// of how many surfaces and draw orders, how many share its most shared corner inside it, how
/// many are slivers there (under 0.05 of the pixel), and a class read from those.
fn pixel_composition(data: &PreparedData, rows: &[usize], x: u32, y: u32, count: u64) -> Value {
    let mut surfaces = HashSet::new();
    let mut orders = HashSet::new();
    let mut corners: HashMap<[i64; 2], u32> = HashMap::new();
    let (mut opaque, mut slivers, mut covering, mut with_corner) = (0u32, 0u32, 0u32, 0u32);
    let mut areas = Vec::new();
    for &r in rows {
        let t = &data.triangles[r];
        surfaces.insert(t.surface);
        orders.insert(t.order);
        opaque += u32::from(t.opaque);
        let a = area_in_pixel(&t.corners, x, y);
        areas.push(a);
        if a < 0.05 {
            slivers += 1;
        }
        if points_covered(t, x, y) > 0 {
            covering += 1;
        }
        let mut any = false;
        for &c in &t.corners {
            if corner_in(c, x, y) {
                *corners.entry(c).or_default() += 1;
                any = true;
            }
        }
        with_corner += u32::from(any);
    }
    let (hub_at, hub) = corners
        .iter()
        .max_by_key(|(c, n)| (**n, std::cmp::Reverse(**c)))
        .map(|(c, n)| (Some(*c), *n))
        .unwrap_or((None, 0));
    areas.sort_by(f64::total_cmp);
    let n = rows.len() as u32;
    // Read in this order: most of its triangles meet at one corner inside it (a pole, a fan, a
    // seam's vertex); each surface reaching it brings few triangles (overlapping objects, layers
    // of surfaces); most of its triangles cover a sliver of it (silhouettes, thin triangles).
    let class = if n == 0 {
        "no triangle"
    } else if hub >= 8 && 2 * hub >= n {
        "shared corner"
    } else if 4 * surfaces.len() as u32 >= n {
        "overlapping surfaces"
    } else if 2 * slivers >= n {
        "slivers"
    } else {
        "mixed"
    };
    let per_surface = f64::from(n) / surfaces.len().max(1) as f64;
    json!({
        "x": x, "y": y, "count": count, "triangles": n, "covering_order_points": covering,
        "other_fragments": count as i64 - i64::from(n),
        "surfaces": surfaces.len(), "orders": orders.len(), "opaque": opaque,
        "triangles_per_surface": per_surface,
        "hub": hub, "hub_at_px": hub_at.map(|c| [c[0] as f64 / 256.0, c[1] as f64 / 256.0]),
        "with_corner_inside": with_corner, "slivers": slivers,
        "median_area": areas.get(areas.len() / 2).copied(),
        "class": class,
    })
}

/// The frame's depth histogram, its deepest pixels, and the composition of its deep pixels (at
/// least [`DEEP_FLOOR`] fragments, the [`DEEP_READ`] deepest), from the drawer's counts.
fn depth_report(data: &PreparedData, counts: &[u64], w: u32) -> Value {
    const BOUNDS: [u64; 12] = [0, 1, 2, 4, 8, 16, 32, 64, 116, 128, 256, 512];
    let mut buckets = vec![0u64; BOUNDS.len() + 1];
    for &c in counts {
        let k = BOUNDS.iter().position(|&b| c <= b).unwrap_or(BOUNDS.len());
        buckets[k] += 1;
    }
    let histogram: Vec<Value> = buckets
        .iter()
        .enumerate()
        .map(|(k, &n)| {
            let label = match k {
                0 => "0".to_string(),
                k if k == BOUNDS.len() => format!(">{}", BOUNDS[k - 1]),
                k if BOUNDS[k - 1] + 1 == BOUNDS[k] => BOUNDS[k].to_string(),
                k => format!("{}-{}", BOUNDS[k - 1] + 1, BOUNDS[k]),
            };
            json!([label, n])
        })
        .collect();
    let mut deep: Vec<(u64, u32, u32)> = counts
        .iter()
        .enumerate()
        .filter(|(_, c)| **c >= DEEP_FLOOR)
        .map(|(p, c)| (*c, p as u32 % w, p as u32 / w))
        .collect();
    let deep_pixels = deep.len();
    deep.sort_by(|a, b| b.0.cmp(&a.0).then((a.2, a.1).cmp(&(b.2, b.1))));
    deep.truncate(DEEP_READ);
    // The mesh triangles whose area inside each deep pixel is not zero.
    let index: BTreeMap<(u32, u32), usize> = deep
        .iter()
        .enumerate()
        .map(|(k, &(_, x, y))| ((y, x), k))
        .collect();
    let mut reach: Vec<Vec<usize>> = vec![Vec::new(); deep.len()];
    for (r, t) in data.triangles.iter().enumerate() {
        let [x0, y0, x1, y1] = t.bbox;
        if x0 >= x1 {
            continue;
        }
        for y in y0..y1 {
            for (&(_, x), &k) in index.range((y, x0)..(y, x1)) {
                if area_in_pixel(&t.corners, x, y) > 0.0 {
                    reach[k].push(r);
                }
            }
        }
    }
    let pixels: Vec<Value> = deep
        .iter()
        .enumerate()
        .map(|(k, &(c, x, y))| pixel_composition(data, &reach[k], x, y, c))
        .collect();
    let mut classes: BTreeMap<String, u64> = BTreeMap::new();
    for p in &pixels {
        *classes
            .entry(p["class"].as_str().unwrap_or("").to_string())
            .or_default() += 1;
    }
    // Each reading's median over the deep pixels read.
    let median_of = |key: &str| -> Option<f64> {
        let mut v: Vec<f64> = pixels.iter().filter_map(|p| p[key].as_f64()).collect();
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied()
    };
    let medians: serde_json::Map<String, Value> = [
        "count",
        "triangles",
        "covering_order_points",
        "surfaces",
        "triangles_per_surface",
        "opaque",
        "hub",
        "with_corner_inside",
        "slivers",
        "median_area",
    ]
    .iter()
    .map(|k| (k.to_string(), json!(median_of(k))))
    .collect();
    // The deepest pixel, triangle by triangle.
    let deepest = deep.first().map(|&(c, x, y)| {
        let rows: Vec<Value> = reach[0]
            .iter()
            .map(|&r| {
                let t = &data.triangles[r];
                let alpha = if t.colour == 0 {
                    f64::from(t.flat[3]) / 255.0
                } else {
                    t.alpha
                };
                json!({
                    "row": r, "order": t.order, "sub": t.sub, "surface": t.surface,
                    "opaque": t.opaque, "alpha": alpha,
                    "area": area_in_pixel(&t.corners, x, y),
                    "whole_area": triangle_area(&t.corners),
                    "order_points": points_covered(t, x, y),
                    "corners_inside": t.corners.iter().filter(|&&c| corner_in(c, x, y)).count(),
                })
            })
            .collect();
        json!({"x": x, "y": y, "count": c, "triangles": rows})
    });
    let surfaces: HashSet<u32> = data.triangles.iter().map(|t| t.surface).collect();
    json!({
        "pixels": counts.len(),
        "fragments": counts.iter().sum::<u64>(),
        "triangles": data.triangles.len(), "layers": data.layers.len(),
        "blocks": data.blocks.len(), "surfaces": surfaces.len(),
        "histogram": histogram,
        "at_least_64": deep_pixels,
        "past_116": counts.iter().filter(|&&c| c > 116).count(),
        "at_least_118": counts.iter().filter(|&&c| c >= 118).count(),
        "read": pixels.len(),
        "classes": classes,
        "medians": medians,
        "deepest_pixels": pixels.iter().take(20).cloned().collect::<Vec<_>>(),
        "deepest": deepest,
    })
}

/// A triangle's whole area in square pixels.
fn triangle_area(c: &[[i64; 2]; 3]) -> f64 {
    let f = |k: usize| [c[k][0] as f64 / 256.0, c[k][1] as f64 / 256.0];
    let (a, b, d) = (f(0), f(1), f(2));
    ((b[0] - a[0]) * (d[1] - a[1]) - (d[0] - a[0]) * (b[1] - a[1])).abs() / 2.0
}

// ---------------------------------------------------------------------------------------------
// The cases

fn kit_stream(probe: &probes::Probe, frame: usize) -> Result<Stream, String> {
    let mut stream = Stream::new();
    for (k, delta) in probe.deltas.iter().enumerate().take(frame + 1) {
        stream
            .apply(delta)
            .map_err(|e| format!("{}: frame {k}: {e}", probe.name))?;
    }
    Ok(stream)
}

fn case(
    name: String,
    group: &'static str,
    stream: Stream,
    (width, height): (u32, u32),
    every: bool,
    baseline: bool,
) -> Case {
    Case {
        name,
        group,
        stream,
        width,
        height,
        split: every,
        ladder: every,
        wg: every,
        peel: true,
        baseline,
    }
}

fn warm_command(args: &[String]) -> Result<(), String> {
    let o = warm_options(args)?;
    if fs::read_dir(&o.out).is_ok_and(|mut d| d.next().is_some()) {
        return Err(format!(
            "{}: not empty; a run writes into a directory of its own",
            o.out.display()
        ));
    }
    fs::create_dir_all(&o.out).map_err(|e| format!("{}: {e}", o.out.display()))?;
    let built_at = env!("ARACHNE_GPU_BUILT_AT");
    let id = format!(
        "{}-{}-{}",
        &built_at[..12.min(built_at.len())],
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos())
    );
    let mut warm = Warm {
        o,
        drawers: HashMap::new(),
        id: id.clone(),
        written: Vec::new(),
        skipped: Vec::new(),
        failures: Vec::new(),
        diag_error: None,
    };
    let started = Instant::now();
    // The pin before anything is drawn: the device a first drawer opens (the drawer's pipelines
    // are made here, once for the process).
    let t = Instant::now();
    let first = warm.drawer(BOUND_TILE, BOUND_TILE)?;
    let opened = t.elapsed();
    let pin = first.pin();
    let timestamps = first.timestamps();
    let software = first.software();
    let report = first.report().to_string();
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
    println!("TIMESTAMPS: {timestamps}");
    println!("DEVICE:\n{report}");
    println!("pipelines made in {:.1}s", secs(opened));
    if let Some(want) = &warm.o.expect_revision
        && want != built_at
    {
        return Err(format!("built at {built_at}, the sitting asked for {want}: refusing"));
    }
    if let Some(want) = &warm.o.expect_pin {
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
    if let Some(want) = &warm.o.expect_affinity
        && affinity.as_deref() != Some(want.as_str())
    {
        return Err(format!(
            "running on CPUs {}, the sitting asked for {want}: refusing",
            affinity.as_deref().unwrap_or("unknown")
        ));
    }
    let _ = std::io::stdout().flush();
    // The diagnosis's module, validated as wgpu validates it before any of its pipelines is made:
    // a module wgpu would refuse takes its steps out of the run and fails it, by name.
    if let Some(v) = diag::variants().into_iter().find(|v| v.name == "diag")
        && let Err(e) = validated(&v.source)
    {
        eprintln!("the diagnosis's module does not validate: {e}");
        warm.failures.push(format!("the diagnosis's module: {e}"));
        warm.diag_error = Some(e);
    }
    write_json(
        &warm.o.out.join("device.json"),
        &json!({
            "run": id,
            "pin": {"adapter": pin.adapter, "backend": pin.backend, "driver": pin.driver,
                    "wgpu": pin.wgpu},
            "pin_admitted": warm.o.expect_pin.is_some(),
            "built_at": built_at, "affinity": affinity, "software": software,
            "timestamps": timestamps, "device": report, "pipelines_s": secs(opened),
            "loop_bound": LOOP_BOUND, "reps": warm.o.reps, "peel": warm.o.peel,
            "steps": warm.o.steps.iter().collect::<Vec<_>>(),
            "diag_error": warm.diag_error,
        }),
    )?;

    let groups = warm.o.groups.clone();
    // b: the kit's orbit at frame 0, every step.
    if groups.contains("b") {
        let orbit = probes::all()
            .into_iter()
            .find(|p| p.name == "orbit")
            .ok_or("the kit has no orbit")?;
        let stream = kit_stream(&orbit, 0)?;
        for at in warm.o.kit_sizes.clone() {
            let (w, h) = at.unwrap_or((orbit.width, orbit.height));
            let name = match at {
                None => "kit-orbit-0".to_string(),
                Some(_) => format!("kit-orbit-0-{w}x{h}"),
            };
            let s = resized(&stream, w, h)?;
            warm.case(case(name, "b", s, (w, h), true, true))?;
        }
    }
    // deep: the loop bound's tiles and lone pixels.
    if groups.contains("deep") {
        let tile = (BOUND_TILE, BOUND_TILE);
        let mut deep = vec![(
            "tile-ordinary".to_string(),
            deep_pixel(ORDINARY_DEPTH, 0, Deep::Apart)?,
        )];
        for &d in &warm.o.depths.clone() {
            deep.push((format!("pixel-alone-{d}"), deep_pixel(0, d, Deep::Apart)?));
        }
        let n = LOOP_BOUND;
        deep.push((
            format!("tile-deep-fan-{n}"),
            deep_pixel(ORDINARY_DEPTH, n - ORDINARY_DEPTH, Deep::Fan)?,
        ));
        deep.push((format!("pixel-alone-weak-{n}"), deep_pixel(0, n, Deep::Weak)?));
        for (name, stream) in deep {
            warm.case(case(name, "deep", stream, tile, true, false))?;
        }
    }
    // official: each stream's counts at its frames, and its peel frame drawn.
    if groups.contains("official") {
        for (name, file) in warm.o.official.clone() {
            let deltas = wire::read_file(&file).map_err(|e| format!("{}: {e}", file.display()))?;
            let mut frames = warm.o.frames.clone();
            frames.push(warm.o.peel_frame);
            frames.sort_unstable();
            frames.dedup();
            let (w, h) = warm.o.size;
            let mut stream = Stream::new();
            let mut next = 0;
            for frame in frames {
                if frame >= deltas.len() {
                    return Err(format!("{name}: frame {frame} past its {} frames", deltas.len()));
                }
                while next <= frame {
                    stream
                        .apply(&deltas[next])
                        .map_err(|e| format!("{name}: frame {next}: {e}"))?;
                    next += 1;
                }
                let at = resized(&stream, w, h)?;
                if warm.o.frames.contains(&frame) && warm.o.steps.contains("counts") {
                    warm.counts(&format!("counts-{name}-{frame}-{w}x{h}"), frame, &at)?;
                }
                if frame == warm.o.peel_frame {
                    let mut c = case(
                        format!("official-{name}-{frame}-{w}x{h}"),
                        "official",
                        at,
                        (w, h),
                        false,
                        true,
                    );
                    c.split = true;
                    warm.case(c)?;
                }
            }
        }
    }
    // kit: every other kit frame at its own size, peeled.
    if groups.contains("kit") {
        for probe in probes::all() {
            for frame in 0..probe.deltas.len() {
                if probe.name == "orbit" && frame == 0 {
                    continue;
                }
                let stream = kit_stream(&probe, frame)?;
                let at = (probe.width, probe.height);
                let s = resized(&stream, at.0, at.1)?;
                warm.case(case(format!("kit-{}-{frame}", probe.name), "kit", s, at, false, false))?;
            }
        }
    }
    // stress: the stress streams, peeled.
    if groups.contains("stress") {
        for (name, w, h, stream) in stress()? {
            warm.case(case(format!("stress-{name}"), "stress", stream, (w, h), false, false))?;
        }
    }
    // piles: the same path layers at 854x480 in piles of each depth, their passes alone: squares
    // (light) in piles of 1, 6, 14 and 27, then combs of 5 teeth (heavy) in piles of 1 and 27.
    if groups.contains("piles") {
        let at = (854, 480);
        let piled = [(1, 0), (6, 0), (14, 0), (PILE_LAYERS, 0), (1, 5), (PILE_LAYERS, 5)];
        for (pile, teeth) in piled {
            let kind = if teeth == 0 { "" } else { "heavy-" };
            let name = format!("piles-{kind}{PILE_LAYERS}x{pile}");
            let mut c = case(name, "piles", piles(pile, teeth, at.0, at.1)?, at, false, false);
            c.split = true;
            c.peel = false;
            warm.case(c)?;
        }
    }

    // thin: one thin layer of a linear gradient, its box two rows tall from an odd row (every
    // quad touching it holds pixels above and below it), at its own size.
    if groups.contains("thin") {
        let (w, h) = THIN_SIZE;
        let stream = measure::thin_gradient(w, h)?;
        let mut c = case("thin-gradient".into(), "thin", stream, (w, h), false, false);
        c.split = true;
        c.peel = false;
        warm.case(c)?;
    }

    write_json(
        &warm.o.out.join("run.json"),
        &json!({"run": id, "written": warm.written, "skipped": warm.skipped,
                "failures": warm.failures, "wall_s": secs(started.elapsed())}),
    )?;
    eprintln!(
        "{} written, {} not drawn (the deadline), {} failed",
        warm.written.len(),
        warm.skipped.len(),
        warm.failures.len()
    );
    if warm.failures.is_empty() {
        Ok(())
    } else {
        Err(format!("{} failed: {}", warm.failures.len(), warm.failures.join("; ")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHADER: &str = r#"
fn soft_add(a: u32, b: u32) -> u32 {
    return a + b;
}

fn sixteen(x: u32) -> u32 {
    var s = 0u;
    for (var k = 0u; k < 16u; k++) {
        s = soft_add(s, x);
    }
    return s;
}

@fragment
fn fs() -> @location(0) vec4<u32> {
    var t = 0u;
    for (var i = 0u; i < 512u; i++) {
        t += sixteen(i);
    }
    return vec4<u32>(t);
}
"#;

    #[test]
    fn the_shape_unrolls_constant_loops_of_at_most_its_bound_and_counts_soft_calls_through_them() {
        let (m, _) = validated(SHADER).expect("the test shader");
        let soft: HashSet<String> = ["soft_add".to_string()].into_iter().collect();
        let s = module_shape(&m, &soft);
        assert_eq!(s["loops"], json!(2));
        assert_eq!(s["const_loops"], json!(1), "the 512 loop is past the bound");
        assert_eq!(s["soft_functions"], json!(1));
        // `soft_add`'s size, as its own walk counts it.
        let (_, add) = m
            .functions
            .iter()
            .find(|(_, f)| f.name.as_deref() == Some("soft_add"))
            .expect("soft_add");
        let mut w = Walk::default();
        walk(&m, add, &add.body, 1, &mut w);
        // Inlined, one call of it; unrolled, sixteen.
        assert_eq!(s["soft_inlined"], json!(w.size));
        assert_eq!(s["soft_unrolled"], json!(16 * w.size));
        assert!(s["unrolled"].as_u64() > s["inlined"].as_u64());
    }

    #[test]
    fn a_for_loop_s_trip_is_read_from_its_lowered_condition() {
        fn loops(
            m: &naga::Module,
            f: &naga::Function,
            block: &naga::Block,
            out: &mut Vec<Option<u64>>,
        ) {
            for s in block.iter() {
                match s {
                    naga::Statement::Loop { body, .. } => {
                        out.push(trip(m, f, body));
                        loops(m, f, body, out);
                    }
                    naga::Statement::Block(b) => loops(m, f, b, out),
                    _ => {}
                }
            }
        }
        let (m, _) = validated(SHADER).expect("the test shader");
        let mut trips = Vec::new();
        for (_, f) in m.functions.iter() {
            loops(&m, f, &f.body, &mut trips);
        }
        for ep in &m.entry_points {
            loops(&m, &ep.function, &ep.function.body, &mut trips);
        }
        trips.sort();
        assert_eq!(trips, vec![Some(16), Some(512)]);
    }

    #[test]
    fn a_pixel_s_area_is_the_triangle_clipped_to_its_square() {
        let px = |x: f64, y: f64| [(x * 256.0) as i64, (y * 256.0) as i64];
        // A triangle over the whole pixel (2, 3) and well past it.
        let big = [px(-10.0, -10.0), px(30.0, -10.0), px(-10.0, 30.0)];
        assert!((area_in_pixel(&big, 2, 3) - 1.0).abs() < 1e-12);
        // Half the pixel: its diagonal.
        let half = [px(2.0, 3.0), px(3.0, 3.0), px(2.0, 4.0)];
        assert!((area_in_pixel(&half, 2, 3) - 0.5).abs() < 1e-12);
        // A neighbour's: none.
        assert_eq!(area_in_pixel(&half, 3, 3), 0.0);
        // A pole: a corner inside.
        assert!(corner_in(px(2.5, 3.5), 2, 3));
        assert!(!corner_in(px(3.5, 3.5), 2, 3));
        assert!((triangle_area(&half) - 0.5).abs() < 1e-12);
    }

    #[test]
    fn a_stream_s_frames_are_spread_over_it_first_and_last_among_them() {
        let f = measure::spread(667, 20);
        assert_eq!(f.len(), 20);
        assert_eq!((f[0], f[19]), (0, 666));
        assert!(f.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(measure::spread(10, 20), (0..10).collect::<Vec<_>>());
        assert_eq!(measure::spread(475, 1), vec![0]);
    }

    #[test]
    fn a_split_draw_s_passes_fall_into_their_steps() {
        for (name, step) in [
            ("upload (CPU: the tables packed, buffers made and written)", "upload"),
            ("work buffer zeroed", "zero"),
            ("count set-up (CPU: buffers, params, bind groups)", "count_setup"),
            ("count pass", "count_pass"),
            ("count read-back (copy, map, the CPU's wait)", "count_readback"),
            ("tiles and batches packed (CPU: the counts read, regions, batches)", "packing"),
            ("round 1 set-up (CPU: membership, instances, params, bind groups)", "round_setup"),
            ("round 1 batch 0: list pass", "list"),
            ("round 1 batch 0: resolve", "resolve"),
            ("round 1: batch counts read back", "batch_readback"),
            ("round 1: leaves read back", "leaves_readback"),
            ("frame read back (copy, map, the CPU's wait)", "frame_readback"),
        ] {
            assert_eq!(category(name), step, "{name}");
        }
    }

    #[test]
    fn the_probe_modules_validate_as_wgpu_validates_them() {
        for vertex in [true, false] {
            let c = diag::counted_lists(vertex);
            validated(&c.source).unwrap_or_else(|e| panic!("counted (vertex {vertex}): {e}"));
        }
        validated(&diag::discard_first_lists()).expect("discard-first");
        validated(&diag::empty_fragment_lists()).expect("empty fragment");
        for cut in 0..diag::GRADIENT_CUTS.len() {
            validated(&diag::gradient_cut_lists(cut))
                .unwrap_or_else(|e| panic!("gradient cut {cut}: {e}"));
        }
        for cut in WHOLE_CUTS {
            validated(&diag::bounds_lists(cut)).unwrap_or_else(|e| panic!("bounds {cut}: {e}"));
        }
    }

    #[test]
    fn a_gradient_cut_redirects_layer_colour_s_one_call_and_the_bound_guards_the_fifth() {
        for cut in 0..diag::GRADIENT_CUTS.len() {
            let source = diag::gradient_cut_lists(cut);
            assert_eq!(source.matches("gradient_cut(chunk[h + 4u]").count(), 1, "cut {cut}");
            assert_eq!(source.matches("gradient_colour(chunk[").count(), 0, "cut {cut}");
            assert_eq!(source.contains(diag::ROW_GUARD), cut == 5, "cut {cut}");
        }
    }

    #[test]
    fn every_read_of_the_chunk_becomes_a_checked_call_comments_and_other_names_kept() {
        let text = "let a = chunk[chunk[i] + 1u]; // chunk[x] [y\nb[chunk[j]] = xchunk[2];\n";
        assert_eq!(
            diag::chunk_reads_called(text),
            "let a = chunk_read(chunk_read(i) + 1u); // chunk[x] [y\nb[chunk_read(j)] = \
             xchunk[2];\n"
        );
        let source = diag::bounds_lists(5);
        let body = &source[..source.find("// The bounds replay (bench only)").expect("postlude")];
        assert!(!body.contains("chunk["), "a read left unchecked");
        assert_eq!(source.matches("bnd_row(row, rows);").count(), 1);
    }

    #[test]
    fn a_helper_s_pixels_are_those_outside_the_box_of_the_quads_that_touch_it() {
        // One column at x 1, rows 1 and 2: quads (0, 0) and (0, 2).
        let mut h = diag::halo([1, 1, 2, 3]);
        h.sort_unstable();
        assert_eq!(h, vec![[0, 0], [0, 1], [0, 2], [0, 3], [1, 0], [1, 3]]);
        // Even sides: no pixel outside the box.
        assert!(diag::halo([2, 4, 6, 8]).is_empty());
    }

    #[test]
    fn the_run_scan_s_comparisons_follow_its_reads_their_wrap_and_the_policy_past_the_chunk() {
        let mut words = vec![0u32; 12];
        words[0] = 5;
        words[6] = 9;
        // Reads 5, 9, then past the chunk: 0 (robust) or 20 (restricted to a last word of 20).
        assert_eq!(
            diag::scan_runs(&words, 0, 5, 0, (0, 30)),
            vec![[0, 4, 1], [5, 8, 2], [9, 30, 5]]
        );
        assert_eq!(
            diag::scan_runs(&words, 0, 5, 20, (0, 30)),
            vec![[0, 4, 1], [5, 8, 2], [9, 19, 3], [20, 30, 5]]
        );
        // From six words below the index's wrap: past the chunk first, then words 0 and 6.
        assert_eq!(
            diag::scan_runs(&words, u32::MAX - 5, 1 << 20, 0, (0, 30)),
            vec![[0, 4, 2], [5, 8, 3], [9, 30, 1 << 20]]
        );
        // A count of none: no comparison past it.
        assert_eq!(diag::scan_runs(&words, 0, 1, 0, (6, 7)), vec![[6, 7, 1]]);
    }

    /// The thin layer (`measure::thin_gradient`) replayed at its quads' pixels outside its box on
    /// the device the tests run on: the drawer's gradient path reads its row table past its rows
    /// there; behind the row's bound no pixel reads a word outside its layer's, in either arm.
    #[test]
    fn behind_the_row_s_bound_no_helper_pixel_of_a_thin_gradient_reads_outside_its_layer() {
        let (w, h) = THIN_SIZE;
        let stream = measure::thin_gradient(w, h).expect("the thin layer's stream");
        let data = stream.prepared(w, h).expect("the core's preparation").export();
        assert_eq!(data.layers.len(), 1, "one path layer");
        let l = &data.layers[0];
        let stops = &data.gradients[l.paint_index as usize].stops;
        let last = &data.gradient_stops[stops[1] as usize - 1];
        println!("thin layer: box {:?}, last stop {:?}", l.bbox, last.colour);
        assert_eq!(l.paint, 1, "a linear gradient");
        assert_eq!((l.bbox[1] % 2, l.bbox[3] - l.bbox[1]), (1, 2), "box {:?}", l.bbox);
        assert_eq!(last.colour[3], u16::MAX, "an opaque last stop");
        let mut drawer = Drawer::open_timed(true, w, h).expect("a drawer on the software door");
        let dump = drawer.dump_layer(&data, 0).expect("the dump");
        println!("thin layer: outside its rows {:?}", dump.outside);
        for arm in [Arm::Exact, Arm::Approximate] {
            drawer.set_arm(arm);
            let shipped = drawer.replay_bounds(&data, 4, None).expect("the drawer's path");
            let bounded = drawer.replay_bounds(&data, 5, None).expect("behind the bound");
            println!("thin layer ({}): drawer's path {:?}", arm_name(arm), shipped[0]);
            println!("thin layer ({}): behind the bound {:?}", arm_name(arm), bounded[0]);
            let halo = diag::halo(l.bbox).len() as u32;
            assert_eq!((shipped[0].pixels, bounded[0].pixels), (halo, halo));
            assert!(shipped[0].row_past > 0, "the rows above and below reach the row table");
            let b = &bounded[0];
            assert_eq!((b.row_past, b.stray, b.past_chunk), (0, 0, 0), "{b:?}");
        }
    }

    #[test]
    fn the_drawer_s_own_module_carries_no_probe() {
        assert!(diag::files_are_the_drawers());
        for probe in ["ctr", "_empty", "0xfffffffeu", "gradient_cut", "bnd_", "chunk_read"] {
            assert!(!arachne_gpu::drawer::diag::LIST_FILES
                .iter()
                .any(|(_, text)| text.contains(probe)), "{probe}");
        }
    }

    #[test]
    fn every_loop_header_is_a_site_named_by_its_file_and_line_its_lines_kept_in_place() {
        let c = diag::counted_lists(true);
        let loops = c.sites.len() - diag::BOUND_SITES.len();
        assert_eq!(loops, 57);
        assert_eq!(&c.sites[loops..], &diag::BOUND_SITES.map(String::from)[..]);
        for site in &c.sites[..loops] {
            let (file, line) = site.split_once(':').expect("file:line");
            let line: usize = line.parse().expect("a line");
            let text = diag::LIST_FILES
                .iter()
                .find(|(n, _)| *n == file)
                .expect("a list file")
                .1;
            let head = text.lines().nth(line - 1).expect("the line").trim_start();
            assert!(
                ["for", "loop", "while"].iter().any(|k| head.starts_with(k)),
                "{site}: {head}"
            );
        }
        // Each of the drawer's lines is its counted module's line of the same number, as it was
        // or with a hook added; the module's own declarations follow them.
        let own: Vec<&str> = arachne_gpu::drawer::diag::LIST_FILES
            .iter()
            .flat_map(|(_, text)| text.lines())
            .collect();
        let counted: Vec<&str> = c.source.lines().collect();
        assert!(counted.len() > own.len());
        let mut changed = 0;
        for (a, b) in own.iter().zip(&counted) {
            if a != b {
                changed += 1;
                assert!(b.contains("ctr_"), "{a} became {b}");
            }
        }
        // The 57 loops, 16 hooked lines of lists.wgsl and its three vertex returns.
        assert_eq!(changed, 57 + 16 + 3);
        let fragment = diag::counted_lists(false);
        assert_eq!(fragment.source.matches("ctr_vertex(KIND_").count(), 0);
        assert_eq!(c.source.matches("ctr_vertex(KIND_").count(), 3);
    }

    #[test]
    fn each_hook_meets_its_lines_as_often_as_it_expects() {
        let lists = diag::LIST_FILES
            .iter()
            .find(|(n, _)| *n == "lists.wgsl")
            .expect("lists.wgsl")
            .1;
        for (from, _, n) in diag::COUNTED_HOOKS {
            assert_eq!(lists.matches(from).count(), n, "{from}");
        }
        for (entry, from, _) in diag::VERTEX_HOOKS {
            assert_eq!(lists.matches(entry).count(), 1, "{entry}");
            assert!(lists.contains(from), "{from}");
        }
        let first = diag::discard_first_lists();
        assert_eq!(first.matches(diag::DISCARD_FIRST).count(), 3);
    }

    #[test]
    fn the_counted_words_lie_where_the_module_writes_them() {
        // The postlude writes these by their offsets: a reordering must move both.
        assert_eq!(diag::VERTEX_WORDS[3], "extent_item");
        assert_eq!(diag::VERTEX_WORDS[10], "quads");
        let at = |name: &str| diag::LAYER_PROBE.iter().position(|n| *n == name);
        assert_eq!(
            [
                "vertices", "row_max", "quads", "in_scope", "band_edges_max", "runs_max",
                "stops_max", "paint_kinds", "emitted", "partial"
            ]
            .map(at),
            [0, 8, 9, 10, 11, 12, 13, 14, 15, 16].map(Some)
        );
        let c = diag::counted_lists(true);
        let n = c.sites.len();
        let s = diag::SITE_WORDS;
        let mut words = vec![0u32; c.layers_at() + 3 * diag::LAYER_PROBE.len()];
        // Site 1: most 9 at (4, 5, item 6), its sum past 32 bits, 3 invocations.
        words[s..2 * s].copy_from_slice(&[9, 4, 5, 6, 7, 2, 3]);
        // The last bound.
        words[(n - 1) * s..n * s].copy_from_slice(&[2, 0, 0, 1, 2, 0, 1]);
        // The layers' fragments: 10 emitted, 4 of them partial.
        let k = c.kinds_at() + diag::KIND_WORDS.len();
        words[k..k + 2].copy_from_slice(&[10, 4]);
        // The blocks' vertex stage: 6 vertices, one quad.
        let v = c.vertex_at() + 2 * diag::VERTEX_WORDS.len();
        words[v] = 6;
        words[v + 10] = 1;
        // Layer 2's fragments in scope.
        words[c.layers_at() + 2 * diag::LAYER_PROBE.len() + 10] = 8;
        let p = diag::pass_counts(&c, "count pass", &words);
        assert_eq!(p.pass, "count pass");
        assert_eq!(p.sites.len(), 2);
        assert_eq!(p.sites[0].site, c.sites[1]);
        assert_eq!((p.sites[0].max, p.sites[0].at), (9, [4, 5, 6]));
        assert_eq!(p.sites[0].sum, 7 + (2u64 << 32));
        assert_eq!(p.sites[0].invocations, 3);
        assert_eq!(p.sites[1].site, diag::BOUND_SITES[3]);
        assert_eq!(p.fragments, [[0, 0], [10, 4], [0, 0]]);
        let vertex = p.vertex.expect("vertex counts");
        assert_eq!((vertex[2][0], vertex[2][10]), (6, 1));
        assert_eq!(vertex[0], [0; 11]);
        assert_eq!(p.layers.len(), 1);
        assert_eq!((p.layers[0].0, p.layers[0].1[10]), (2, 8));
        let json = counts_json(&p, Some(&[5, 6, 7]));
        assert_eq!(json["layers"][0]["layer"], json!(7));
        assert_eq!(json["layers"][0]["in_scope"], json!(8));
        assert_eq!(json["fragments"]["layers"], json!({"emitted": 10, "partial": 4}));
        assert_eq!(json["sites"][&c.sites[1]]["sum"], json!(7 + (2u64 << 32)));
        // A module without vertex counts reads none.
        let f = diag::counted_lists(false);
        assert!(diag::pass_counts(&f, "x", &words).vertex.is_none());
    }

    #[test]
    fn equality_reads_the_widest_gap_and_the_pixels_past_one() {
        let core = [10u8, 20, 30, 255, 0, 0, 0, 0];
        assert_eq!(
            equality(&core, &core),
            json!({"equals_core": true, "widest_gap": 0, "pixels_past_1": 0})
        );
        let ours = [11u8, 20, 30, 255, 0, 5, 0, 0];
        assert_eq!(
            equality(&ours, &core),
            json!({"equals_core": false, "widest_gap": 5, "pixels_past_1": 1})
        );
        assert_eq!(equality(&ours[..4], &core)["equals_core"], json!(false));
    }

    #[test]
    fn layer_ranges_and_scissors_parse() {
        assert_eq!(layer_set("none"), Ok(vec![]));
        assert_eq!(layer_set("3,0-2,2"), Ok(vec![0, 1, 2, 3]));
        assert!(layer_set("2-1").is_err());
        assert!(layer_set("a").is_err());
        assert_eq!(rect("1,2,3,4"), Ok([1, 2, 3, 4]));
        assert!(rect("1,2,0,4").is_err());
        assert!(rect("1,2,3").is_err());
    }

    #[test]
    fn the_probe_steps_are_drawn_only_when_named() {
        let args = |extra: &[&str]| -> Vec<String> {
            ["--door", "software", "--out", "o"]
                .iter()
                .chain(extra)
                .map(|s| s.to_string())
                .collect()
        };
        let o = warm_options(&args(&[])).expect("options");
        for p in PROBE_STEPS {
            assert!(!o.steps.contains(p), "{p}");
        }
        assert!(o.steps.contains("split"));
        let o = warm_options(&args(&[
            "--probe",
            "discard-first",
            "--steps",
            "split",
            "--split-draws",
            "--chunk-bytes",
            "4096",
        ]))
        .expect("options");
        assert!(o.steps.contains("discard-first") && o.steps.contains("split"));
        assert!(o.split_draws);
        assert_eq!(o.chunk_bytes, Some(4096));
        assert!(warm_options(&args(&["--probe", "split"])).is_err());
        let o = warm_options(&args(&["--probe", "gradient-c5", "--dump-layer", "16,0"]))
            .expect("options");
        assert!(o.steps.contains("gradient-c5") && !o.steps.contains("gradient-c4"));
        assert_eq!(o.dump_layers, vec![0, 16]);
    }
}
