//! The drawer's diagnosis (the measurement branch, never merged): what its cost is made of. None
//! of what it draws instead of the drawer's own resolve is a drawer; every such frame is a
//! measurement (`arachne_gpu::drawer::diag`).
//!
//!     drawer_diag shape --out <file.json>
//!     drawer_diag pipes
//!     drawer_diag compile --pipe <name> --door software|gpu [--draw]
//!     drawer_diag warm --door software|gpu --out <dir> [--compare <command>] [--keep]
//!         [--steps split,ladder,wg,peel,peel64,baseline,counts]
//!         [--groups b,deep,official,kit,stress]
//!         [--only <prefix>]... [--reps 3] [--arms exact,approximate] [--kit-sizes own,480x270]
//!         [--depths 118,228,512] [--peel 1,2,4,8,16,32,0] [--official <name>=<file.xf>]...
//!         [--frames 0,50,100] [--peel-frame 50] [--size 1920x1080] [--threads 2]
//!         [--deadline <unix seconds>] [--expect-revision <sha>] [--expect-pin <json>]
//!         [--expect-affinity <cpus>]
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
//!     mesh triangles reach them, read on the CPU from the prepared frame.
//!
//!   The cases, in this order: `b` the parity kit's orbit at frame 0 at its own size and at the
//!   `--kit-sizes` (every step); `deep` the loop bound's tiles and lone pixels (an ordinary tile,
//!   a pixel alone at each `--depths`, a fan of `LOOP_BOUND` in a tile, a weak pixel of
//!   `LOOP_BOUND` alone; every step but the baseline); `official` each `--official` stream's
//!   counts at `--frames` and its `--peel-frame` drawn (split once, peel, baseline); `kit` every
//!   other kit frame at its own size and `stress` the stress streams (peel only); `piles` the same
//!   27 path layers at 854x480 in piles of 1, 6, 14 and 27, then 27 heavier ones (combs whose
//!   every row of 8 or more edges takes the exact coverage) in piles of 1 and 27 (split only: how
//!   the count and list passes go with a pixel's depth at the same coverage work). Each case writes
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
                     [--expect-revision <sha>] [--expect-pin <json>] [--expect-affinity <cpus>]";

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

const STEPS: [&str; 7] = [
    "split", "ladder", "wg", "peel", "peel64", "baseline", "counts",
];
const GROUPS: [&str; 6] = ["b", "deep", "official", "kit", "stress", "piles"];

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
}

fn warm_options(args: &[String]) -> Result<WarmOptions, String> {
    let all = |names: &[&str]| names.iter().map(|s| s.to_string()).collect::<HashSet<_>>();
    let mut o = WarmOptions {
        software: true,
        out: PathBuf::new(),
        compare: None,
        keep: false,
        steps: all(&STEPS),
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
    };
    let (mut door_set, mut out_set) = (false, false);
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
            other => return Err(format!("warm: unknown argument {other}\n{USAGE}")),
        }
        i += 1;
    }
    if !door_set || !out_set {
        return Err(format!("warm: --door and --out are required\n{USAGE}"));
    }
    if o.reps == 0 {
        return Err("--reps: at least 1".into());
    }
    Ok(o)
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

/// `reps` draws of `data` under `split_passes`, each a [`lap_json`].
fn split_laps(drawer: &mut Drawer, data: &PreparedData, reps: usize) -> Result<Vec<Value>, String> {
    drawer.tune(Tuning {
        split_passes: true,
        ..Default::default()
    });
    let mut laps = Vec::new();
    let mut result = Ok(());
    for _ in 0..reps {
        let t = Instant::now();
        match drawer.draw_data(data) {
            Ok(d) => laps.push(lap_json(t.elapsed(), &d.stats)),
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
        let data = prepared.export();
        let preparation = prepared.preparation();
        drop(prepared);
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
        // An official frame's draws on a software adapter take minutes: one lap of each.
        let reps = if case.group == "official" { 1 } else { reps };
        let drawer = self.drawer(w, h)?;
        drawer.set_diag(None);
        drawer.tune(Tuning::default());
        drawer.set_arm(Arm::Exact);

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
        drop(rendered);

        if split {
            let mut out = serde_json::Map::new();
            for &arm in &arms {
                drawer.set_arm(arm);
                let mut entry = json!({});
                if !matches!(arm, Arm::Exact) {
                    let (s, _) = timed_draw(drawer, &data, "the first draw")?;
                    entry["first_s"] = json!(s);
                }
                let mut plain = Vec::new();
                for _ in 0..reps {
                    plain.push(timed_draw(drawer, &data, "a timed lap")?.0);
                }
                entry["plain_s"] = json!(plain);
                entry["split"] = json!(split_laps(drawer, &data, reps)?);
                out.insert(arm_name(arm).to_string(), entry);
            }
            drawer.set_arm(Arm::Exact);
            record["split"] = Value::Object(out);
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
                entry["split"] = json!(split_laps(drawer, &data, reps)?);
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
            let laps = split_laps(drawer, &data, reps)?;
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
                        entry["split"] = json!(split_laps(drawer, &data, 1)?);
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
}
