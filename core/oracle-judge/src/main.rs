//! `arachne-oracle-judge`: the core's report of chosen frames of an XF stream set beside the
//! truth oracle's decisions (`README.md` beside this crate).
//!
//! ```text
//! arachne-oracle-judge frames --xf <stream.xf> --frames <frames.json> --seqs <a,b,...> --out <dir>
//!                             [--aid] [--cluster-share <f>] [--strong-delta <n>]
//! arachne-oracle-judge probes --out <dir> [--aid] [--cluster-share <f>] [--strong-delta <n>]
//! arachne-oracle-judge identity
//! ```
//!
//! Exit 0 when every asked frame has its files, 2 on a usage or input error. `identity` prints
//! one JSON line, what the binary was built from (`arachne_oracle_judge::identity`), and exits 0.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;

use arachne_oracle_judge::json::Json;
use arachne_oracle_judge::read::Thresholds;
use arachne_oracle_judge::{Asked, Outcome, files, judge_probes, judge_stream};

const USAGE: &str = "usage: arachne-oracle-judge frames --xf <stream.xf> --frames <frames.json> \
--seqs <a,b,...> --out <dir> [--aid] [--cluster-share <f>] [--strong-delta <n>]\n       \
arachne-oracle-judge probes --out <dir> [--aid] [--cluster-share <f>] [--strong-delta <n>]\n       \
arachne-oracle-judge identity";

#[derive(Default)]
struct Args {
    command: String,
    xf: Option<PathBuf>,
    frames: Option<PathBuf>,
    seqs: Option<Vec<u64>>,
    out: Option<PathBuf>,
    aid: bool,
    thresholds: Thresholds,
}

fn parse(mut args: impl Iterator<Item = String>) -> Result<Args, String> {
    let mut a = Args {
        command: args.next().ok_or(USAGE)?,
        ..Args::default()
    };
    if !matches!(a.command.as_str(), "frames" | "probes") {
        return Err(USAGE.into());
    }
    while let Some(flag) = args.next() {
        if flag == "--aid" {
            a.aid = true;
            continue;
        }
        let value = args
            .next()
            .ok_or_else(|| format!("{flag} needs a value\n{USAGE}"))?;
        match flag.as_str() {
            "--xf" => a.xf = Some(PathBuf::from(value)),
            "--frames" => a.frames = Some(PathBuf::from(value)),
            "--out" => a.out = Some(PathBuf::from(value)),
            "--seqs" => {
                let seqs = value
                    .split(',')
                    .map(|s| s.trim().parse::<u64>())
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| format!("--seqs: {e}"))?;
                a.seqs = Some(seqs);
            }
            "--cluster-share" => {
                let v: f64 = value.parse().map_err(|e| format!("--cluster-share: {e}"))?;
                if !(v.is_finite() && v >= 0.0) {
                    return Err("--cluster-share is a share of the frame, 0 or more".into());
                }
                a.thresholds.cluster_share = v;
            }
            "--strong-delta" => {
                a.thresholds.strong_delta =
                    value.parse().map_err(|e| format!("--strong-delta: {e}"))?;
            }
            other => return Err(format!("unknown flag {other}\n{USAGE}")),
        }
    }
    if a.out.is_none()
        || (a.command == "frames" && (a.xf.is_none() || a.frames.is_none() || a.seqs.is_none()))
    {
        return Err(USAGE.into());
    }
    Ok(a)
}

/// `frames.json`'s digests by seq: every entry naming a seq, each with its `sha256`.
fn digests(path: &std::path::Path) -> Result<BTreeMap<u64, Vec<String>>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let doc = Json::parse(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let entries = doc
        .as_arr()
        .ok_or_else(|| format!("{}: not a list of frames", path.display()))?;
    let mut out: BTreeMap<u64, Vec<String>> = BTreeMap::new();
    for (i, e) in entries.iter().enumerate() {
        let seq = match e.get("seq") {
            Some(Json::Null) => continue,
            Some(v) => v
                .as_u64()
                .ok_or_else(|| format!("{}: frame {i}: seq is not a count", path.display()))?,
            None => return Err(format!("{}: frame {i} has no seq", path.display())),
        };
        let sha = e
            .get("sha256")
            .and_then(Json::as_str)
            .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
            .ok_or_else(|| format!("{}: frame {i}: sha256 is not a digest", path.display()))?;
        out.entry(seq).or_default().push(sha.to_ascii_lowercase());
    }
    Ok(out)
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().map(String::as_str) == Some("identity") {
        if args.nth(1).is_some() {
            return Err(USAGE.into());
        }
        println!("{}", arachne_oracle_judge::identity().text());
        return Ok(());
    }
    let a = parse(args)?;
    let out = a.out.as_ref().unwrap();
    if a.command == "probes" {
        let summary = judge_probes(out, a.aid, &a.thresholds)?;
        println!("probes: {}", summary.text());
        return Ok(());
    }
    let (xf, frames) = (a.xf.as_ref().unwrap(), a.frames.as_ref().unwrap());
    let (_, wire) =
        arachne_oracle::source::read_file(xf).map_err(|e| format!("{}: {}", xf.display(), e.0))?;
    let handed = digests(frames)?;
    let mut asked = Asked::new();
    for seq in a.seqs.as_ref().unwrap() {
        let digests = handed
            .get(seq)
            .ok_or_else(|| format!("{}: no frame of seq {seq}", frames.display()))?;
        asked.insert(*seq, Some(digests.clone()));
    }
    judge_stream(&wire, &asked, &a.thresholds, |f| {
        files::write_frame(out, &f, a.aid)?;
        match &f.outcome {
            Outcome::Judged(r) => println!(
                "judge: seq {} judged: {} samples, {} decisive, {} mismatched, {} hidden, excess {} of {}",
                f.seq,
                r.counts.samples,
                r.counts.decisive(),
                r.counts.mismatched(),
                r.counts.hidden_differences,
                r.counts.excess_over,
                r.counts.excess_reads
            ),
            Outcome::TruthUnable(r) | Outcome::Unfaithful(r) => println!(
                "judge: seq {} {}: {}",
                f.seq,
                if matches!(f.outcome, Outcome::TruthUnable(_)) {
                    "truth_unable"
                } else {
                    "unfaithful"
                },
                r.iter()
                    .map(|r| format!("{}: {}", r.reason, r.detail))
                    .collect::<Vec<_>>()
                    .join("; ")
            ),
        }
        Ok(())
    })
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("arachne-oracle-judge: {e}");
            ExitCode::from(2)
        }
    }
}
