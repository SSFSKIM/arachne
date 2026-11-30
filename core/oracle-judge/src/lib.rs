//! The judging program's library: an XF stream's chosen frames, each drawn and reported by the
//! core and decided by the truth oracle, read against each other by the oracle's one judge
//! (`core/oracle/tests/common/judge.rs`, shared by path), and written as files (`files`).
//!
//! Per frame, in the stream's order: the stream's deltas are applied to a core stream and to the
//! oracle's state; the oracle decides the frame, else it is `truth_unable` with the oracle's
//! reasons, whatever the core does with it (a delta of a newer XF minor among them, which the
//! core may read past and refuse to draw); the core draws the frame without its overlay and its
//! bytes are checked against the digest the frame was handed, else the frame is `unfaithful`; and
//! the core's report of that draw is read sample by sample (`read`). A refused frame still keeps
//! the core's bytes and their digest where the core drew it.
//!
//! It recomputes no pixel and constructs no admitted order: the judge reads the reported order
//! against the oracle's decisions, and colour is compared only where the oracle computes one.

pub mod files;
pub mod json;
pub mod png;
pub mod read;
pub mod report;
pub mod sha256;

#[path = "../../oracle/tests/common/judge.rs"]
pub mod judge;

use std::collections::{BTreeMap, BTreeSet};

use arachne_core::stream::Stream;
use arachne_oracle::decide::decide;
use arachne_oracle::out::STATUS_UNABLE;
use arachne_oracle::source::WireDelta;
use arachne_oracle::stream::{Reason, State};

use read::{Reading, Thresholds};

/// The oracle's contract as the program was built with it (`core/oracle/CONTRACT.md`).
pub const CONTRACT: &[u8] = include_bytes!("../../oracle/CONTRACT.md");

/// What the program was built from, as `identity` prints it: the git commit (40 hex digits, or
/// `unknown` outside a git checkout), whether tracked files differed from it, and the SHA-256 of
/// the contract it carries ([`CONTRACT`]).
pub fn identity() -> json::Json {
    use json::Json;
    Json::obj([
        ("revision", Json::str(env!("ARACHNE_ORACLE_JUDGE_REVISION"))),
        (
            "dirty",
            Json::Bool(env!("ARACHNE_ORACLE_JUDGE_DIRTY") == "true"),
        ),
        ("contract_sha256", Json::str(sha256::hex(CONTRACT))),
    ])
}

/// Why a frame was not judged, as a file names it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused {
    pub reason: String,
    pub detail: String,
}

/// A frame's outcome.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    Judged(Box<Reading>),
    /// The oracle refuses the frame: its reasons.
    TruthUnable(Vec<Refused>),
    /// The core does not redraw the frame to the bytes it was handed.
    Unfaithful(Vec<Refused>),
}

/// One asked frame, done.
#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub seq: u64,
    /// The view's pixel size, `[0, 0]` where the stream has none.
    pub size: [u32; 2],
    pub outcome: Outcome,
    /// The core's frame as drawn, RGBA row by row, where it drew.
    pub pixels: Option<Vec<u8>>,
    /// The digest of [`Frame::pixels`].
    pub sha256: Option<String>,
}

/// The digests a frame was handed: the core's bytes before the overlay, as the program that drew
/// it hashed them. `None`: no digest was handed, and the frame's own draw is taken as it is.
pub type Asked = BTreeMap<u64, Option<Vec<String>>>;

fn threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// The frames `asked` names of the stream `wire` (its deltas as read, in order), each passed to
/// `done` as it is judged, in the stream's order. An asked seq the stream does not hold is an
/// error before any frame is judged; so is an error `done` returns, which stops the run.
pub fn judge_stream(
    wire: &[WireDelta],
    asked: &Asked,
    thresholds: &Thresholds,
    mut done: impl FnMut(Frame) -> Result<(), String>,
) -> Result<(), String> {
    let held: BTreeSet<u64> = wire.iter().map(|w| w.seq).collect();
    if let Some(seq) = asked.keys().find(|s| !held.contains(s)) {
        return Err(format!("the stream holds no delta of seq {seq}"));
    }
    let mut core = Stream::new();
    let mut state = State::new();
    let mut left: BTreeSet<u64> = asked.keys().copied().collect();
    for w in wire {
        if left.is_empty() {
            break;
        }
        let applied = state.apply_wire(w);
        let core_applied = match &w.read {
            Ok((delta, _)) => core.apply(delta).map(|_| ()).map_err(|e| e.to_string()),
            Err(_) => Err("the delta does not read".to_owned()),
        };
        if !left.remove(&w.seq) {
            continue;
        }
        let size = core
            .view()
            .map_or([0, 0], |v| [v.pixel_width, v.pixel_height]);
        let mut frame = Frame {
            seq: w.seq,
            size,
            outcome: Outcome::Unfaithful(Vec::new()),
            pixels: None,
            sha256: None,
        };
        // The oracle's decisions, first: a frame it refuses is `truth_unable` whatever the core
        // does with it.
        let decisions = match applied {
            Err(r) => Err(vec![Refused {
                reason: r.reason.name().into(),
                detail: r.detail,
            }]),
            Ok(()) => {
                let d = decide(&state, w.version, w.seq, None);
                if d.header.status == STATUS_UNABLE {
                    Err(d
                        .refused
                        .iter()
                        .map(|r| Refused {
                            reason: Reason::from_code(r.reason)
                                .map_or("unknown", Reason::name)
                                .into(),
                            detail: r.detail.clone(),
                        })
                        .collect())
                } else {
                    Ok(d)
                }
            }
        };
        // The core's own frame, drawn from the stream without its overlay.
        let drawn = match core_applied {
            Err(e) => Err(Refused {
                reason: "core_apply".into(),
                detail: format!("the core refuses the frame's delta: {e}"),
            }),
            Ok(()) => core
                .render_under_overlay(size[0], size[1], threads())
                .map(|r| r.rgba)
                .map_err(|e| Refused {
                    reason: "core_draw".into(),
                    detail: format!("the core does not draw the frame: {e}"),
                }),
        };
        let drawn = drawn.map(|rgba| {
            let digest = sha256::hex(&rgba);
            frame.sha256 = Some(digest.clone());
            frame.pixels = Some(rgba);
            digest
        });
        let (d, digest) = match (decisions, drawn) {
            (Err(reasons), _) => {
                frame.outcome = Outcome::TruthUnable(reasons);
                done(frame)?;
                continue;
            }
            (Ok(_), Err(refused)) => {
                frame.outcome = Outcome::Unfaithful(vec![refused]);
                done(frame)?;
                continue;
            }
            (Ok(d), Ok(digest)) => (d, digest),
        };
        if let Some(Some(handed)) = asked.get(&w.seq)
            && let Some(other) = handed.iter().find(|h| **h != digest)
        {
            frame.outcome = Outcome::Unfaithful(vec![Refused {
                reason: "digest".into(),
                detail: format!("the stream redraws to {digest}; the frame was handed {other}"),
            }]);
            done(frame)?;
            continue;
        }
        let reported = report::report(&core, size[0], size[1])
            .map_err(|e| format!("seq {}: the core's report: {e}", w.seq))?;
        let reading = read::read_frame(&d, &state.objects, &reported, thresholds);
        frame.outcome = Outcome::Judged(Box::new(reading));
        done(frame)?;
    }
    Ok(())
}

/// Each probe of the core's probe kit (the eight class probes, the seam probe and the paint
/// kinds), written to `out/<name>/stream.xf` and read back through the oracle's reader, with every
/// frame judged as its own draw gives it: `out/<name>/frames.json` (each frame's seq, index,
/// instant and digest, as a case program writes them) and the frames' files in `out/<name>/`.
/// `out/probes.json` sums each probe's frames. Returns that summary.
pub fn judge_probes(
    out: &std::path::Path,
    with_aid: bool,
    thresholds: &Thresholds,
) -> Result<json::Json, String> {
    use json::Json;
    let mut summary = Vec::new();
    for probe in arachne_core::probes::all() {
        let dir = out.join(probe.name);
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let bytes = arachne_core::xf::wire::encode_file(&probe.deltas);
        let path = dir.join("stream.xf");
        std::fs::write(&path, &bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        let (_, wire) = arachne_oracle::source::read_file_bytes(&bytes)
            .map_err(|e| format!("{}: {}", probe.name, e.0))?;
        let asked: Asked = wire.iter().map(|w| (w.seq, None)).collect();
        let mut rows = Vec::new();
        let (mut judged, mut decisive, mut mismatched, mut over) = (0u64, 0u64, 0u64, 0u64);
        let mut statuses: BTreeMap<&'static str, u64> = BTreeMap::new();
        judge_stream(&wire, &asked, thresholds, |f| {
            let index = wire.iter().position(|w| w.seq == f.seq).unwrap_or(0);
            let t = probe
                .deltas
                .get(index)
                .map_or_else(String::new, |d| format!("{}/{}", d.t.num, d.t.den));
            rows.push(Json::obj([
                ("seq", Json::int(f.seq)),
                ("index", Json::int(index as u64)),
                ("t", Json::str(t)),
                ("sha256", f.sha256.clone().map_or(Json::Null, Json::Str)),
                ("changed_pixels", Json::Null),
                ("decided", Json::Arr(vec![Json::str("probe")])),
            ]));
            let status = match &f.outcome {
                Outcome::Judged(r) => {
                    judged += 1;
                    decisive += r.counts.decisive();
                    mismatched += r.counts.mismatched();
                    over += r.counts.excess_over;
                    "judged"
                }
                Outcome::TruthUnable(_) => "truth_unable",
                Outcome::Unfaithful(_) => "unfaithful",
            };
            *statuses.entry(status).or_default() += 1;
            files::write_frame(&dir, &f, with_aid)
        })?;
        let frames_json = dir.join("frames.json");
        std::fs::write(&frames_json, Json::Arr(rows).text())
            .map_err(|e| format!("{}: {e}", frames_json.display()))?;
        summary.push((
            probe.name.to_owned(),
            Json::obj([
                ("frames", Json::int(wire.len() as u64)),
                (
                    "status",
                    Json::obj(statuses.iter().map(|(k, v)| (*k, Json::int(*v)))),
                ),
                ("judged", Json::int(judged)),
                ("decisive", Json::int(decisive)),
                ("mismatched", Json::int(mismatched)),
                ("excess_over", Json::int(over)),
            ]),
        ));
    }
    let summary = Json::Obj(summary);
    let path = out.join("probes.json");
    std::fs::write(&path, summary.text()).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(summary)
}
