//! The judging program as run: a frame whose digest is wrong is `unfaithful`; a stream of a newer
//! XF minor than the oracle knows is `truth_unable` from that frame on; the command line writes
//! every asked frame's files and refuses a seq it lacks; and its pictures are PNG files any reader
//! takes.

#[path = "../../oracle/tests/common/scratch.rs"]
mod scratch;
mod support;

use std::process::Command;

use arachne_core::stream::Stream;
use arachne_core::xf::{Delta, Time};
use arachne_oracle::source::WireDelta;
use arachne_oracle::stream::KNOWN_XF;
use arachne_oracle_judge::json::Json;
use arachne_oracle_judge::read::Thresholds;
use arachne_oracle_judge::{Asked, Outcome, judge_stream, png, sha256};
use scratch::Scratch;
use support::*;

/// Each delta's frame as the core draws it without its overlay, by digest.
fn digests(deltas: &[Delta]) -> Vec<String> {
    let mut core = Stream::new();
    deltas
        .iter()
        .map(|d| {
            core.apply(d).unwrap();
            let v = core.view().unwrap();
            let r = core
                .render_under_overlay(v.pixel_width, v.pixel_height, 1)
                .unwrap();
            sha256::hex(&r.rgba)
        })
        .collect()
}

fn outcomes(deltas: &[Delta], asked: &Asked) -> Vec<(u64, Outcome)> {
    let wire: Vec<WireDelta> = deltas.iter().cloned().map(WireDelta::of).collect();
    let mut out = Vec::new();
    judge_stream(&wire, asked, &Thresholds::default(), |f| {
        out.push((f.seq, f.outcome));
        Ok(())
    })
    .unwrap();
    out
}

fn reasons(o: &Outcome) -> (&'static str, Vec<String>) {
    match o {
        Outcome::Judged(_) => ("judged", Vec::new()),
        Outcome::TruthUnable(r) => ("truth_unable", r.iter().map(|r| r.reason.clone()).collect()),
        Outcome::Unfaithful(r) => ("unfaithful", r.iter().map(|r| r.reason.clone()).collect()),
    }
}

#[test]
fn a_wrong_digest_is_unfaithful_and_a_newer_stream_is_truth_unable_from_that_frame_on() {
    let first = two_sheets();
    let mut newer = Delta::new(Time { num: 1, den: 15 }, 1);
    newer.version = (KNOWN_XF.0, KNOWN_XF.1 + 1);
    let after = Delta::new(Time { num: 2, den: 15 }, 2);
    let deltas = [first, newer, after];
    let right = digests(&deltas);
    // Handed its own digest, the first frame is judged; handed another, it is unfaithful.
    let judged = outcomes(
        &deltas[..1],
        &Asked::from([(0, Some(vec![right[0].clone()]))]),
    );
    assert_eq!(reasons(&judged[0].1).0, "judged");
    let asked = Asked::from([
        (0, Some(vec!["0".repeat(64)])),
        (1, Some(vec![right[1].clone()])),
        (2, Some(vec![right[2].clone(), right[2].clone()])),
    ]);
    let got = outcomes(&deltas, &asked);
    assert_eq!(got.len(), 3);
    assert_eq!(
        reasons(&got[0].1),
        ("unfaithful", vec!["digest".to_owned()])
    );
    // From the newer delta on, the oracle's reasons, each `xf_newer` (at the newer delta itself
    // it names both the stream's state and the delta's own version).
    for (seq, o) in &got[1..] {
        let (status, why) = reasons(o);
        assert_eq!(status, "truth_unable", "seq {seq}");
        assert!(
            !why.is_empty() && why.iter().all(|w| w == "xf_newer"),
            "seq {seq}: {why:?}"
        );
    }
}

#[test]
fn a_seq_the_stream_does_not_hold_is_refused_before_any_frame() {
    let wire = vec![WireDelta::of(two_sheets())];
    let err = judge_stream(
        &wire,
        &Asked::from([(0, None), (5, None)]),
        &Thresholds::default(),
        |_| panic!("no frame is judged"),
    )
    .unwrap_err();
    assert!(err.contains("seq 5"), "{err}");
}

#[test]
fn the_command_line_writes_every_asked_frame_s_files() {
    let dir = Scratch::new("judge-cli");
    let deltas = [two_sheets()];
    let xf = dir.path().join("stream.xf");
    std::fs::write(&xf, arachne_core::xf::wire::encode_file(&deltas)).unwrap();
    let frames = dir.path().join("frames.json");
    let sha = digests(&deltas).remove(0);
    let listed = Json::Arr(vec![
        Json::obj([
            ("seq", Json::int(0)),
            ("index", Json::int(0)),
            ("t", Json::str("0")),
            ("sha256", Json::str(sha)),
            ("changed_pixels", Json::int(0)),
            ("decided", Json::Arr(vec![Json::str("first")])),
        ]),
        Json::obj([
            ("seq", Json::Null),
            ("index", Json::int(1)),
            ("sha256", Json::str("0".repeat(64))),
        ]),
    ]);
    std::fs::write(&frames, listed.text()).unwrap();
    let out = dir.path().join("out");
    let run = |seqs: &str| {
        Command::new(env!("CARGO_BIN_EXE_arachne-oracle-judge"))
            .arg("frames")
            .arg("--xf")
            .arg(&xf)
            .arg("--frames")
            .arg(&frames)
            .args(["--seqs", seqs, "--aid", "--out"])
            .arg(&out)
            .output()
            .unwrap()
    };
    let ok = run("0");
    assert!(
        ok.status.success(),
        "{}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let frame = Json::parse(&std::fs::read_to_string(out.join("0/frame.json")).unwrap()).unwrap();
    assert_eq!(frame.get("status").and_then(Json::as_str), Some("judged"));
    assert_eq!(
        frame.get("size"),
        Some(&Json::Arr(vec![Json::int(64), Json::int(36)]))
    );
    for key in [
        "samples",
        "decisive",
        "agree",
        "tie",
        "unable",
        "open",
        "mismatch",
        "hidden_differences",
        "colour_outside",
        "excess",
        "groups",
        "tie_regions",
        "footprints",
        "by_object",
        "refused",
    ] {
        assert!(frame.get(key).is_some(), "frame.json lacks {key}");
    }
    assert!(frame.get("footprints").unwrap().get("probe-2").is_some());
    for name in ["members.png", "classes.png", "aid.png"] {
        assert!(out.join("0").join(name).is_file(), "{name}");
    }
    // A seq neither the stream nor frames.json holds: a usage error, exit 2.
    let missing = run("4");
    assert_eq!(missing.status.code(), Some(2));
    // No seq at all: the usage.
    let usage = Command::new(env!("CARGO_BIN_EXE_arachne-oracle-judge"))
        .arg("frames")
        .output()
        .unwrap();
    assert_eq!(usage.status.code(), Some(2));
}

#[test]
fn a_png_the_program_writes_reads_back_as_its_bytes() {
    // Runs of every length around the codes' boundaries, bytes either side of 144, and noise.
    let (w, h) = (97u32, 61u32);
    let mut data = Vec::new();
    let mut seed = 12345u32;
    while data.len() < (w * h) as usize {
        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
        let byte = [0u8, 1, 143, 144, 255, (seed >> 16) as u8][(seed >> 8) as usize % 6];
        let run =
            [1usize, 2, 3, 4, 10, 11, 130, 131, 257, 258, 259, 600][(seed >> 4) as usize % 12];
        data.extend(std::iter::repeat_n(byte, run));
    }
    data.truncate((w * h) as usize);
    let dir = Scratch::new("judge-png");
    let path = dir.path().join("grey.png");
    std::fs::write(&path, png::grey(w, h, &data)).unwrap();
    let raw = dir.path().join("grey.raw");
    std::fs::write(&raw, &data).unwrap();
    // The standard library's zlib reads the stream; the rows behind their filter bytes are the data.
    let check = r#"
import struct, sys, zlib
png, raw = open(sys.argv[1], "rb").read(), open(sys.argv[2], "rb").read()
assert png[:8] == b"\x89PNG\r\n\x1a\n"
at, idat, size = 8, b"", None
while at < len(png):
    n, tag = struct.unpack(">I4s", png[at:at + 8])
    body = png[at + 8:at + 8 + n]
    assert struct.unpack(">I", png[at + 8 + n:at + 12 + n])[0] == zlib.crc32(tag + body)
    if tag == b"IHDR":
        size = struct.unpack(">II", body[:8])
    if tag == b"IDAT":
        idat += body
    at += 12 + n
w, h = size
rows = zlib.decompress(idat)
assert len(rows) == h * (w + 1)
assert all(rows[r * (w + 1)] == 0 for r in range(h))
assert b"".join(rows[r * (w + 1) + 1:(r + 1) * (w + 1)] for r in range(h)) == raw
"#;
    let out = Command::new("python3")
        .args(["-c", check])
        .arg(&path)
        .arg(&raw)
        .output()
        .expect("python3 reads the PNG");
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
}
