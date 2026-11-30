//! The core's probe fixtures judged whole: the eight class probes, the seam probe and the paint
//! kinds. Every frame is judged with no mismatch and no depth read above the oracle's band, and
//! the judge read through a frame's index says what it says read pixel by pixel.

#[path = "../../oracle/tests/common/scratch.rs"]
mod scratch;
mod support;

use arachne_oracle_judge::json::Json;
use arachne_oracle_judge::judge::{Index, judge_at};
use arachne_oracle_judge::judge_probes;
use arachne_oracle_judge::read::Thresholds;
use scratch::Scratch;
use support::Frame;

#[test]
fn every_probe_frame_judges_with_no_mismatch_and_no_excess() {
    let dir = Scratch::new("judge-probes");
    let summary = judge_probes(dir.path(), true, &Thresholds::default()).unwrap();
    let Json::Obj(probes) = &summary else {
        panic!("{}", summary.text())
    };
    assert_eq!(probes.len(), 10, "{}", summary.text());
    let count = |p: &Json, k: &str| p.get(k).and_then(Json::as_u64).unwrap();
    for (name, p) in probes {
        assert_eq!(
            count(p, "judged"),
            count(p, "frames"),
            "{name}: {}",
            p.text()
        );
        assert_eq!(count(p, "mismatched"), 0, "{name}: {}", p.text());
        assert_eq!(count(p, "excess_over"), 0, "{name}: {}", p.text());
        assert!(count(p, "decisive") > 0, "{name}: {}", p.text());
        let frames = Json::parse(
            &std::fs::read_to_string(dir.path().join(name).join("frames.json")).unwrap(),
        )
        .unwrap();
        for f in frames.as_arr().unwrap() {
            let seq = f.get("seq").and_then(Json::as_u64).unwrap();
            let at = dir.path().join(name).join(seq.to_string());
            for file in [
                "frame.json",
                "members.png",
                "classes.png",
                "decisive.png",
                "ties.png",
                "aid.png",
            ] {
                assert!(at.join(file).is_file(), "{name} {seq}: {file}");
            }
        }
    }
}

#[test]
fn the_judge_through_a_frame_s_index_reads_as_through_one_pixel_s() {
    // One frame of a probe whose pixels hold many fragments: every sample of every 7th reported
    // pixel judged through the frame's index and through that pixel's alone.
    let probe = arachne_core::probes::all()
        .into_iter()
        .find(|p| p.name == "intersecting_surfaces")
        .unwrap();
    let f = Frame::of(&probe.deltas[..1]);
    let whole = Index::new(&f.d);
    let mut read = 0;
    for p in f.report.values().step_by(7) {
        let one = Index::of_pixel(&f.d, p.rep.x, p.rep.y);
        for s in 0..16 {
            assert_eq!(
                judge_at(&whole, &p.rep, s),
                judge_at(&one, &p.rep, s),
                "({}, {}) sample {s}",
                p.rep.x,
                p.rep.y
            );
            read += 1;
        }
    }
    assert!(read > 1000, "{read}");
}
