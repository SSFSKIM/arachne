"""Tests of the drawer's diagnosis's summary and comparison (gpu/ci/diag_summary.py,
gpu/ci/diag_compare.py), on records written by hand.

    python -m pytest -q gpu/ci/test_diag.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import diag_summary as summary  # noqa: E402


def lap(steps: dict[str, tuple[float, float | None]], wall: float = 1.0) -> dict:
    return {
        "wall_s": wall,
        "steps": {
            k: {"wall_s": w, "gpu_s": g, "passes": 1} for k, (w, g) in steps.items()
        },
    }


def test_a_step_s_time_is_its_median_over_laps_by_the_gpu_where_every_lap_has_it():
    laps = [
        lap({"resolve": (0.5, 0.4), "upload": (0.1, None)}),
        lap({"resolve": (0.7, 0.2), "upload": (0.3, None)}),
        lap({"resolve": (0.6, 0.3), "upload": (0.2, None)}),
    ]
    table = summary.split_table(laps)
    assert table["resolve"] == {"wall_s": 0.6, "gpu_s": 0.3, "passes": 1}
    assert table["upload"] == {"wall_s": 0.2, "gpu_s": None, "passes": 1}
    assert summary.step_time(laps, "resolve") == (0.3, "gpu")
    assert summary.step_time(laps, "upload") == (0.2, "wall")
    assert summary.step_time(laps, "absent") == (None, None)


def test_the_ladder_s_steps_are_the_differences_of_its_cuts():
    cut = {
        "prologue": 1.0,
        "list": 3.0,
        "setup": 4.0,
        "orders": 6.0,
        "pairs": 9.0,
        "full": 13.0,
        "f32": 8.0,
        "flat": 5.0,
        "enumerate": 3.5,
    }
    ladder = {
        name: {"split": [lap({"resolve": (t, t / 2)})], "first_s": 0.0}
        for name, t in cut.items()
    }
    ladder["full"]["equals_drawer"] = True
    found = summary.ladder_steps(ladder)
    assert found["clock"] == "gpu"
    assert found["cuts"]["full"] == 6.5
    steps = found["steps"]
    assert steps["list"] == 1.0
    assert steps["setup"] == 0.5
    assert steps["orders"] == 1.0
    assert steps["pairs"] == 1.5
    assert steps["rank_and_composite"] == 2.0
    assert steps["soft_binary64"] == 2.5
    assert steps["flat_saves"] == 4.0
    assert steps["enumeration"] == 0.25
    assert found["equals_drawer"] is True


def test_k_is_the_least_peel_no_case_blocks_at():
    verdicts = {
        "kit-a": {
            "drawer": "pass",
            "peel-1": "block",
            "peel-4": "pass",
            "peel-8": "pass",
            "peel-all": "pass",
        },
        "deep-b": {
            "drawer": "pass",
            "peel-1": "block",
            "peel-4": "block",
            "peel-8": "pass",
            "peel-all": "block",
        },
    }
    found = summary.choose_k(verdicts)
    assert found["k"] == 8
    assert found["blocking"]["peel-4"] == ["deep-b"]
    assert found["blocking"]["peel-all"] == ["deep-b"]
    assert found["order"] == ["peel-1", "peel-4", "peel-8", "peel-all"]
    assert summary.choose_k({"x": {"peel-1": "block"}})["k"] is None
    # The family read by the core's own depths, apart from the planes' family.
    both = {"c": {"peel-1": "block", "peel64-1": "pass", "peel64-all": "pass"}}
    assert summary.choose_k(both)["k"] is None
    assert summary.choose_k(both, "peel64")["k"] == 1
    assert summary.choose_k(both, "peel64")["order"] == ["peel64-1", "peel64-all"]


def test_the_compile_contrasts_are_ratios_of_whole_compiles():
    rows = summary.compile_rows(
        [
            {"name": "resolve-exact", "pipeline_s": 10.0, "first_draw_s": 90.0},
            {"name": "resolve-116", "pipeline_s": 5.0, "first_draw_s": 15.0},
            {"name": "resolve-nof64", "pipeline_s": 2.0, "first_draw_s": 8.0},
            {"name": "private-116", "skipped": "deadline"},
        ]
    )
    assert rows["resolve-exact"]["total_s"] == 100.0
    assert rows["private-116"]["total_s"] is None
    contrasts = {c["contrast"]: c for c in summary.compile_contrasts(rows)}
    assert contrasts["the bound: 512 against 116"]["ratio"] == 5.0
    assert contrasts["the soft binary64 tier: in against out"]["ratio"] == 10.0
    assert (
        contrasts["the state's memory at 116: private against storage"]["ratio"] is None
    )


def test_the_summary_reads_a_run_and_names_its_k_and_its_failures(tmp_path: Path):
    cases = tmp_path / "cases"
    cases.mkdir()
    (cases / "device.json").write_text(
        json.dumps(
            {
                "run": "r1",
                "software": True,
                "timestamps": True,
                "pin": {"adapter": "llvmpipe", "driver": "Mesa"},
            }
        )
    )
    record = {
        "run": "r1",
        "name": "kit-orbit-0",
        "group": "b",
        "size": [32, 18],
        "core": {"whole_s": 0.02},
        "drawer": {"first_s": 9.0, "stats": {"fragments": 10, "deepest": 3}},
        "split": {
            "exact": {
                "plain_s": [0.3, 0.2, 0.4],
                "split": [lap({"resolve": (0.1, 0.05)})],
            }
        },
        "peel": {"peel-2": {"keep": 2, "first_s": 0.1}},
        "sides": ["drawer", "peel-2"],
    }
    (cases / "kit-orbit-0.json").write_text(json.dumps(record))
    (cases / "kit-orbit-0.compare.json").write_text(
        json.dumps(
            {
                "run": "r1",
                "sides": {
                    "drawer": {
                        "verdict": "pass",
                        "findings": [],
                        "gaps": {"widest": 0},
                    },
                    "peel-2": {
                        "verdict": "block",
                        "findings": [{"code": "cluster"}],
                        "gaps": {"widest": 40},
                    },
                },
            }
        )
    )
    (cases / "stress-x.json").write_text(
        json.dumps(
            {"run": "r1", "name": "stress-x", "group": "stress", "error": "boom"}
        )
    )
    (cases / "run.json").write_text(
        json.dumps(
            {
                "run": "r1",
                "written": ["kit-orbit-0", "stress-x"],
                "skipped": ["kit-y"],
                "failures": ["stress-x: boom"],
            }
        )
    )
    measure, failures = summary.summarize(
        label="lavapipe", cases=cases, shape=None, compile_lines=None
    )
    assert measure["label"] == "lavapipe"
    assert measure["b"]["kit-orbit-0"]["exact"]["plain_median_s"] == 0.3
    assert measure["peel"]["k"] is None
    assert any("stress-x" in f for f in failures)
    md = summary.markdown(measure)
    assert "lavapipe" in md
    assert "kit-orbit-0" in md
    assert "kit-y" in md
    # A run that left the peel by the core's depths out says so, not a K of no cases.
    assert measure["peel"]["peel64"]["cases"] == 0
    assert "peel64 (by the core's own 64-bit depths): not drawn in this run" in md


def test_a_run_of_the_core_depth_peel_alone_still_reports_its_peels(tmp_path: Path):
    cases = tmp_path / "cases"
    cases.mkdir()
    (cases / "device.json").write_text(json.dumps({"run": "r2", "software": True}))
    record = {
        "run": "r2",
        "name": "kit-orbit-0",
        "group": "b",
        "size": [32, 18],
        "core": {"whole_s": 0.02},
        "drawer": {"first_s": 9.0, "stats": {"fragments": 10, "deepest": 3}},
        "peel": {"peel64-1": {"keep": 1, "first_s": 0.1}},
        "sides": ["drawer", "peel64-1"],
    }
    (cases / "kit-orbit-0.json").write_text(json.dumps(record))
    verdict = {"verdict": "pass", "findings": [], "gaps": {"widest": 0}}
    (cases / "kit-orbit-0.compare.json").write_text(
        json.dumps({"run": "r2", "sides": {"drawer": verdict, "peel64-1": verdict}})
    )
    (cases / "run.json").write_text(
        json.dumps(
            {"run": "r2", "written": ["kit-orbit-0"], "skipped": [], "failures": []}
        )
    )
    measure, failures = summary.summarize(
        label="lavapipe", cases=cases, shape=None, compile_lines=None
    )
    assert not failures
    assert measure["peel"]["peel64"]["k"] == 1
    md = summary.markdown(measure)
    assert "peel64 (by the core's own 64-bit depths): K = 1" in md
    assert "peel (by the planes read in 32 bits): not drawn in this run" in md


def test_a_side_s_gaps_count_the_pixels_past_each_floor():
    np = pytest.importorskip("numpy")
    sys.modules.pop("diag_compare", None)
    import diag_compare

    core = np.zeros((2, 3, 4), dtype=np.uint8)
    ours = core.copy()
    ours[0, 0, 1] = 2
    ours[0, 1, 2] = 9
    ours[1, 2, 3] = 200
    assert diag_compare.gaps(core, ours) == {
        "widest": 200,
        "past_1": 3,
        "past_8": 2,
        "past_16": 1,
    }
