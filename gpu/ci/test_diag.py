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


def site(mx: int, at: list[int], total: int, n: int) -> dict:
    return {"max": mx, "at": at, "sum": total, "invocations": n}


def counted_pass() -> dict:
    zero_vertex = dict.fromkeys(
        ("vertices", "bad_vertices", "extent_max", "inverted_quads"), 0
    )
    return {
        "sites": {
            "cells.wgsl:40": site(3, [1, 2, 0], 30, 10),
            "coverage.wgsl:86": site(24, [5, 6, 2], 240, 10),
            "bound: band edges (coverage.wgsl band_of)": site(24, [5, 6, 2], 200, 10),
        },
        "fragments": {
            "triangles": {"emitted": 5, "partial": 1},
            "layers": {"emitted": 10, "partial": 4},
            "blocks": {"emitted": 0, "partial": 0},
        },
        "vertex": {
            "triangles": dict(zero_vertex, vertices=6),
            "layers": dict(zero_vertex, vertices=12, extent_max=64, bad_vertices=2),
            "blocks": zero_vertex,
        },
        "layers": [
            {
                "layer": 2,
                "in_scope": 9,
                "band_edges_max": 24,
                "runs_max": 0,
                "stops_max": 0,
                "bad_vertices": 2,
                "inverted_quads": 0,
                "extent_max": 64,
            },
            {
                "layer": 0,
                "in_scope": 1,
                "band_edges_max": 3,
                "runs_max": 7,
                "stops_max": 2,
                "bad_vertices": 0,
                "inverted_quads": 0,
                "extent_max": 8,
            },
        ],
    }


def test_a_counted_pass_names_its_heaviest_sites_its_bounds_apart_and_its_odd_quads():
    it = {
        "wall_s": 2.0,
        "same_frame": True,
        "vertex_counted": True,
        "passes": {"count pass": counted_pass()},
    }
    s = summary.iteration_summary(it, top=1)
    p = s["passes"]["count pass"]
    assert s["same_frame"] is True
    assert s["vertex_counted"] is True
    # The loops by their most in one invocation, the bounds apart.
    assert [x["site"] for x in p["sites"]] == ["coverage.wgsl:86"]
    assert p["sites"][0]["max"] == 24
    assert p["sites"][0]["at"] == [5, 6, 2]
    assert [x["site"] for x in p["bounds"]] == [
        "bound: band edges (coverage.wgsl band_of)"
    ]
    assert p["fragments"]["layers"] == {"emitted": 10, "partial": 4}
    # Each layer word's most, and the layer that holds it.
    assert p["layer_maxima"]["band_edges_max"] == [24, 2]
    assert p["layer_maxima"]["runs_max"] == [7, 0]
    # The quads past the frame or built inverted, by producer and by layer.
    assert p["odd_vertices"] == {
        "layers": {"bad_vertices": 2, "inverted_quads": 0, "extent_max": 64}
    }
    assert [r["layer"] for r in p["odd_layers"]] == [2]


def test_the_per_layer_sweep_reads_slowest_first_with_each_layer_s_paint_and_box():
    record = {
        "layers": [
            {
                "layer": 0,
                "paint": "solid",
                "box": [0, 0, 10, 10],
                "edges": 4,
                "bands": 1,
                "depth": "plane",
            },
            {
                "layer": 1,
                "paint": "gradient",
                "box": [0, 0, 854, 480],
                "edges": 24,
                "bands": 8,
                "depth": "plane",
            },
        ],
        "per_layer": [
            {
                "arm": "approximate",
                "layer": 0,
                "split": [lap({"count_pass": (0.02, 0.01), "list": (0.03, 0.02)})],
            },
            {
                "arm": "approximate",
                "layer": 1,
                "split": [lap({"count_pass": (10.1, 10.0), "list": (10.2, 10.1)})],
            },
            {"arm": "approximate", "layer": 2, "split": {"error": "a split lap: lost"}},
        ],
    }
    rows = summary.per_layer_table(record)
    assert [r["layer"] for r in rows] == [1, 0, 2]
    assert rows[0]["count_s"] == 10.0
    assert rows[0]["list_s"] == 10.1
    assert rows[0]["clock"] == "gpu"
    assert rows[0]["paint"] == "gradient"
    assert rows[0]["box"] == [0, 0, 854, 480]
    assert rows[0]["edges"] == 24
    assert rows[0]["bands"] == 8
    assert rows[2]["error"] == "a split lap: lost"


def test_each_draw_s_time_is_its_median_over_laps_slowest_first():
    def drawn(t):
        return {
            "draws": [
                {
                    "pass": "count pass",
                    "draws": [
                        ["chunk 0 (Triangles): 9 instances", 0.001],
                        ["chunk 1 (Layers): 40 instances", t],
                    ],
                }
            ]
        }

    rows = summary.draw_table([drawn(10.0), drawn(12.0), drawn(11.0)])
    assert rows[0] == {
        "pass": "count pass",
        "draw": "chunk 1 (Layers): 40 instances",
        "gpu_s": 11.0,
        "laps": 3,
    }
    assert rows[1]["draw"].startswith("chunk 0")


def test_the_summary_reads_the_probes_equality_and_the_sweep(tmp_path: Path):
    cases = tmp_path / "cases"
    cases.mkdir()
    (cases / "device.json").write_text(json.dumps({"run": "r1"}))
    (cases / "run.json").write_text(json.dumps({"run": "r1", "failures": []}))
    whole = lap(
        {"count_pass": (10.1, 10.0), "list": (20.2, 20.1), "resolve": (0.4, 0.4)}
    )
    empty = lap(
        {"count_pass": (10.0, 9.9), "list": (20.0, 19.9), "resolve": (0.4, 0.4)}
    )
    record = {
        "run": "r1",
        "name": "official-scene-a-560-854x480",
        "group": "official",
        "equality": {"equals_core": False, "widest_gap": 3, "pixels_past_1": 12},
        "split": {
            "approximate": {
                "plain_s": [30.0],
                "split": [whole],
                "empty_fragment": [empty],
                "discard_first": {"error": "lost"},
                "iterations": {
                    "wall_s": 31.0,
                    "same_frame": True,
                    "vertex_counted": False,
                    "passes": {"count pass": counted_pass()},
                },
            }
        },
        "layers": [
            {
                "layer": 0,
                "paint": "solid",
                "box": [0, 0, 1, 1],
                "edges": 3,
                "bands": 1,
                "depth": "plane",
            }
        ],
        "per_layer": [
            {
                "arm": "approximate",
                "layer": 0,
                "split": [lap({"count_pass": (0.01, 0.01)})],
            }
        ],
    }
    (cases / "official-scene-a-560-854x480.json").write_text(json.dumps(record))
    measure, failures = summary.summarize(
        label="card", cases=cases, shape=None, compile_lines=None
    )
    name = "official-scene-a-560-854x480"
    assert failures == []
    assert measure["equality"][name]["pixels_past_1"] == 12
    probes = measure["probes"][name]["approximate"]
    assert probes["split"]["count_pass"] == (10.0, "gpu")
    assert probes["empty_fragment"]["list"] == (19.9, "gpu")
    assert probes["discard_first"] == {"error": "lost"}
    assert measure["iterations"][name]["approximate"]["passes"]["count pass"]["sites"]
    assert measure["per_layer"][name][0]["layer"] == 0
    md = summary.markdown(measure)
    assert "Equality with the core" in md
    assert "pixels past 1/255" in md
    assert "Without the fragment stage's work" in md
    assert "coverage.wgsl:86" in md
    assert "Each layer alone" in md


def test_the_summary_reads_the_gradient_cuts_the_bounds_replay_and_the_dumps(
    tmp_path: Path,
):
    cases = tmp_path / "cases"
    cases.mkdir()
    (cases / "device.json").write_text(json.dumps({"run": "r1"}))
    (cases / "run.json").write_text(json.dumps({"run": "r1", "failures": []}))
    slow = lap({"count_pass": (0.2, 0.1), "list": (10.2, 10.1), "resolve": (0.4, 0.4)})
    fast = lap({"count_pass": (0.2, 0.1), "list": (0.3, 0.002), "resolve": (0.4, 0.4)})
    bounds = {
        "layers": 1,
        "pixels": 324,
        "row_past": 324,
        "stray": 162,
        "past_chunk": 162,
        "reads_most": {"reads": 40, "at": [40, 72], "layer": 0},
        "offending": [{"layer": 0, "box": [40, 73, 202, 75]}],
    }
    clean = {**bounds, "row_past": 0, "stray": 0, "past_chunk": 0, "offending": []}
    record = {
        "run": "r1",
        "name": "thin-gradient",
        "group": "thin",
        "split": {
            "approximate": {
                "plain_s": [1.0],
                "split": [slow],
                "gradient_c0": {"cut": 0, "what": "a constant", "laps": [fast]},
                "gradient_c4": {
                    "cut": 4,
                    "laps": [slow],
                    "same_frame": True,
                    "equality": {"equals_core": True},
                },
                "gradient_c5": {
                    "cut": 5,
                    "laps": [fast],
                    "same_frame": True,
                    "equality": {"equals_core": True},
                },
                "gradient_c3": {"cut": 3, "error": "lost"},
            }
        },
        "bounds": {"approximate": {"c4": bounds, "c5": clean}},
        "dump": [
            {
                "layer": 0,
                "box": [40, 73, 202, 75],
                "kind": 1,
                "chunk": 0,
                "chunk_words": 120,
                "header_at": 0,
                "data": [12, 120],
                "runs_block": 100,
                "stops": [{"position": 0}, {"position": 65536}],
                "rows": [[0, 1], [1, 1]],
                "outside": [
                    {
                        "row": 4294967295,
                        "reads": [{"index": 98, "word": 1}, {"index": 99, "word": 2}],
                        "policies": [
                            {
                                "policy": "robust",
                                "first": 1,
                                "count": 2,
                                "at": 110,
                                "at_in_chunk": True,
                                "scans": [[40, 201, 2]] * 10,
                            }
                        ],
                    }
                ],
            },
            {"layer": 7, "error": "not among the layers drawn"},
        ],
        "dump_policy": "Unchecked where robustBufferAccess2",
    }
    (cases / "thin-gradient.json").write_text(json.dumps(record))
    measure, failures = summary.summarize(
        label="lavapipe", cases=cases, shape=None, compile_lines=None
    )
    assert failures == []
    g = measure["gradient"]["thin-gradient"]["approximate"]
    assert g["gradient_c4"]["steps"]["list"] == (10.1, "gpu")
    assert g["gradient_c5"]["steps"]["list"] == (0.002, "gpu")
    assert (g["gradient_c5"]["same_frame"], g["gradient_c5"]["equals_core"]) == (
        True,
        True,
    )
    assert g["gradient_c0"]["same_frame"] is None
    assert g["gradient_c3"] == {"error": "lost"}
    assert measure["bounds"]["thin-gradient"]["approximate"]["c5"]["row_past"] == 0
    dumped = measure["dump"]["thin-gradient"]
    policy = dumped["layers"][0]["outside"][0]["policies"][0]
    assert (len(policy["scans"]), policy["scan_runs"]) == (8, 10)
    assert dumped["layers"][1] == {"layer": 7, "error": "not among the layers drawn"}
    md = summary.markdown(measure)
    assert "The gradient path cut short" in md
    assert "| thin-gradient | approximate | gradient_c5 |" in md
    assert "The bounds replay" in md
    assert (
        "| thin-gradient | approximate | c4 | 1 | 324 | 324 | 162 | 162 | 40 (0, 40, 72)"
        in md
    )
    assert "Layers as packed" in md
    assert "(of 10 runs)" in md
    assert "robustBufferAccess2" in md
