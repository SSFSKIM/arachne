"""The measurement's comparison and summary on cases made here (`measure_compare.py`,
`measure_summary.py`): every expected case accounted for, another run's files ignored, presence
left untested a failure, every pixel past 1 of 255 kept, the kit's subset as declared.

    python -m pytest gpu/ci/test_measure.py
"""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_compare  # noqa: E402
import measure_summary  # noqa: E402

# Large enough that the control's object (9 pixels) lies under a cluster (0.02% of the frame).
W, H = 300, 200
LEAF = measure_compare.LEAF
RUN = "run-1"
STATS = {
    "fragments": 1000,
    "batches": 1,
    "discarded_batches": 0,
    "rounds": 1,
    "split_tiles": 0,
    "deepest": 2,
    "undecided": 0,
    "coverage": 0,
    "exact_relations": 0,
    "pool_records": 178481,
    "record_bytes": 48,
    "chunks": 1,
    "table_bytes": 10,
    "table_chunk_bytes": 10,
    "upload_s": 0.1,
    "draw_s": 0.2,
    "counting_s": 0.01,
    "binding_batches": [],
}

A = (1, 2, 2, 20, 20, (200, 0, 0))
B = (2, 15, 10, 25, 18, (0, 200, 0))
C = (3, 30, 3, 33, 6, (0, 0, 200))


def scene(objs):
    img = np.zeros((H, W, 4), np.uint8)
    img[..., 3] = 255
    rows = []
    for y in range(H):
        for x in range(W):
            here = [o for o in objs if o[1] <= x < o[3] and o[2] <= y < o[4]]
            for i, o in enumerate(here):
                shown = i == len(here) - 1
                above = any(p[0] != o[0] for p in here[i + 1 :])
                rows.append((x, y, o[0], 0, (1 if shown else 0) | (2 if above else 0)))
            if here:
                img[y, x, :3] = here[-1][5]
    return img, np.array(rows, dtype=LEAF)


def make_case(
    d: Path,
    name: str,
    group: str = "official",
    source: str = "x",
    run: str = RUN,
    approx_shift: int = 0,
    exact_flags: int = 0,
    control: bool = True,
    declared_outside: list[str] | None = None,
) -> None:
    core, core_leaves = scene([A, B, C])
    ctrl, ctrl_leaves = scene([A, B])
    core.tofile(d / f"{name}.core.rgba")
    core_leaves.tofile(d / f"{name}.core.leaves")
    approx = core.copy()
    if approx_shift:
        approx[:20, :, 0] = np.clip(
            approx[:20, :, 0].astype(int) + approx_shift, 0, 255
        )
    sides = {"exact": (core, core_leaves), "approximate": (approx, core_leaves)}
    if control:
        sides["control"] = (ctrl, ctrl_leaves)
    for side, (img, leaves) in sides.items():
        img.tofile(d / f"{name}.{side}.rgba")
        leaves.tofile(d / f"{name}.{side}.leaves")
        flags = np.zeros((H, W), np.uint8)
        if side == "exact" and exact_flags:
            flags.flat[:exact_flags] = 1
        flags.tofile(d / f"{name}.{side}.flags")
    np.array([1, 2, 3], "<u4").tofile(d / f"{name}.held")
    record = {
        "run": run,
        "name": name,
        "group": group,
        "source": source,
        "frame": 0,
        "size": [W, H],
        "threads": 2,
        "objects": 3,
        "groups": [],
        "declared": {
            "in_subset": not declared_outside,
            "outside": declared_outside or [],
        },
        "core": {
            "preparation_s": 0.5,
            "stages": [],
            "rasterize_s": 1.0,
            "whole_s": 1.5,
            "export_s": 0.1,
        },
        "arms": {
            arm: {
                "reported": {"wall_s": 0.4, "stats": STATS},
                "timings": [{"wall_s": 0.3, "stats": STATS}],
            }
            for arm in ("exact", "approximate")
        },
    }
    record["arms"]["exact"]["split_lap"] = {"wall_s": 0.3, "stats": STATS}
    if control:
        record["control"] = {"object": 3, "shown_pixels": 9, "stats": STATS}
    (d / f"{name}.json").write_text(json.dumps(record))


def manifest(
    d: Path,
    cases: list[tuple[str, str, bool]],
    run: str = RUN,
    only: list[str] | None = None,
) -> None:
    (d / "manifest.json").write_text(
        json.dumps(
            {
                "run": run,
                "arms": ["exact", "approximate"],
                "compare": True,
                "only": only or [],
                "cases": [{"name": n, "group": g, "control": c} for n, g, c in cases],
            }
        )
    )
    (d / "device.json").write_text(json.dumps({"run": run, "pin": {"adapter": "x"}}))


def summarise(d: Path) -> dict:
    return measure_summary.summarise(d, "test", "", 0.0)


def test_every_side_compared_is_accounted_and_no_stop(tmp_path):
    make_case(tmp_path, "official-x-0-300x200")
    measure_compare.main(str(tmp_path), "official-x-0-300x200")
    manifest(tmp_path, [("official-x-0-300x200", "official", True)])
    out = summarise(tmp_path)
    assert out["harness"]["failures"] == []
    states = out["harness"]["statuses"]["official-x-0-300x200"]
    assert {k: v["state"] for k, v in states.items()} == {
        "exact": "compared",
        "approximate": "compared",
        "control": "compared",
    }
    assert out["rules"]["2"]["stop_reading"] == "no stop: every expected frame compared"
    control = next(r for r in out["rules"]["2"]["rows"] if r["side"] == "control")
    assert control["control_as_stated"]
    assert control["predicted"]


def test_a_case_never_drawn_fails_and_the_stop_reads_unavailable(tmp_path):
    make_case(tmp_path, "official-x-0-300x200")
    measure_compare.main(str(tmp_path), "official-x-0-300x200")
    manifest(
        tmp_path,
        [
            ("official-x-0-300x200", "official", True),
            ("official-x-50-300x200", "official", False),
        ],
    )
    out = summarise(tmp_path)
    assert any(
        "official-x-50-300x200 exact: not run" in f for f in out["harness"]["failures"]
    )
    assert (
        out["rules"]["2"]["stop_reading"] == "no stop on compared frames; 1 unavailable"
    )


def test_another_runs_files_are_ignored(tmp_path):
    make_case(tmp_path, "official-x-0-300x200", run="an-older-run")
    measure_compare.main(str(tmp_path), "official-x-0-300x200")
    make_case(tmp_path, "official-y-0-300x200", run="an-older-run")
    manifest(tmp_path, [("official-x-0-300x200", "official", True)])
    out = summarise(tmp_path)
    assert out["cases"] == []
    assert any("not run" in f for f in out["harness"]["failures"])
    assert out["harness"]["ignored_files_of_no_case"] == ["official-y-0-300x200.json"]


def test_a_comparison_of_another_run_fails_the_side(tmp_path):
    make_case(tmp_path, "official-x-0-300x200")
    measure_compare.main(str(tmp_path), "official-x-0-300x200")
    path = tmp_path / "official-x-0-300x200.compare.json"
    stale = json.loads(path.read_text()) | {"run": "an-older-run"}
    path.write_text(json.dumps(stale))
    manifest(tmp_path, [("official-x-0-300x200", "official", True)])
    out = summarise(tmp_path)
    assert any("exact: failed: no comparison" in f for f in out["harness"]["failures"])


def test_presence_left_untested_is_a_failure(tmp_path):
    make_case(tmp_path, "official-x-0-300x200")
    measure_compare.main(str(tmp_path), "official-x-0-300x200")
    path = tmp_path / "official-x-0-300x200.compare.json"
    found = json.loads(path.read_text())
    found["exact"]["counts"]["presence_untested"] = 2
    path.write_text(json.dumps(found))
    manifest(tmp_path, [("official-x-0-300x200", "official", True)])
    out = summarise(tmp_path)
    assert any("presence untested 2" in f for f in out["harness"]["failures"])


def test_every_pixel_past_one_is_kept_losslessly(tmp_path):
    make_case(tmp_path, "official-x-0-300x200", approx_shift=5, exact_flags=3)
    measure_compare.main(str(tmp_path), "official-x-0-300x200")
    found = json.loads((tmp_path / "official-x-0-300x200.compare.json").read_text())
    approx = found["approximate"]["pixels"]
    assert approx["past_one"] == 20 * W
    kept = approx["lists"]
    assert kept["past_one"] == 20 * W
    assert "npz_base64" not in kept
    with np.load(tmp_path / kept["file"]) as z:
        index = z["past_one_index"]
        assert len(index) == 20 * W
        assert sorted(index.tolist()) == list(range(20 * W))
        assert (z["past_one_gap"] == 5).all()
    exact = found["exact"]["pixels"]["lists"]
    assert exact["flagged"] == 3
    with np.load(io.BytesIO(base64.b64decode(exact["npz_base64"]))) as z:
        assert z["flagged_index"].tolist() == [0, 1, 2]
    # The control's removed object: its pixels kept and carried.
    control = found["control"]["pixels"]["lists"]
    assert control["past_one"] == 9
    assert "npz_base64" in control


def test_the_kit_subset_is_the_declared_one(tmp_path):
    make_case(tmp_path, "kit-plain-0", group="kit", source="plain", control=False)
    make_case(
        tmp_path,
        "kit-paint-0",
        group="kit",
        source="paint",
        control=False,
        declared_outside=["4 point blocks"],
    )
    for name in ("kit-plain-0", "kit-paint-0"):
        measure_compare.main(str(tmp_path), name)
    manifest(tmp_path, [("kit-plain-0", "kit", False), ("kit-paint-0", "kit", False)])
    out = summarise(tmp_path)
    r1 = out["rules"]["1"]
    assert r1["subset"] == ["plain"]
    assert r1["outside_subset"] == {"paint": ["4 point blocks"]}
    assert r1["subset at its own size (rule 1's reading)"]["frames"] == 1
    assert (
        r1["every kit fixture drawn, at its own size (not rule 1's reading)"]["frames"]
        == 2
    )
    counted = {r["case"]: r["counted"] for r in out["rules"]["2"]["rows"]}
    assert counted == {"kit-plain-0": True, "kit-paint-0": False}


def edit_record(d: Path, name: str, change) -> None:
    path = d / f"{name}.json"
    record = json.loads(path.read_text())
    change(record)
    path.write_text(json.dumps(record))


def test_a_device_error_is_a_failure_not_a_refusal(tmp_path):
    make_case(tmp_path, "official-x-0-300x200")

    def lost(record):
        record["arms"]["exact"] = {"error": "the device failed: lost", "wall_s": 1.0}

    edit_record(tmp_path, "official-x-0-300x200", lost)
    measure_compare.main(str(tmp_path), "official-x-0-300x200")
    manifest(tmp_path, [("official-x-0-300x200", "official", True)])
    out = summarise(tmp_path)
    state = out["harness"]["statuses"]["official-x-0-300x200"]["exact"]
    assert state == {"state": "failed", "why": "the device failed: lost"}
    assert any(
        "exact: failed: the device failed" in f for f in out["harness"]["failures"]
    )
    assert (
        out["rules"]["2"]["stop_reading"] == "no stop on compared frames; 1 unavailable"
    )


def test_a_typed_refusal_is_no_failure(tmp_path):
    make_case(tmp_path, "official-x-0-300x200", control=False)

    def refused(record):
        for arm in ("exact", "approximate"):
            record["arms"][arm] = {"refused": "render.unsupported: deep", "wall_s": 1.0}

    edit_record(tmp_path, "official-x-0-300x200", refused)
    manifest(tmp_path, [("official-x-0-300x200", "official", False)])
    out = summarise(tmp_path)
    assert out["harness"]["failures"] == []
    states = out["harness"]["statuses"]["official-x-0-300x200"]
    assert states["exact"]["state"] == "refused"


def test_a_failed_extra_lap_is_a_failure(tmp_path):
    make_case(tmp_path, "official-x-0-300x200")

    def split_failed(record):
        record["arms"]["exact"]["split_lap"] = {"error": "the device failed: lost"}

    edit_record(tmp_path, "official-x-0-300x200", split_failed)
    measure_compare.main(str(tmp_path), "official-x-0-300x200")
    manifest(tmp_path, [("official-x-0-300x200", "official", True)])
    out = summarise(tmp_path)
    assert any("the split lap failed" in f for f in out["harness"]["failures"])


def test_a_conservative_device_error_is_a_failure_and_an_absence_is_not(tmp_path):
    make_case(tmp_path, "official-x-0-300x200")
    measure_compare.main(str(tmp_path), "official-x-0-300x200")
    manifest(tmp_path, [("official-x-0-300x200", "official", True)])
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"conservative": True}))

    def with_triangles(reading):
        def change(record):
            record["core"]["rows"] = {"triangles": 2}
            record["conservative"] = reading

        return change

    absent = {"unavailable": "the adapter does not offer CONSERVATIVE_RASTERIZATION"}
    edit_record(tmp_path, "official-x-0-300x200", with_triangles(absent))
    assert summarise(tmp_path)["harness"]["failures"] == []
    edit_record(tmp_path, "official-x-0-300x200", with_triangles({"error": "lost"}))
    failures = summarise(tmp_path)["harness"]["failures"]
    assert any("conservative bench device failed" in f for f in failures)
    unreconciled = {
        "box_pixels": 10,
        "boxes": {"fragments": 9, "laps_s": [0.1]},
        "conservative": {"fragments": 8, "laps_s": [0.1]},
        "plain": {"fragments": 6, "laps_s": [0.1]},
        "triangles": 2,
    }
    edit_record(tmp_path, "official-x-0-300x200", with_triangles(unreconciled))
    failures = summarise(tmp_path)["harness"]["failures"]
    assert any("do not reconcile" in f for f in failures)


def test_an_unmatched_only_measures_nothing_and_fails(tmp_path):
    manifest(tmp_path, [], only=["official-nope"])
    out = summarise(tmp_path)
    assert (
        "--only official-nope matches no case of this run" in out["harness"]["failures"]
    )
    assert any("names no case" in f for f in out["harness"]["failures"])


RANK = {
    "calls": 17,
    "one_order": 16,
    "picks": 512,
    "scans": 23511562,
    "fallbacks": 0,
    "cycle_exits": 0,
    "traced_resolve": 3,
    "same_frame": True,
}


def bound_case(d: Path, source: str, timings: list[float], rank=RANK) -> str:
    """A drawn `--bound-cost` case: its timed draws, its timed reported draws, and its deep
    pixel's ranks counted by an untimed trace.
    """
    name = f"bound-{source}"
    make_case(d, name, group="bound", source=source, control=False)

    def drawn(record):
        for arm in ("exact", "approximate"):
            a = record["arms"][arm]
            a["reported"]["wall_s"] = 9.0
            a["timings"] = [
                {"wall_s": t, "stats": STATS | {"draw_s": t / 2}} for t in timings
            ]
            a["reported_timings"] = [{"wall_s": 2 * t, "stats": STATS} for t in timings]
            a["deep_pixel"] = {
                "x": 32,
                "y": 32,
                "core_leaves": 512,
                "resolve": 3,
                "crossing": False,
            }
            if rank is not None:
                a["deep_pixel"]["rank"] = rank

    edit_record(d, name, drawn)
    measure_compare.main(str(d), name)
    return name


def test_a_bound_case_is_summarised_from_its_timed_draws(tmp_path):
    ordinary = bound_case(tmp_path, "tile-ordinary", [0.2, 0.25, 0.3])
    weak = bound_case(tmp_path, "pixel-alone-weak-512", [0.5, 0.9, 0.7])
    manifest(tmp_path, [(ordinary, "bound", False), (weak, "bound", False)])
    out = summarise(tmp_path)
    assert out["harness"]["failures"] == []
    row = out["rules"]["bound"]["rows"]["pixel-alone-weak-512"]
    # The reported first draw (9 s) is none of the timed draws.
    assert row["frame_s"] == 0.7
    assert row["draw_s"] == 0.35
    assert row["reported_frame_s"] == 1.4
    assert row["to_ordinary"] == pytest.approx(0.7 / 0.25)
    assert row["deep_pixel"]["rank"]["picks"] == 512
    text = measure_summary._markdown(out)
    assert "## The loop bound's price" in text
    assert "17, 16, 512, 23511562, 0, 0" in text


def test_a_bound_case_without_its_counted_ranks_or_its_reported_laps_fails(tmp_path):
    name = bound_case(tmp_path, "tile-deep-fan-512", [0.4])
    manifest(tmp_path, [(name, "bound", False)])
    assert summarise(tmp_path)["harness"]["failures"] == []

    def no_rank(record):
        del record["arms"]["exact"]["deep_pixel"]["rank"]

    edit_record(tmp_path, name, no_rank)
    failures = summarise(tmp_path)["harness"]["failures"]
    assert any("exact: the deep pixel's ranks were not counted" in f for f in failures)

    def rank_error(record):
        record["arms"]["exact"]["deep_pixel"]["rank"] = {"error": "lost"}

    edit_record(tmp_path, name, rank_error)
    failures = summarise(tmp_path)["harness"]["failures"]
    assert any("the deep pixel's trace failed: lost" in f for f in failures)

    def rank_refused(record):
        record["arms"]["exact"]["deep_pixel"]["rank"] = {
            "refused": "render.unsupported: x"
        }

    edit_record(tmp_path, name, rank_refused)
    assert summarise(tmp_path)["harness"]["failures"] == []

    def no_deep_pixel(record):
        record["arms"]["exact"]["deep_pixel"] = None

    edit_record(tmp_path, name, no_deep_pixel)
    failures = summarise(tmp_path)["harness"]["failures"]
    assert any("exact: no deep pixel" in f for f in failures)

    def lap_failed(record):
        record["arms"]["exact"]["deep_pixel"] = {"rank": RANK}
        record["arms"]["exact"]["reported_timings"] = [{"error": "lost"}]

    edit_record(tmp_path, name, lap_failed)
    failures = summarise(tmp_path)["harness"]["failures"]
    assert any("a timed reported lap failed: lost" in f for f in failures)


def test_a_bound_case_not_run_fails(tmp_path):
    manifest(tmp_path, [("bound-tile-ordinary", "bound", False)])
    failures = summarise(tmp_path)["harness"]["failures"]
    assert any(f.startswith("bound-tile-ordinary exact: not run") for f in failures)


def test_a_depth_probe_asked_for_and_missing_or_failed_is_a_failure(tmp_path):
    make_case(tmp_path, "official-x-0-300x200", control=False)
    measure_compare.main(str(tmp_path), "official-x-0-300x200")
    manifest(tmp_path, [("official-x-0-300x200", "official", False)])
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | {"depth_probe": True}))
    failures = summarise(tmp_path)["harness"]["failures"]
    assert any("the depth probe did not run" in f for f in failures)

    def probe(reading):
        def change(record):
            record["depth_probe"] = reading

        return change

    edit_record(tmp_path, "official-x-0-300x200", probe({"depth": 2, "error": "lost"}))
    failures = summarise(tmp_path)["harness"]["failures"]
    assert any("the depth probe failed: lost" in f for f in failures)
    measured = {
        "depth": 2,
        "probe": {"depth": 2, "median_s": 0.09, "times_s": [0.09]},
        "reference": {"depth": 1, "median_s": 0.04, "times_s": [0.04]},
    }
    edit_record(tmp_path, "official-x-0-300x200", probe(measured))
    out = summarise(tmp_path)
    assert out["harness"]["failures"] == []
    row = out["rules"]["5"]["streams"]["x"]["frames"][0]
    assert row["depth_probe"] == {"depth": 2, "probe_s": 0.09, "reference_s": 0.04}
    assert "| 0.090 | 0.040 |" in measure_summary._markdown(out)


def test_markdown_renders(tmp_path):
    make_case(tmp_path, "official-x-0-300x200")
    measure_compare.main(str(tmp_path), "official-x-0-300x200")
    manifest(tmp_path, [("official-x-0-300x200", "official", True)])
    text = measure_summary._markdown(summarise(tmp_path))
    assert "no stop: every expected frame compared" in text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
