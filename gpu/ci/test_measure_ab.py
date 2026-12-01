"""The A/B pairing (measure_ab.py) on runs written here: a ratio only for a pair drawn and passing
in every round of both sides; a partial, refused or failing pair marked and given no ratio; a
missing run or case makes the pairing exit non-zero.

Runs under pytest or alone (``python3 gpu/ci/test_measure_ab.py``), with the standard library only.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

CI = Path(__file__).resolve().parent
sys.path.insert(0, str(CI))
from measure_ab import pair  # noqa: E402

CASE = "official-arrows-0-1920x1080"


def run(
    root: Path, side: str, round_: int, cases: dict[str, dict] | None = None
) -> None:
    d = root / f"{side}-{round_}"
    d.mkdir(parents=True)
    (d / "device.json").write_text("{}")
    for name, case in (cases if cases is not None else {CASE: drawn(10.0)}).items():
        (d / f"{name}.json").write_text(json.dumps({"name": name} | case["record"]))
        if case["compare"] is not None:
            (d / f"{name}.compare.json").write_text(json.dumps(case["compare"]))


def drawn(seconds: float, verdict: str = "pass", past_one: int = 0) -> dict:
    return {
        "record": {
            "core": {"rasterize_s": 1.0},
            "arms": {
                "exact": {
                    "reported": {"stats": {"batches": 7}},
                    "timings": [{"wall_s": seconds}],
                }
            },
        },
        "compare": {"exact": {"verdict": verdict, "pixels": {"past_one": past_one}}},
    }


def four(root: Path, head: dict | None = None) -> None:
    for round_ in (1, 2):
        run(root, "base", round_, {CASE: drawn(10.0)})
        run(root, "head", round_, head if head is not None else {CASE: drawn(11.0)})


def test_a_matched_passing_pair_gets_its_ratio() -> None:
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        four(root)
        out, complete = pair(root)
        assert complete
        [row] = out["rows"]
        assert row["matched"]
        assert abs(row["head_over_base"] - 1.1) < 1e-12


def test_a_failing_or_refused_pair_is_marked_and_has_no_ratio() -> None:
    for head in (
        {CASE: drawn(11.0, verdict="block")},
        {CASE: drawn(11.0, past_one=3)},
        {
            CASE: {
                "record": {"arms": {"exact": {"refused": "render.unsupported: x"}}},
                "compare": None,
            }
        },
        {CASE: {"record": {"error": "the core's draw failed"}, "compare": None}},
    ):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            four(root, head)
            out, complete = pair(root)
            [row] = out["rows"]
            assert complete, "every run and case is present"
            assert not row["matched"]
            assert row["head_over_base"] is None
            assert row["problems"], row


def test_a_missing_case_or_round_is_incomplete_and_exits_non_zero() -> None:
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        run(root, "base", 1)
        run(root, "head", 1)
        run(root, "base", 2)
        run(root, "head", 2, {})
        out, complete = pair(root)
        assert not complete
        assert out["rows"][0]["head_over_base"] is None
        assert "missing from head-2" in out["rows"][0]["problems"]
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        run(root, "base", 1)
        run(root, "head", 1)
        run(root, "base", 2)
        out, complete = pair(root)
        assert not complete
        assert out["missing_runs"] == ["head-2"]
        result = subprocess.run(
            [
                sys.executable,
                str(CI / "measure_ab.py"),
                str(root),
                str(root / "ab.json"),
                str(root / "ab.md"),
                "--base",
                "a" * 40,
                "--head",
                "b" * 40,
            ],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 1, result
        assert "INCOMPLETE" in (root / "ab.md").read_text()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok {name}")
