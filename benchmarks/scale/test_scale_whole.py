"""The whole-frame mode on tiny scenes: each engine's frame from the scene's
state to pixels, timed in parts, written as JSON lines. CE's driver is run
here with Arachne standing in for ``manim``: the calls it makes are CE's.
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import sources
import whole

import arachne

SIZE = (64, 36)


def _row(frames, ids="1,2", **kwargs) -> list[dict]:
    out = io.StringIO()
    whole.row(frames, schedule=ids, out=out, **{"budget_s": 600.0, **kwargs})
    return [json.loads(line) for line in out.getvalue().splitlines()]


def _timed(lines):
    return [line for line in lines if line["kind"] == "frame" and not line["warmup"]]


@pytest.mark.parametrize("scene", ["arrows", "spheres"])
def test_ce_driver_times_the_camera_capture_in_parts(scene):
    frames = whole.CeFrames(scene, 6, size=SIZE, lib=arachne)
    lines = _row(frames)
    assert [line["kind"] for line in lines[:2]] == ["start", "built"]
    assert lines[0]["motion"] == whole.MOTION[scene]
    timed = _timed(lines)
    assert [t["frame"] for t in timed] == [1, 2]
    for line in timed:
        assert line["engine"] == "ce"
        assert line["scene"] == scene
        assert line["n"] == frames.source.count
        assert set(line["parts_s"]) == {"reset", "order", "paint"}
        assert sum(line["parts_s"].values()) == pytest.approx(line["whole_s"], rel=1e-6)
    assert lines[-1]["kind"] == "summary"
    assert lines[-1]["count"] == 2


def test_arachne_driver_draws_the_painters_frame():
    pytest.importorskip("arachne_core")
    from arachne.frame_ir.core_painter import CorePainter

    frames = whole.ArachneFrames("arrows", 16, size=SIZE, threads=1, light="ce")
    lines = _row(frames)
    timed = _timed(lines)
    assert [t["frame"] for t in timed] == [1, 2]
    parts = set(whole.ARACHNE_PARTS)
    for line in timed:
        assert line["engine"] == "arachne"
        assert set(line["parts_s"]) == parts
        assert line["parts_s"]["extract"] > 0
        assert line["parts_s"]["draw"] > 0
        assert sum(line["parts_s"].values()) == pytest.approx(line["whole_s"], rel=1e-6)
    # The timers change nothing: an untimed painter brought to the same
    # state draws the same pixels.
    with arachne.tempconfig({"pixel_width": SIZE[0], "pixel_height": SIZE[1]}):
        source = sources.build(arachne, "arrows", 16)
        painter = CorePainter(threads=1, light=None)
        for k in (0, 1, 2):
            source.set_state(k)
            pixels = painter.paint(
                source.camera, [("moving", source.mobjects)], t=Fraction(k, 15)
            )
    np.testing.assert_array_equal(frames.pixels, pixels)


def test_arachne_spheres_are_the_authored_record_its_apply_counted():
    pytest.importorskip("arachne_core")
    frames = whole.ArachneFrames("spheres", 6, size=SIZE, threads=1, light="ce")
    timed = _timed(_row(frames))
    assert [t["frame"] for t in timed] == [1, 2]
    for line in timed:
        assert set(line["parts_s"]) == {"read", "apply", "draw"}
        assert sum(line["parts_s"].values()) == pytest.approx(line["whole_s"], rel=1e-6)
    assert np.asarray(frames.pixels).shape[:2] == (SIZE[1], SIZE[0])


def test_the_budget_runs_from_the_launch_given():
    frames = whole.CeFrames("arrows", 4, size=SIZE, lib=arachne)
    lines = _row(frames, started_at=time.time() - 600.0)
    assert lines[0]["launched_s"] >= 600.0
    assert [line["kind"] for line in lines] == ["start", "built", "stop", "summary"]
    assert lines[-1]["count"] == 0


def test_nothing_numerical_loads_before_a_mode_has_chosen():
    # The whole-frame mode pins the process and imports its engine first:
    # Arachne's numeric policy is set as it loads, before NumPy.
    here = Path(whole.__file__).parent
    found = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, sys.argv[1]); import run, whole;"
            " print(sorted({'numpy', 'arachne', 'manim'} & set(sys.modules)))",
            str(here),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert found.stdout.strip() == "[]"
