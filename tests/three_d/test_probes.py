"""The plot families' probes, drawn on the core: each check's closed form
holds on the core's frame, and each probe's frame is the core's alone, the
frame its stream draws with nothing drawn over it.
"""

from __future__ import annotations

import functools

import numpy as np
import pytest

from ..timeline.conftest import render
from .fixtures import core_frames, draw, scenes

pytest.importorskip("arachne_core")

SIZE = {"pixel_width": scenes.WIDTH, "pixel_height": scenes.HEIGHT}


@functools.cache
def _frames(probe: type, hide: tuple[str, ...] = ()) -> list[np.ndarray]:
    scene_class = scenes.twin(probe, hide) if hide else probe
    _, drawn = render(scene_class, scenes.FPS, draw_path="core", **SIZE)
    return drawn


def _cases():
    for probe in scenes.PROBES:
        for index, check in enumerate(probe.CHECKS):
            yield pytest.param(probe, check, id=f"{probe.NAME}-{index}")


@pytest.mark.parametrize(("probe", "check"), list(_cases()))
def test_each_check_of_each_probe_holds_on_the_core(probe, check):
    view = scenes.View(probe, lambda hide: _frames(probe, hide))
    failed = check.test(view)
    assert failed is None, f"{check.what}: {failed}"


@pytest.mark.parametrize("probe", scenes.PROBES, ids=lambda probe: probe.NAME)
def test_each_probe_is_the_core_s_frame_alone(probe):
    drawn = draw(probe, (scenes.WIDTH, scenes.HEIGHT), scenes.FPS)
    frames = core_frames(
        drawn, probe.INSTANTS, scenes.FPS, (scenes.WIDTH, scenes.HEIGHT)
    )
    assert len(frames) == len(probe.INSTANTS)
    for k, frame in zip(probe.INSTANTS, frames, strict=True):
        np.testing.assert_array_equal(frame, _frames(probe)[k])


def test_every_probe_has_a_name_of_its_own_and_checks():
    names = [probe.NAME for probe in scenes.PROBES]
    assert len(set(names)) == len(names)
    assert all(names)
    assert all(probe.CHECKS for probe in scenes.PROBES)


def test_the_crossing_check_fails_where_the_farther_edge_is_absent():
    probe = scenes.GraphDeclared

    def without_far(hide: tuple[str, ...]) -> list[np.ndarray]:
        return _frames(probe, tuple(sorted({*hide, "far"})))

    (crossing,) = [c for c in probe.CHECKS if "cross" in c.what]
    failed = crossing.test(scenes.View(probe, without_far))
    assert failed is not None
    assert "the farther edge alone draws" in failed
