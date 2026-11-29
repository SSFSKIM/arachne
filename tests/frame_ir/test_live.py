"""Live frames in XF: a scene drawn as it runs is described from what the
camera's own capture consumed, drawn back by Cairo byte for byte, and its
code runs exactly as often as on the direct path.
"""

from __future__ import annotations

import contextlib
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from arachne import config
from arachne.frame_ir import live as live_module
from arachne.frame_ir.extract import Unable
from arachne.session import Session
from arachne.timeline import admission

from ..timeline.conftest import render
from . import scenes
from .painters_kept import keep_painters

pytest.importorskip("arachne_core")

FPS = 15
MEDIUM = {"pixel_width": 192, "pixel_height": 108}


@pytest.fixture
def painters(monkeypatch):
    """Every live painter made while the test runs."""
    made: list[live_module.LivePainter] = []
    original = live_module.LivePainter.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        made.append(self)

    monkeypatch.setattr(live_module.LivePainter, "__init__", init)
    return made


def _both_ways(scene_class, painters):
    scenes.CountedFill.calls = 0
    scene, direct = render(scene_class, FPS, **MEDIUM)
    direct_calls = scenes.CountedFill.calls
    painters.clear()
    scenes.CountedFill.calls = 0
    described_scene, described = render(
        scene_class, FPS, draw_path="ir_cairo", **MEDIUM
    )
    return (scene, direct, direct_calls), (described_scene, described)


@pytest.mark.parametrize("scene_class", scenes.LIVE_SCENES, ids=lambda c: c.__name__)
def test_a_live_scene_drawn_from_xf_is_byte_identical(scene_class, painters):
    (scene, direct, _), (described_scene, described) = _both_ways(scene_class, painters)
    assert described_scene.timeline.record.refusal is not None, "drawn live"
    assert len(direct) == len(described) > 0
    for index, (a, b) in enumerate(zip(direct, described, strict=True)):
        np.testing.assert_array_equal(a, b, err_msg=f"frame {index}")
    # Each capture described (a held wait's frames are its one capture).
    assert sum(p.captures for p in painters) > 0
    assert sum(p.differing for p in painters) == 0


def test_a_live_override_runs_as_often_as_on_the_direct_path(painters):
    (_, _, direct_calls), _ = _both_ways(scenes.LiveCounted, painters)
    assert direct_calls > 0
    assert scenes.CountedFill.calls == direct_calls


def test_a_mapping_camera_records_the_mapped_points(painters, monkeypatch):
    keep_painters(monkeypatch)
    from arachne.frame_ir.painter import IrCairoPainter

    monkeypatch.setattr(IrCairoPainter, "keep_all", True)
    _, (scene, _) = _both_ways(scenes.LiveMapped, painters)
    camera = scene.renderer.camera
    painter = live_module.live_painter(camera)
    assert painter is not None
    deltas = painter.painter(camera).deltas
    shapes = {shape.key: shape.data for d in deltas for shape in d.upload}
    clouds = [r for d in deltas for _, r in d.set if r.kind == "points"]
    # The closing wait draws the cloud where it ends, mapped.
    cloud = scene.mobjects[0].points
    mapped = np.apply_along_axis(camera.mapping_func, 1, cloud)
    assert not np.array_equal(mapped, cloud)
    assert any(np.array_equal(shapes[r.fields["shape"]], mapped) for r in clouds)


@pytest.mark.parametrize("draw", [True, False])
def test_what_live_drawing_puts_on_the_camera_is_no_replaced_method(draw):
    from arachne.camera.mapping_camera import MappingCamera
    from arachne.timeline.camera_code import replaced_methods

    camera = MappingCamera()
    with live_module.LivePainter(draw=draw).around(camera, Fraction(0)):
        assert {"capture_mobjects", "points_to_pixel_coords"} <= set(vars(camera))
        assert draw or "get_cairo_context" in vars(camera)
        assert replaced_methods(camera) == ()
    assert "capture_mobjects" not in vars(camera)


def test_a_live_frame_carries_the_scene_instant_it_draws(painters, monkeypatch):
    from arachne.frame_ir.painter import IrCairoPainter

    keep_painters(monkeypatch)
    monkeypatch.setattr(IrCairoPainter, "keep_all", True)
    render(scenes.LiveOverride, FPS, draw_path="ir_cairo", **MEDIUM)
    instants = [
        d.t for p in painters for _, ir in p._painters.values() for d in ir.deltas
    ]
    # On the frame grid, in order, through the 0.4 s play: never a count.
    assert len(set(instants)) > 2, instants
    assert instants == sorted(instants), instants
    assert all((t * FPS).denominator == 1 for t in instants)
    assert 0 < instants[-1] <= Fraction(2, 5)


@pytest.mark.parametrize(
    "scene_class",
    [scenes.LiveCounted, *scenes.MOVED_CENTRE_LIVE],
    ids=lambda c: c.__name__,
)
def test_without_drawing_the_capture_describes_the_same_frames(
    scene_class, painters, monkeypatch
):
    """The core path's capture: Cairo's calls go nowhere, the scene's code
    still runs as often, CE's context still freezes its centre, and the
    frames drawn from XF are the same.
    """
    original = live_module.LivePainter.__init__

    def quiet(self, *, draw=True, **kwargs):
        original(self, draw=False, **kwargs)

    monkeypatch.setattr(live_module.LivePainter, "__init__", quiet)
    (_, direct, direct_calls), (_, described) = _both_ways(scene_class, painters)
    assert scenes.CountedFill.calls == direct_calls
    assert len(direct) == len(described) > 0
    for index, (a, b) in enumerate(zip(direct, described, strict=True)):
        np.testing.assert_array_equal(a, b, err_msg=f"frame {index}")


def test_a_read_the_record_would_answer_otherwise_is_unable():
    with pytest.raises(Unable, match="render.unable: a SplitAlone's"):
        render(scenes.LiveUnstated, FPS, draw_path="ir_cairo", **MEDIUM)


@pytest.fixture
def entries(monkeypatch):
    """Each live draw's instant, the draw path the configuration holds then,
    and the live painter it draws through (``None`` on Cairo).
    """
    seen: list[tuple[Fraction, str, live_module.LivePainter | None]] = []
    original = live_module.live

    @contextlib.contextmanager
    def observed(camera, t, draw_path=None, play=None, **kwargs):
        with original(camera, t, draw_path, play, **kwargs) as painter:
            seen.append((t, config.draw_path, painter))
            yield painter

    monkeypatch.setattr(live_module, "live", observed)
    return seen


def _answered_past_the_end(entries) -> None:
    """A forward run of a session opened on ``ir_cairo``, in a process on
    Cairo, answers an instant after the script ended: its play's frames are
    drawn as the scene runs, and the scene as the script left it after.
    """
    assert config.draw_path == "cairo"
    admission.DEMOTED.clear()
    session = Session.open(
        Path(scenes.__file__),
        "LiveOverride",
        config={**MEDIUM, "frame_rate": FPS, "draw_path": "ir_cairo"},
    )
    try:
        assert session.record.refusal is not None, "drawn live"
        entries.clear()
        (answer,) = session.answers([Fraction(1)])
    finally:
        session.close()
        admission.DEMOTED.clear()
    assert answer.state.answer == "forward"
    assert entries[-1][0] == Fraction(2, 5), "the scene as the script left it"


def test_a_forward_run_draws_past_the_script_s_end_on_the_session_s_path(entries):
    _answered_past_the_end(entries)
    assert [path for _, path, _ in entries] == ["ir_cairo"] * len(entries)


def test_a_forward_run_draws_its_frames_and_the_end_through_one_painter(entries):
    _answered_past_the_end(entries)
    assert all(painter is not None for _, _, painter in entries)
    assert len({id(painter) for _, _, painter in entries}) == 1
