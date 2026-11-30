"""A render waits for its scene's record to be complete, chooses the route
from it, and only then looks its plays up in the cache and draws them; an
execution that drew sooner is live for the rest of the render, and a
GPU-only capability in it is refused. These run on a host with no GPU, or
one whose device draws nothing (the drawing on a device is
``test_gpu_render.py``'s).
"""

from __future__ import annotations

import json
import os
import pickle
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from arachne import Scene, Square, config
from arachne.camera import camera as camera_module
from arachne.compose import device
from arachne.compose.session import Route
from arachne.renderer.cairo_renderer import CairoRenderer
from arachne.routing import GpuLive, GpuRequired
from arachne.scene.scene_file_writer import SceneFileWriter
from arachne.server import render as server_render
from arachne.server.dispatch import _error_answer
from arachne.session import Session
from arachne.timeline.camera_code import drawn_cameras

from .compose_scenes import (
    BLUR_LATER,
    PICTURES,
    BlurredLater,
    BlurredLaterTornDown,
    CachingTurnedOn,
    CameraChosenInSetupThenBlur,
    CameraCodeAfterTheLastPlay,
    CameraCodeMidScript,
    CameraImageGotThenBlur,
    CameraReplacedThenBlur,
    CameraSwappedMidScript,
    DeclaredUnseen,
    DisplayEntryReplaced,
    DisplayPatchedAndLeft,
    FrameGot,
    FrameGotThenBlur,
    FrameReadFirstThenBlur,
    FrameReadThenBlur,
    FrameWrittenThenBlur,
    LiveThenAgain,
    PlainEntryCodePatched,
    Sectioned,
    SkippedCentreSnapshotThenBlur,
    SkippedStaticFrameGotThenBlur,
    TornDown,
    TornDownAfterOnePlay,
    ZoomedPictureReadThenBlur,
)
from .conftest import (
    PIN,
    SCENES,
    SMALL,
    clear,
    config_of,
    render,
    run_child,
    snapshot,
)


def test_with_no_gpu_a_late_blur_is_refused_after_a_real_cpu_hit_with_nothing_touched(
    tmp_path, monkeypatch, no_gpu, calls
):
    """The pinned test, on a host with no GPU. With the switch off the scene
    renders twice, the second time taking its first play from the cache;
    with it on, the render is refused before anything is looked up, drawn
    or written, and the cache and the earlier movie are as they were; its
    lint and its states answer.
    """
    media = tmp_path / "media"
    monkeypatch.delenv(BLUR_LATER, raising=False)
    render(BlurredLater, media)
    first = [key for key, _ in calls["lookups"]]
    clear(calls)
    render(BlurredLater, media)
    # The CPU hit is real: the first play, under the same key, from the cache.
    assert calls["lookups"][0] == [first[0], True]
    before = snapshot(media)
    assert any(name.endswith("BlurredLater.mp4") for name in before)
    assert any("partial_movie_files" in name for name in before)

    monkeypatch.setenv(BLUR_LATER, "1")
    clear(calls)
    with pytest.raises(GpuRequired) as refused:
        render(BlurredLater, media)
    assert refused.value.finding.detail["play"] == 1
    assert calls == {"lookups": [], "drawings": [], "written": []}
    assert snapshot(media) == before

    session = Session.open(SCENES, "BlurredLater", config=SMALL)
    try:
        assert session.route == "gpu"
        session.lint()
        session.state_at(Fraction(1, 2))
    finally:
        session.close()


def test_with_caching_on_nothing_is_looked_up_before_the_last_play_has_run(
    tmp_path, monkeypatch, calls
):
    """One process, caching on: every look-up comes once the script has run
    its last play, in the order the plays were called.
    """
    played: list[int] = []
    play = CairoRenderer.play

    def counted(self, scene, *args, **kwargs):
        play(self, scene, *args, **kwargs)
        played.append(self.num_plays)

    seen: list[int] = []
    is_already_cached = SceneFileWriter.is_already_cached

    def looked_up(self, key):
        seen.append(len(played))
        return is_already_cached(self, key)

    monkeypatch.setattr(CairoRenderer, "play", counted)
    monkeypatch.setattr(SceneFileWriter, "is_already_cached", looked_up)
    assert not config.disable_caching
    assert config.render_workers == 1
    render(DeclaredUnseen, tmp_path / "media")
    assert len(played) == 4
    assert seen == [4, 4, 4, 4]


def test_a_cpu_scene_s_keys_are_the_ones_its_plays_were_called_with(tmp_path):
    """The cpu route adds nothing to a key: each play's key is the one
    computed as the script called it, which a render before record-first
    drawing used too.
    """
    with config_of(tmp_path):
        scene = Sectioned()
        scene.render()
    record = scene._arachne_timeline.record
    keys = scene.renderer.animations_hashes
    assert keys == [play.cache_key for play in record.plays]
    assert all(key is not None and "gpu" not in key for key in keys)


def test_a_play_keeps_the_section_it_was_called_in(tmp_path):
    with config_of(tmp_path, save_sections=True):
        scene = Sectioned()
        scene.render()
    writer = scene.renderer.file_writer
    planned = [
        str(writer.output_plan.segment_path(key))
        for key in scene.renderer.animations_hashes
    ]
    sections = [s for s in writer.sections if not s.is_empty()]
    assert [s.name for s in sections] == ["autocreated", "second"]
    assert [s.partial_movie_files for s in sections] == [planned[:1], planned[1:]]
    found = snapshot(tmp_path / "media")
    assert sum(name.endswith(".mp4") and "/sections/" in name for name in found) == 2


@pytest.mark.parametrize(
    ("scene", "cause"),
    [
        (FrameGotThenBlur, "reads a frame"),
        (SkippedStaticFrameGotThenBlur, "reads a frame"),
        (CameraImageGotThenBlur, "reads its camera's picture"),
        (FrameWrittenThenBlur, "writes a frame"),
        (FrameReadThenBlur, "reads a frame"),
        (FrameReadFirstThenBlur, "reads a frame"),
        (SkippedCentreSnapshotThenBlur, "reads a frame"),
        (ZoomedPictureReadThenBlur, "reads its camera's picture"),
        (CameraReplacedThenBlur, "replaced the renderer's camera"),
    ],
)
@pytest.mark.parametrize("host", ["no_gpu", "a_gpu"])
def test_a_scene_that_drew_early_is_refused_live_for_a_later_blur_leaving_nothing(
    tmp_path, request, host, scene, cause
):
    """Its script used pixels drawn before its record was complete: the
    execution is live, and the blur its last play shows is refused on every
    host, though what drew early ended long before.
    """
    request.getfixturevalue(host)
    media = tmp_path / "media"
    with pytest.raises(GpuLive) as refused:
        render(scene, media)
    assert cause in refused.value.cause
    assert snapshot(media) == {}


def test_a_ranged_render_executes_the_rest_of_its_script_and_outputs_its_range(
    tmp_path, monkeypatch, calls
):
    monkeypatch.delenv(BLUR_LATER, raising=False)
    with config_of(tmp_path):
        config.from_animation_number = 0
        config.upto_animation_number = 0
        scene = BlurredLater()
        scene.render()
    # Both plays ran; only the first has a segment, and was drawn.
    assert scene.renderer.num_plays == 2
    assert scene.renderer.animations_hashes[1] is None
    assert len(scene._arachne_timeline.record.plays) == 2
    assert [key for key, _ in calls["lookups"]] == scene.renderer.animations_hashes[:1]


def _still(scene) -> np.ndarray:
    return np.asarray(Image.open(scene.renderer.file_writer.final_file_path))


@pytest.mark.parametrize("draw_path", ["cairo", "core"])
def test_a_still_of_a_range_is_the_scene_torn_down_where_the_range_ends(
    tmp_path, draw_path
):
    """The script ends at the range's last play, tear_down runs on what it
    left, then the still is taken: the still of the whole of a script that
    ends there.
    """
    drawn_before = 0
    if draw_path == "core":
        pytest.importorskip("arachne_core")
        from arachne.frame_ir.core_painter import CorePainter

        drawn_before = CorePainter.drawn_total
    with config_of(tmp_path / "ranged", format="png", draw_path=draw_path):
        config.from_animation_number = 0
        config.upto_animation_number = 0
        ranged = TornDown()
        ranged.render()
    with config_of(tmp_path / "alone", format="png", draw_path=draw_path):
        alone = TornDownAfterOnePlay()
        alone.render()
    assert ranged.renderer.num_plays == 1
    assert np.array_equal(_still(ranged), _still(alone))
    if draw_path == "core":
        # Drawn on the core, not on Cairo after a fallback.
        assert CorePainter.drawn_total > drawn_before


def test_with_no_gpu_a_still_of_a_range_before_the_blur_is_drawn_on_the_cpu(
    tmp_path, monkeypatch, no_gpu
):
    """A ranged still routes from its own record, the prefix it shows: the
    blur after it is no part of it, and nothing is refused.
    """
    monkeypatch.setenv(BLUR_LATER, "1")
    with config_of(tmp_path, format="png"):
        config.from_animation_number = 0
        config.upto_animation_number = 0
        scene = BlurredLaterTornDown()
        scene.render()
    assert scene.renderer._route.name == "cpu"
    assert scene.renderer._live is None
    assert Path(scene.renderer.file_writer.final_file_path).is_file()


def test_with_no_gpu_a_still_of_a_range_holding_the_blur_is_refused(
    tmp_path, monkeypatch, no_gpu, calls
):
    """The blur inside the range: the still's record holds it, and is drawn
    on the gpu route, which a host with no GPU refuses.
    """
    monkeypatch.setenv(BLUR_LATER, "1")
    media = tmp_path / "media"
    with config_of(tmp_path, format="png"):
        config.from_animation_number = 0
        config.upto_animation_number = 1
        with pytest.raises(GpuRequired):
            BlurredLaterTornDown().render()
    assert calls["drawings"] == []
    assert snapshot(media) == {}


def test_with_no_gpu_a_ranged_render_ending_before_the_blur_is_refused(
    tmp_path, monkeypatch, no_gpu, calls
):
    """The range holds no capability; the complete record does."""
    monkeypatch.setenv(BLUR_LATER, "1")
    media = tmp_path / "media"
    with config_of(tmp_path):
        config.from_animation_number = 0
        config.upto_animation_number = 0
        with pytest.raises(GpuRequired):
            BlurredLater().render()
    assert calls == {"lookups": [], "drawings": [], "written": []}
    assert snapshot(media) == {}


def test_an_execution_again_resumes_the_render_s_live_flag_and_carried_route(
    tmp_path,
):
    """The scene executed again through the manager, its renderer made anew:
    the execution again draws live from its first play though it reads no
    frame, and ends at the range the carried route asks for.
    """
    route = Route("cpu", {})
    LiveThenAgain.again = True
    with config_of(tmp_path):
        config.upto_animation_number = 1
        scene = LiveThenAgain()
        first = scene.renderer
        scene.renderer.carry(route)
        scene.render()
    renderer = scene.renderer
    assert renderer is not first
    assert renderer._live == "the scene's code reads a frame"
    assert renderer._carried is route
    # The range's last play ended the script: the third never ran.
    assert renderer.num_plays == 2
    assert len(scene._arachne_timeline.record.plays) == 2


def test_a_renderer_renewed_for_another_scene_draws_it_as_a_render_of_its_own(
    tmp_path, calls
):
    """A renderer that drew one scene live and carried a route, renewed and
    given to another scene, begins that render with nothing of the first's:
    its plays wait for the record, on the route of its own record, and are
    looked up once the script has ended.
    """
    with config_of(tmp_path / "first"):
        renderer = CairoRenderer()
        FrameGot(renderer=renderer).render()
    assert renderer._live is not None
    renderer.carry(Route("gpu", {}))
    clear(calls)
    with config_of(tmp_path / "second", disable_caching=True):
        renderer.renew()
        scene = Sectioned(renderer=renderer)
        assert (renderer._live, renderer._carried) == (None, None)
        scene.render()
    assert renderer._live is None
    assert renderer._route.name == "cpu"
    assert [key for key, _ in calls["lookups"]] == renderer.animations_hashes


def test_a_read_of_a_camera_the_scene_s_camera_paints_into_draws_the_plays_first(
    tmp_path, no_gpu
):
    """The zoomed camera's picture is painted by the scene's camera as it
    draws: read while the play waits, the play is drawn first, and the
    picture read shows the dot.
    """
    PICTURES.clear()
    with pytest.raises(GpuLive):
        render(ZoomedPictureReadThenBlur, tmp_path / "media")
    picture = PICTURES["ZoomedPictureReadThenBlur"]
    assert picture[..., :3].max() > 0


class _NoPlays(Scene):
    def construct(self):
        self.add(Square())


@pytest.mark.parametrize(
    ("scene", "options", "error"),
    [
        (BlurredLater, {}, GpuRequired),
        (FrameGotThenBlur, {}, GpuLive),
        (_NoPlays, {"format": "mp4"}, RuntimeError),
    ],
    ids=["no device", "live", "no play for a movie"],
)
def test_a_render_refused_as_its_script_ends_leaves_no_camera_told_to_draw(
    tmp_path, monkeypatch, no_gpu, calls, scene, options, error
):
    """Whatever ends it, once the script has ended a read of the kept
    scene's camera draws nothing, changes nothing and raises nothing.
    """
    monkeypatch.setenv(BLUR_LATER, "1")
    with config_of(tmp_path, **options):
        made = scene()
        with pytest.raises(error):
            made.render()
        renderer = made.renderer
        state = (renderer._live, renderer._route, renderer.num_plays)
        clear(calls)
        made.camera.pixel_array  # noqa: B018 (the read is the test)
        made.camera.get_image()
    told = camera_module._picture_reads
    assert not [c for c in drawn_cameras(made.renderer.camera) if id(c) in told]
    assert calls == {"lookups": [], "drawings": [], "written": []}
    assert (renderer._live, renderer._route, renderer.num_plays) == state


def _frames_of(scene: type, tmp_path: Path, monkeypatch) -> tuple[list[bytes], Scene]:
    written: list[bytes] = []
    write_frame = SceneFileWriter.write_frame

    def kept(self, pixels, *, repeat=1):
        written.extend([np.asarray(pixels).tobytes()] * repeat)
        return write_frame(self, pixels, repeat=repeat)

    with monkeypatch.context() as patched:
        patched.setattr(SceneFileWriter, "write_frame", kept)
        with config_of(tmp_path, disable_caching=True):
            made = scene()
            made.render()
    return written, made


@pytest.mark.parametrize(
    ("scene", "on_class"),
    [
        (CameraCodeMidScript, False),
        (CameraCodeMidScript, True),
        (CameraCodeAfterTheLastPlay, False),
    ],
    ids=["on the camera", "on its class", "after the last play"],
)
def test_camera_code_the_script_changes_draws_each_play_as_it_was_called(
    tmp_path, monkeypatch, scene, on_class
):
    """The scene's code changes how its camera draws between plays: every
    frame is the one drawing each play as the script called it draws, byte
    for byte; the plays that waited are drawn with the camera they ran with.
    """
    monkeypatch.setattr(CameraCodeMidScript, "on_class", on_class)
    monkeypatch.setattr(scene, "live", True)
    called, _ = _frames_of(scene, tmp_path / "called", monkeypatch)
    monkeypatch.setattr(scene, "live", False)
    waited, made = _frames_of(scene, tmp_path / "waited", monkeypatch)
    assert len(waited) == len(called) > 0
    assert waited == called
    if scene is CameraCodeMidScript:
        assert "draws through its camera" in made.renderer._live
    else:
        assert made.renderer._live is None


def test_caching_turned_on_mid_script_looks_each_play_up_as_it_is_drawn(
    tmp_path, calls
):
    """Asked for workers with caching off, a script that turns caching on
    has its plays drawn here, each looked up just before it is drawn: the
    second of two alike finds the first's segment.
    """
    with config_of(tmp_path, disable_caching=True, render_workers=2):
        made = CachingTurnedOn()
        made.render()
    (_, first), (key, found), (again, found_again) = calls["lookups"]
    assert key == again
    assert (first, found, found_again) == (False, False, True)
    assert made.renderer.drawn_by == ()
    assert "caching is on" in made.renderer.worker_fallback


def test_a_render_drawn_by_workers_carries_its_route_into_its_process(
    tmp_path, monkeypatch
):
    """A session's render by workers runs in a process of its own, which
    draws on the route the server hands it: a ``gpu`` route the session's
    record chose, though the scene's own execution there holds no blur, is
    refused in that process, made a host with no GPU here, and the server
    answers the refusal as its own, typed.
    """
    monkeypatch.setenv(BLUR_LATER, "1")
    session = Session.open(SCENES, "BlurredLater", config=SMALL)
    try:
        route = session._route
    finally:
        session.close()
    assert route is not None
    assert route.name == "gpu"
    monkeypatch.delenv(BLUR_LATER)
    # The render's process finds no GPU build, whatever this host has.
    hidden = tmp_path / "no-gpu"
    hidden.mkdir()
    (hidden / "arachne_gpu.py").write_text(
        "raise ModuleNotFoundError('hidden', name='arachne_gpu')\n"
    )
    path = os.environ.get("PYTHONPATH")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(filter(None, [str(hidden), path])))
    with pytest.raises(GpuRequired) as refused:
        server_render.render(
            str(SCENES),
            "BlurredLater",
            SMALL,
            named="BlurredLater",
            quality=None,
            plays=None,
            out=tmp_path / "out.mp4",
            reference=None,
            scratch=lambda _: None,
            publish=lambda rename: (rename(), True)[1],
            workers=2,
            route=route,
        )
    assert refused.value.capabilities.keys() == route.capabilities.keys()
    answer = _error_answer(refused.value, None)
    assert answer is not None
    assert answer.data["type"] == "GpuRequired"
    assert answer.data["reason"] == "render.gpu_required"


class _Unopened:
    """A host whose GPU is found, but whose device will not open."""

    def pin(self):
        return dict(PIN)

    def open(self, width, height):
        return None


def test_a_worker_whose_device_will_not_open_refuses_the_render_as_itself(
    tmp_path, monkeypatch, unused_device
):
    """The render's workers draw the gpu route; a worker's device that will
    not open refuses the render with the refusal itself, not a worker's
    failure.
    """
    monkeypatch.setattr(device, "door", _Unopened())
    monkeypatch.setenv(BLUR_LATER, "1")
    with config_of(tmp_path, disable_caching=True, render_workers=2):
        made = BlurredLater()
        with pytest.raises(GpuRequired) as refused:
            made.render()
    assert made.renderer.worker_fallback is None
    assert isinstance(refused.value.__cause__, Exception)
    assert type(refused.value.__cause__).__name__ == "WorkerFailed"


#: The pin of a device other than the one :data:`PIN` names.
ELSEWHERE = {**PIN, "adapter": "Another Card"}


class _Elsewhere:
    """A compositor opened on another adapter than the pin's, which draws
    nothing (it has no ``draw``).
    """

    pin = ELSEWHERE

    def __init__(self, width: int, height: int) -> None:
        self.width = width
        self.height = height


class _Moved:
    """A host whose device opens on another adapter than the one it named:
    its adapters changed between the two.
    """

    def pin(self):
        return dict(PIN)

    def open(self, width, height):
        return _Elsewhere(width, height)


def test_a_moved_pin_is_pickled_and_made_again_whole():
    moved = device.PinMoved(PIN, ELSEWHERE)
    again = pickle.loads(pickle.dumps(moved))
    assert type(again) is device.PinMoved
    assert (again.pinned, again.opened) == (PIN, ELSEWHERE)
    assert str(again) == str(moved)
    assert "A Card" in str(moved)
    assert "Another Card" in str(moved)


def test_a_device_opened_elsewhere_than_the_pin_fails_the_render_before_a_frame(
    tmp_path, monkeypatch, unused_device
):
    """The device opened to draw is not the pinned one: the render fails
    with both pins, before a frame is drawn (the compositor has no
    ``draw``) or a movie written.
    """
    monkeypatch.setattr(device, "door", _Moved())
    monkeypatch.setenv(BLUR_LATER, "1")
    with config_of(tmp_path, disable_caching=True):
        made = BlurredLater()
        with pytest.raises(device.PinMoved) as moved:
            made.render()
    assert (moved.value.pinned, moved.value.opened) == (PIN, ELSEWHERE)
    assert not Path(made.renderer.file_writer.movie_file_path).exists()
    # A render that raised says nothing of how its frames were drawn.
    assert made.renderer.frames_drawn is None


def test_a_worker_whose_device_opens_elsewhere_fails_the_render_as_itself(tmp_path):
    """The same from the render's workers, in a fresh interpreter (whose
    one thread is the render's, so that they are forked): the worker's
    failure crosses to the render's process as itself, both pins whole.
    """
    code = f"""
import json
from pathlib import Path

from arachne import tempconfig
from arachne.compose import device
from tests.compose.compose_scenes import BlurredLater
from tests.compose.conftest import SMALL
from tests.compose.test_render_routing import _Moved

device.door = _Moved()
media = {str(tmp_path / "media")!r}
with tempconfig({{**SMALL, "media_dir": media, "disable_caching": True,
                  "render_workers": 2}}):
    made = BlurredLater()
    try:
        made.render()
    except device.PinMoved as moved:
        found = {{"pinned": moved.pinned, "opened": moved.opened,
                  "cause": type(moved.__cause__).__name__}}
    found["fallback"] = made.renderer.worker_fallback
    found["frames_drawn"] = made.renderer.frames_drawn
    found["movie"] = Path(made.renderer.file_writer.movie_file_path).exists()
print(json.dumps(found))
"""
    # The render logs to standard output too: its answer is the last line.
    found = json.loads(run_child(code, env={BLUR_LATER: "1"}).splitlines()[-1])
    assert found == {
        "pinned": PIN,
        "opened": ELSEWHERE,
        "cause": "WorkerFailed",
        "fallback": None,
        "frames_drawn": None,
        "movie": False,
    }


def test_a_camera_chosen_before_any_play_leaves_the_render_waiting(tmp_path, no_gpu):
    """No play waits when ``setup`` puts a camera in the renderer's place:
    the render still waits for its record, so a blur after it is refused
    for the host, not as drawn as it runs.
    """
    with config_of(tmp_path):
        made = CameraChosenInSetupThenBlur()
        with pytest.raises(GpuRequired):
            made.render()
    assert made.renderer._live is None


@pytest.mark.parametrize(
    "scene",
    [
        CameraSwappedMidScript,
        DisplayPatchedAndLeft,
        DisplayEntryReplaced,
        PlainEntryCodePatched,
    ],
    ids=lambda s: s.__name__,
)
def test_cameras_the_script_changes_draw_each_play_as_it_was_called(
    tmp_path, monkeypatch, scene
):
    """A camera put in the renderer's place midway, a display's camera
    changed and taken off the scene's camera, or an entry of a camera's
    display table replaced, or the code of its plain entry, which every
    camera shares, replaced in place (the plays before drawn with the table
    and the code as the engine made them): every frame is the one drawing
    each play as the script called it draws, byte for byte.
    """
    monkeypatch.setattr(scene, "live", True)
    called, _ = _frames_of(scene, tmp_path / "called", monkeypatch)
    monkeypatch.setattr(scene, "live", False)
    waited, made = _frames_of(scene, tmp_path / "waited", monkeypatch)
    assert len(waited) == len(called) > 0
    assert waited == called
    if scene is DisplayPatchedAndLeft:
        # The display left as its camera changed: the play before waited,
        # and was drawn once the next began, through the camera it ran with.
        assert "display_left" in made.renderer._live


def test_a_scene_made_and_not_rendered_tells_no_camera_to_draw(tmp_path):
    """Nothing waits before a render's script begins: a read of a scene's
    camera made and not rendered, or a camera put in its renderer's place,
    leaves the render to come as it would have been.
    """
    with config_of(tmp_path):
        made = Sectioned()
        assert id(made.camera) not in camera_module._picture_reads
        made.camera.pixel_array  # noqa: B018 (the read is the test)
        made.renderer.camera = made.renderer.camera.__class__()
        made.render()
    assert made.renderer._live is None
