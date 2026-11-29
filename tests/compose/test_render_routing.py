"""A render waits for its scene's record to be complete, chooses the route
from it, and only then looks its plays up in the cache and draws them; an
execution that drew sooner is live for the rest of the render, and a
GPU-only capability in it is refused. These run on a host with no GPU, or
one whose device draws nothing (the drawing on a device is
``test_gpu_render.py``'s).
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from PIL import Image

from arachne import config
from arachne.renderer.cairo_renderer import CairoRenderer
from arachne.routing import GpuLive, GpuRequired
from arachne.scene.scene_file_writer import SceneFileWriter
from arachne.session import Session

from .compose_scenes import (
    BLUR_LATER,
    BlurredLater,
    CameraImageGotThenBlur,
    DeclaredUnseen,
    FrameGotThenBlur,
    FrameWrittenThenBlur,
    Sectioned,
    SkippedStaticFrameGotThenBlur,
    SquareDrawnIn,
)
from .conftest import SCENES, SMALL, clear, config_of, render, snapshot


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


def test_a_still_of_a_range_shows_the_scene_where_the_range_ends(tmp_path, monkeypatch):
    """The script runs on past the range, but the still is the scene as the
    range ended, as when the script ended there.
    """
    monkeypatch.delenv(BLUR_LATER, raising=False)
    with config_of(tmp_path / "ranged", format="png"):
        config.from_animation_number = 0
        config.upto_animation_number = 0
        ranged = BlurredLater()
        ranged.render()
    with config_of(tmp_path / "alone", format="png"):
        alone = SquareDrawnIn()
        alone.render()
    assert ranged.renderer.num_plays == 2

    def pixels(scene):
        path = scene.renderer.file_writer.final_file_path
        return np.asarray(Image.open(path))

    assert np.array_equal(pixels(ranged), pixels(alone))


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


def test_the_live_flag_and_the_carried_route_outlive_an_execution_again():
    renderer = CairoRenderer()
    route = object()
    renderer._live, renderer._carried = "the scene's code reads a frame", route
    renderer.renew()
    assert renderer._live == "the scene's code reads a frame"
    assert renderer._carried is route
    assert renderer._route is None
