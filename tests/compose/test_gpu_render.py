"""A render of a scene holding a GPU-only capability, on a host with a GPU
(here a software adapter, through the GPU build's testing door): chosen
from the complete record, every frame is a stack drawn by the compositor,
under keys qualified by the renderer and its pin, and nothing drawn by
Cairo, or under another pin, is reused for it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from arachne import FadeIn, config
from arachne.compose import device
from arachne.renderer.cairo_renderer import CairoRenderer
from arachne.routing import cache_token
from arachne.server.dispatch import Dispatcher
from arachne.server.store import Store

from .compose_scenes import (
    BLUR_LATER,
    BlurredEdge,
    BlurredLater,
    CameraChosenInSetupThenBlur,
    SectionedBlur,
)
from .conftest import PIN, SCENES, SMALL, clear, config_of, snapshot
from .test_gpu_session import _Software


@pytest.fixture
def software(monkeypatch) -> _Software:
    door = _Software()
    monkeypatch.setattr(device, "door", door)
    return door


def rendered(scene: type, tmp_path: Path, **options):
    """``scene`` rendered at the small size into ``tmp_path``'s media."""
    with config_of(tmp_path, **options):
        made = scene()
        made.render()
    return made


def _frames(made) -> int:
    return sum(sum(runs) for runs in made.renderer.frame_runs.values())


def test_a_late_blur_draws_the_first_play_again_on_the_gpu_after_a_real_cpu_hit(
    tmp_path, monkeypatch, software, calls
):
    """The pinned test, with a GPU. With the switch off the scene renders
    twice, the second time taking its first play from the cache; with it
    on, the first play is drawn again, through the compositor, under
    another key, and the segment Cairo drew is no part of the movie.
    """
    monkeypatch.delenv(BLUR_LATER, raising=False)
    rendered(BlurredLater, tmp_path)
    clear(calls)
    cpu = rendered(BlurredLater, tmp_path)
    cpu_keys = list(cpu.renderer.animations_hashes)
    assert calls["lookups"][0] == [cpu_keys[0], True]
    cached = cpu.renderer.file_writer.partial_movie_files[0]
    assert Path(cached).is_file()
    assert software.draws == 0

    monkeypatch.setenv(BLUR_LATER, "1")
    clear(calls)
    gpu = rendered(BlurredLater, tmp_path)
    token = cache_token("gpu", software.pin())
    keys = gpu.renderer.animations_hashes
    # The first play is called as before, under its key on the gpu route; the
    # second's key holds its circle's layer too.
    assert keys[0] == f"{cpu_keys[0]}_{token}"
    assert all(key.endswith(f"_{token}") for key in keys)
    assert calls["lookups"] == [[key, False] for key in keys]
    # Every frame, the first play's included, drawn by the compositor.
    assert software.draws == _frames(gpu) == 30
    writer = gpu.renderer.file_writer
    assert cached not in writer.partial_movie_files
    assert all(token in path for path in writer.partial_movie_files)
    assert Path(writer.movie_file_path).is_file()


def test_two_pins_and_the_two_routes_give_a_play_three_keys(tmp_path, monkeypatch):
    monkeypatch.setenv(BLUR_LATER, "1")
    keys = []
    for door in (_Software(), _Software(dict(PIN))):
        monkeypatch.setattr(device, "door", door)
        keys.append(rendered(BlurredLater, tmp_path).renderer.animations_hashes[0])
    monkeypatch.delenv(BLUR_LATER)
    keys.append(rendered(BlurredLater, tmp_path).renderer.animations_hashes[0])
    assert len(set(keys)) == 3
    assert keys[0].startswith(keys[2])
    assert keys[1].startswith(keys[2])


def test_a_frame_drawn_through_a_stack_never_enters_the_draw_reuse(
    tmp_path, monkeypatch, software
):
    monkeypatch.setenv(BLUR_LATER, "1")
    made = rendered(BlurredLater, tmp_path, draw_reuse=True)
    assert software.draws == 30
    assert len(made.renderer.draws) == 0
    assert all(set(runs) == {1} for runs in made.renderer.frame_runs.values())


def test_sections_hold_their_plays_under_their_qualified_keys(tmp_path, software):
    made = rendered(SectionedBlur, tmp_path, save_sections=True)
    writer = made.renderer.file_writer
    planned = [
        str(writer.output_plan.segment_path(key))
        for key in made.renderer.animations_hashes
    ]
    assert all("gpu-" in path for path in planned)
    sections = [s for s in writer.sections if not s.is_empty()]
    assert [s.partial_movie_files for s in sections] == [planned[:1], planned[1:]]
    assert all(Path(path).is_file() for path in planned)


def test_a_render_of_the_first_play_alone_draws_it_through_the_compositor(
    tmp_path, monkeypatch, software
):
    monkeypatch.setenv(BLUR_LATER, "1")
    with config_of(tmp_path):
        config.from_animation_number = 0
        config.upto_animation_number = 0
        made = BlurredLater()
        made.render()
    assert made.renderer.num_plays == 2
    assert software.draws == _frames(made) == 15
    assert Path(made.renderer.file_writer.movie_file_path).is_file()


def test_a_server_clip_of_the_first_play_is_drawn_through_the_compositor(
    tmp_path, monkeypatch, software
):
    """The clip ends at its range's last play, whose blur never begins,
    and draws on the route the session's complete record chose.
    """
    monkeypatch.setenv(BLUR_LATER, "1")
    out = tmp_path / "clip.mp4"
    server = Dispatcher(Store())
    begun: list[FadeIn] = []
    begin = FadeIn.begin

    def tripped(self):
        begun.append(self)
        return begin(self)

    try:
        server.handle(
            "open", {"file": str(SCENES), "scene": "BlurredLater", "config": SMALL}
        )
        # The session's execution ran the whole script; the clip's runs its
        # range alone.
        monkeypatch.setattr(FadeIn, "begin", tripped)
        server.handle("clip", {"t0": 0, "t1": 0.5, "out": str(out)})
    finally:
        server.handle("close", {})
    assert out.is_file()
    assert software.draws == 15
    assert begun == []


def test_a_still_of_a_gpu_scene_is_the_stack_s_frame(tmp_path, monkeypatch, software):
    drawn: list[np.ndarray] = []
    draw_final = CairoRenderer._draw_final

    def kept(self, scene):
        pixels = draw_final(self, scene)
        drawn.append(pixels)
        return pixels

    monkeypatch.setattr(CairoRenderer, "_draw_final", kept)
    rendered(BlurredEdge, tmp_path, format="png")
    found = [name for name in snapshot(tmp_path / "media") if name.endswith(".png")]
    assert len(found) == 1
    assert software.draws == 1
    [pixels] = drawn
    saved = np.asarray(Image.open(tmp_path / "media" / found[0]))
    assert np.array_equal(saved, pixels)


def test_a_camera_chosen_in_setup_is_drawn_through_the_compositor(tmp_path, software):
    """No play waited when ``setup`` put the camera in place: the render
    waits for its record and draws every frame on the gpu route.
    """
    made = rendered(CameraChosenInSetupThenBlur, tmp_path)
    token = cache_token("gpu", software.pin())
    assert made.renderer._live is None
    assert all(key.endswith(f"_{token}") for key in made.renderer.animations_hashes)
    assert software.draws == _frames(made) > 0
