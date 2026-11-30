"""A render's light is the one its painters draw in.

``core_light`` and its parameters are a render's options. A render takes the
light once (``CairoRenderer.painted_light``) and gives it to every core
painter it builds, recorded or live, as the plays' cache keys read it. A scene
whose code changes the light between plays is then drawn in the first light,
so a play after the change is unrepeatable: never cached under a key that
names the light the config holds, nor served from the cache under it. Cairo
does not read the light, so a scene there keeps every key.

Every variant of a scene is named ``Lit``: a render's segments are kept under
its scene's name, so the variants share one cache.
"""

from __future__ import annotations

import contextlib
from typing import NamedTuple

import pytest

from arachne import RIGHT, Sphere, ThreeDScene, tempconfig
from arachne.frame_ir import core_painter

from .scenes import WideStroke

arachne_core = pytest.importorskip("arachne_core")

SETTINGS = {
    "pixel_width": 96,
    "pixel_height": 54,
    "frame_rate": 15,
    "format": "mp4",
    "disable_caching": False,
}
#: Whole 15 fps frames each, so plays at the same step share a grid phase.
RUN_TIME = 0.2


class Lit(ThreeDScene):
    """``plays`` plays of a sphere, those at the indices in ``soft`` run
    under another light (``core_light`` changed by the scene's own code);
    with ``live``, a stroke whose width is the scene's own code joins before
    the play at index ``live``, and the plays from it on are drawn as they run.
    """

    plays = 3
    soft: tuple[int, ...] = ()
    live: int | None = None

    def construct(self):
        ball = Sphere(resolution=(6, 12))
        self.add(ball)
        for index in range(self.plays):
            if index == self.live:
                self.add(WideStroke())
            lit = tempconfig({"core_light": "soft"}) if index in self.soft else None
            with lit or contextlib.nullcontext():
                self.play(ball.animate.shift(RIGHT * 0.1), run_time=RUN_TIME)


class Drawn(NamedTuple):
    hashes: list[str | None]
    #: The plays drawn by this render (not served from the cache).
    drawn: set[int]
    #: The light each core painter the render built was given.
    lights: list[object]


@pytest.fixture
def built(monkeypatch):
    """The light of each core painter built, in order."""
    lights: list[object] = []

    class Spy(core_painter.CorePainter):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            lights.append(self.canonical.light)

    monkeypatch.setattr(core_painter, "CorePainter", Spy)
    return lights


def render(built, media_dir, draw_path="core", /, **variant) -> Drawn:
    """``Lit`` as ``variant`` sets it, rendered to ``media_dir`` with caching
    on (unless the settings in ``variant`` say otherwise).
    """
    settings = {
        key: variant.pop(key)
        for key in ("core_light", "disable_caching", "render_workers")
        if key in variant
    }
    built.clear()
    scene_class = type("Lit", (Lit,), variant)
    with tempconfig(
        {
            **SETTINGS,
            "media_dir": str(media_dir),
            "draw_path": draw_path,
            **settings,
        }
    ):
        scene = scene_class()
        scene.render()
    renderer = scene.renderer
    return Drawn(
        list(renderer.animations_hashes), set(renderer.frame_runs), list(built)
    )


def uncached(drawn: Drawn) -> list[bool]:
    return [str(key).startswith("uncached_") for key in drawn.hashes]


def test_a_play_after_the_light_changed_is_not_cached_under_the_other_lights_key(
    built, tmp_path
):
    steady = render(built, tmp_path / "steady")
    changed = render(built, tmp_path / "changed", soft=(1,))
    assert uncached(steady) == [False, False, False]
    assert uncached(changed) == [False, True, False]
    assert changed.hashes[1] == "uncached_00001"
    # The plays either side of it keep the keys they have without the change.
    assert [changed.hashes[0], changed.hashes[2]] == [
        steady.hashes[0],
        steady.hashes[2],
    ]


def test_it_is_not_served_from_the_cache_under_the_soft_lights_key(built, tmp_path):
    """A render in the soft light cached its segments; the scene that changes
    the light to it at the second play must not be handed that play's, drawn
    by painters that kept CE's. Its last play is a miss all the same, which a
    play written under the wrong key would not be.
    """
    render(built, tmp_path, core_light="soft")
    changed = render(built, tmp_path, soft=(1,))
    assert uncached(changed) == [False, True, False]
    assert changed.drawn == {0, 1, 2}


def test_it_is_not_written_under_the_soft_lights_key(built, tmp_path):
    """The play drawn after the change is kept under no key: a later render in
    the soft light draws every one of its plays.
    """
    render(built, tmp_path, plays=2)
    changed = render(built, tmp_path, soft=(1,))
    # The first play is served from the cache, the second drawn but not kept,
    # the third a miss.
    assert changed.drawn == {1, 2}
    later = render(built, tmp_path, core_light="soft")
    assert later.drawn == {0, 1, 2}


def test_the_painters_draw_in_the_light_the_play_was_keyed_by(built, tmp_path):
    """The render's first play is served from the cache, so no painter is
    built before the light changes; the painters built after it are given the
    light the render began in, CE's, though the config names the soft light.
    """
    render(built, tmp_path, plays=2)
    changed = render(built, tmp_path, soft=(1,))
    assert changed.lights
    assert changed.lights == [None] * len(changed.lights)


def test_a_live_painter_draws_in_the_light_the_recorded_ones_do(built, tmp_path):
    """The play drawn as it runs, after one drawn from the record, has its
    painter built under the soft light: it is given the render's, CE's.
    """
    changed = render(built, tmp_path, soft=(1,), live=1)
    assert uncached(changed)[1]
    assert changed.lights
    assert changed.lights == [None] * len(changed.lights)


def test_the_painters_of_a_deferred_render_draw_in_the_light_it_ran_in(
    built, tmp_path
):
    """The scene's play ran under the soft light and the config is CE's again
    when its frames are drawn after the scene, here in the render's own
    process (one play to draw): its painters are given the light it was keyed
    by.
    """
    with tempconfig({"core_light": "soft"}):
        soft = core_painter.light_model()
    assert soft is not None
    deferred = render(
        built,
        tmp_path,
        plays=1,
        soft=(0,),
        disable_caching=True,
        render_workers=2,
    )
    assert deferred.lights
    assert deferred.lights == [soft] * len(deferred.lights)


def test_a_scene_that_changes_the_light_back_is_cached_again(built, tmp_path):
    changed = render(built, tmp_path, plays=5, soft=(3,))
    assert uncached(changed) == [False, False, False, True, False]


@pytest.mark.parametrize("light", ["ce", "soft"])
def test_a_render_that_never_changes_the_light_keeps_its_keys(built, tmp_path, light):
    steady = render(built, tmp_path, core_light=light)
    assert uncached(steady) == [False, False, False]
    assert len(set(steady.hashes)) == 3
    assert steady.drawn == {0, 1, 2}
    again = render(built, tmp_path, core_light=light)
    assert again.hashes == steady.hashes
    assert again.drawn == set()


def test_on_cairo_the_light_is_not_read_and_every_play_keeps_its_key(built, tmp_path):
    steady = render(built, tmp_path / "steady", "cairo")
    changed = render(built, tmp_path / "changed", "cairo", soft=(1,))
    assert changed.hashes == steady.hashes
    assert uncached(changed) == [False, False, False]
    assert not changed.lights
