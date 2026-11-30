"""A render's light is the one its painters latched.

``core_light`` and its parameters are a render's options: the core's painters
take them when they are built, and a play's cache key reads them at its start.
A scene whose code changes the light between plays is drawn by painters that
kept the first light, so a play drawn after the change is unrepeatable: it is
never cached under a key that names the light the config holds, nor served
from the cache under it. Cairo does not read the light, so a scene there keeps
every key.
"""

from __future__ import annotations

import pytest

from arachne import RIGHT, Sphere, ThreeDScene, tempconfig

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
    """Three plays of a sphere; ``change`` draws the second under another
    light (``core_light`` changed by the scene's own code).
    """

    change = False

    def construct(self):
        ball = Sphere(resolution=(6, 12))
        self.add(ball)
        self.play(ball.animate.shift(RIGHT * 0.1), run_time=RUN_TIME)
        if self.change:
            with tempconfig({"core_light": "soft"}):
                self.play(ball.animate.shift(RIGHT * 0.1), run_time=RUN_TIME)
        else:
            self.play(ball.animate.shift(RIGHT * 0.1), run_time=RUN_TIME)
        self.play(ball.animate.shift(RIGHT * 0.1), run_time=RUN_TIME)


class Changing(Lit):
    change = True


def hashes(scene_class, media_dir, draw_path, **settings) -> list[str | None]:
    """The play hashes of ``scene_class`` rendered to ``media_dir`` with
    caching on.
    """
    with tempconfig(
        {**SETTINGS, "media_dir": str(media_dir), "draw_path": draw_path, **settings}
    ):
        scene = scene_class()
        scene.render()
    return list(scene.renderer.animations_hashes)


def test_a_play_after_the_light_changed_is_not_cached_under_the_other_lights_key(
    tmp_path,
):
    steady = hashes(Lit, tmp_path, "core")
    changed = hashes(Changing, tmp_path, "core")
    assert changed[1] == "uncached_00001"
    # The plays either side of it keep the keys they have without the change.
    assert [changed[0], changed[2]] == [steady[0], steady[2]]
    assert all(not str(key).startswith("uncached_") for key in steady)


def test_it_is_not_served_from_the_cache_under_the_soft_lights_key(tmp_path):
    """A render in the soft light cached its segment of the play; the scene
    that changes the light to it at that play must not be handed that segment,
    drawn by painters that kept CE's.
    """
    soft = hashes(Lit, tmp_path, "core", core_light="soft")
    changed = hashes(Changing, tmp_path, "core")
    assert changed[1] != soft[1]
    assert changed[1] == "uncached_00001"


def test_a_scene_that_changes_the_light_back_is_cached_again(tmp_path):
    class Back(Lit):
        def construct(self):
            super().construct()
            ball = self.mobjects[0]
            with tempconfig({"core_light": "soft"}):
                self.play(ball.animate.shift(RIGHT * 0.1), run_time=RUN_TIME)
            self.play(ball.animate.shift(RIGHT * 0.1), run_time=RUN_TIME)

    keys = hashes(Back, tmp_path, "core")
    assert [str(key).startswith("uncached_") for key in keys] == [
        False,
        False,
        False,
        True,
        False,
    ]


def test_a_render_that_never_changes_the_light_keeps_its_keys(tmp_path):
    for light in ({}, {"core_light": "soft"}):
        keys = hashes(Lit, tmp_path, "core", **light)
        assert len(keys) == 3
        assert all(not str(key).startswith("uncached_") for key in keys)
        assert len(set(keys)) == 3


def test_on_cairo_the_light_is_not_read_and_every_play_keeps_its_key(tmp_path):
    steady = hashes(Lit, tmp_path, "cairo")
    changed = hashes(Changing, tmp_path, "cairo")
    assert changed == steady
    assert all(not str(key).startswith("uncached_") for key in changed)
