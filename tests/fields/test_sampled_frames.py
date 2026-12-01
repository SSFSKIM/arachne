"""A scene's own function, sampled, in drawn frames and in a render: the
pixels are the kept samples' colours, and nothing calls the function.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from arachne import tempconfig
from arachne.mobject.three_d.coloring import to_bytes

from . import sampled_scenes
from .test_sampled import INDICES, expected_level, open_sampled, sample_position, tick

WIDTH, HEIGHT = 192, 108


def _pixel(pixels: np.ndarray, x: float, y: float) -> list[int]:
    frame_width = 8 * WIDTH / HEIGHT
    column = int((x + frame_width / 2) / frame_width * WIDTH)
    row = int((4 - y) / 8 * HEIGHT)
    return pixels[row, column].tolist()


def _colour(value: float) -> list[int]:
    return to_bytes(sampled_scenes.COLORING.evaluate(np.array([value])))[0].tolist()


def test_a_frame_shows_the_kept_samples_between_instants_by_each_rule():
    session = open_sampled(15)
    try:
        frames = (0, 1, 2, 3, 9, 15)
        for frame in frames:
            t = Fraction(frame, 15)
            pixels = np.asarray(session.frame(t).convert("RGBA"))
            for rule in sampled_scenes.RULES:
                for index in INDICES:
                    expected = _colour(expected_level(rule, index, tick(t)))
                    found = _pixel(pixels, *sample_position(rule, index))
                    assert found == expected, (t, rule, index)
        # A frozen wait past the last instant still shows the last.
        held = np.asarray(session.frame(Fraction(5, 4)).convert("RGBA"))
        for rule in sampled_scenes.RULES:
            expected = _colour(expected_level(rule, (2, 1), Fraction(1)))
            assert _pixel(held, *sample_position(rule, (2, 1))) == expected
        counters = session.scene.counters
        assert [len(c.late) for c in counters] == [0] * 4
        assert [len(c.calls) for c in counters] == [12 * 5] * 4
    finally:
        session.close()


def test_a_render_calls_the_function_only_as_its_source_is_made(tmp_path):
    """A render with the default of one worker draws every frame in this
    process, so the scene's guard sees any call a frame makes. A render
    with workers (which would draw in other processes) is not asked here.
    """
    media = tmp_path / "media"
    settings = {
        "pixel_width": WIDTH,
        "pixel_height": HEIGHT,
        "frame_rate": 15,
        "media_dir": str(media),
    }
    with tempconfig(settings):
        scene = sampled_scenes.SampledDrawings()
        scene.render()
    assert [len(c.calls) for c in scene.counters] == [12 * 5] * 4
    assert [len(c.late) for c in scene.counters] == [0] * 4
    assert list(media.rglob("SampledDrawings.mp4"))
