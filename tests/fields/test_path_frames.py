"""Frames of trajectories, drawn from the record: two paths from one point
in different directions under a law that depends on the velocity, each drawn
where its circle puts it and only as far as its time has reached; and two
frame rates draw the same bytes at an instant they share.
"""

from __future__ import annotations

from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

from arachne import BLUE, RED
from arachne.session import Session
from arachne.timeline import admission

from . import path_scenes

SCENES = Path(path_scenes.__file__)
#: 67.5 pixels a unit: a stroke of width 16 is about 11 pixels wide.
LARGE = {"pixel_width": 960, "pixel_height": 540}


def _open(scene: str, rate: int, size: dict[str, int] = LARGE) -> Session:
    admission.DEMOTED.clear()
    return Session.open(SCENES, scene, config={**size, "frame_rate": rate})


def _pixels(session: Session, t) -> np.ndarray:
    return np.asarray(session.frame(F(t)).convert("RGBA"))


def _at(pixels: np.ndarray, x: float, y: float) -> np.ndarray:
    """The pixel at scene ``(x, y)`` of a frame 8 units tall."""
    height, width = pixels.shape[:2]
    frame_width = 8 * width / height
    column = int((x + frame_width / 2) / frame_width * width)
    row = int((4 - y) / 8 * height)
    return pixels[row, column].astype(int)


def _colour(color) -> np.ndarray:
    return np.array([*np.round(np.asarray(color.to_rgb()) * 255), 255]).astype(int)


@pytest.mark.parametrize("scene", ["Turns", "Falls"])
def test_an_instant_two_frame_rates_share_draws_the_same_bytes(scene):
    slow, fast = _open(scene, 15), _open(scene, 60)
    try:
        for t in (F(0), F(1), F(4, 3), F(2), F(3), F(4)):
            if t <= slow.record.duration:
                assert np.array_equal(_pixels(slow, t), _pixels(fast, t)), t
    finally:
        slow.close()
        fast.close()


def _on(centre: tuple[float, float], turned: float) -> tuple[float, float]:
    """The point of a circle of radius 1 about ``centre`` through the
    origin, ``turned`` radians to the left of the origin.
    """
    cx, cy = centre
    angle = np.arctan2(-cy, -cx) + turned
    return (cx + float(np.cos(angle)), cy + float(np.sin(angle)))


def test_two_paths_from_one_point_are_drawn_on_their_circles_as_far_as_their_time():
    # `right` turns about (0, 1) from the origin heading right, `up` about
    # (-1, 0) heading up, 1.5 radians a second; `up` is moved left by 1 from
    # 2 to 3, held still from 3 to 7/2, and runs again from there.
    session = _open("Turns", 15)
    try:
        red, blue = _colour(RED), _colour(BLUE)
        background = _pixels(session, 0)[0, 0].astype(int)

        def near(found: np.ndarray, colour: np.ndarray) -> bool:
            return bool(np.abs(found - colour).max() <= 1)

        early = _pixels(session, 1)
        # A second in, each has turned 1.5 radians: drawn at 0.75, not at 3.
        assert near(_at(early, *_on((0, 1), 0.75)), red)
        assert near(_at(early, *_on((-1, 0), 0.75)), blue)
        assert near(_at(early, *_on((0, 1), 3.0)), background)
        assert near(_at(early, *_on((-1, 0), 3.0)), background)
        middle = _pixels(session, 3)
        # 4.5 radians: past half a turn (the top of `right`'s circle), short
        # of three quarters (its leftmost point, 14 pixels from its end).
        assert near(_at(middle, 0.0, 2.0), red)
        assert near(_at(middle, -1.0, 1.0), background)
        # `up`, moved: its circle is about (-2, 0), its leftmost point drawn.
        assert near(_at(middle, -3.0, 0.0), blue)
        assert near(_at(middle, -2.0, 0.0), background)
        late = _pixels(session, 4)
        # `right` at 6 radians; `up` held half a second, at 5.25.
        assert near(_at(late, -1.0, 1.0), red)
        assert near(_at(late, *(np.add(_on((-1, 0), 5.0), (-1, 0)))), blue)
        assert near(_at(late, 0.0, 1.0), background)
        assert near(_at(late, -2.0, 0.0), background)
    finally:
        session.close()
