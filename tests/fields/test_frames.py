"""Frames of field drawings, drawn from the record: what a frame shows is
what the point query answers at its instant, and two frame rates draw the
same bytes at an instant they share.
"""

from __future__ import annotations

from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

from arachne.mobject.three_d.coloring import to_bytes
from arachne.quantities import PointProbe, value_at
from arachne.session import Session
from arachne.timeline import admission

from . import field_scenes

SCENES = Path(field_scenes.__file__)
SIZE = {"pixel_width": 192, "pixel_height": 108}


def _open(scene: str, rate: int, size: dict[str, int] = SIZE) -> Session:
    admission.DEMOTED.clear()
    return Session.open(SCENES, scene, config={**size, "frame_rate": rate})


def _pixels(session: Session, t) -> np.ndarray:
    return np.asarray(session.frame(F(t)).convert("RGBA"))


@pytest.mark.parametrize("scene", ["ClockTable", "Fixtures", "Moves"])
def test_an_instant_two_frame_rates_share_draws_the_same_bytes(scene):
    slow, fast = _open(scene, 15), _open(scene, 60)
    try:
        for t in (F(0), F(1), F(2), F(4, 3)):
            if t <= slow.record.duration:
                assert np.array_equal(_pixels(slow, t), _pixels(fast, t)), t
    finally:
        slow.close()
        fast.close()


def test_a_cell_s_pixels_are_the_colour_of_the_value_the_query_answers_there():
    session = _open("NearestPicture", 15)
    try:
        (picture,) = [n for n in session.state_at(0).nodes if n.name == "picture"]
        drawn = next(
            m for m in session.scene.mobjects if type(m).__name__ == "FieldPicture"
        )
        coloring = drawn.coloring
        width, height = 192, 108
        frame_width = 8 * width / height
        for t in (F(0), F(7, 15), F(1), F(26, 15)):
            pixels = _pixels(session, t)
            for x, y in ((-3.5, 1.5), (0.5, -0.5), (2.5, 0.5)):
                (found,) = value_at(
                    session.record, t, [PointProbe(picture.id, "height", (x, y))]
                )
                expected = to_bytes(coloring.evaluate(np.array([found.value])))[0]
                column = int((x + frame_width / 2) / frame_width * width)
                row = int((4 - y) / 8 * height)
                assert pixels[row, column].tolist() == expected.tolist(), (t, x, y)
    finally:
        session.close()


def test_both_drawings_draw_both_fixture_grids():
    session = _open("Fixtures", 15)
    try:
        pixels = _pixels(session, F(1))
        background = pixels[0, 0].tolist()
        state = session.state_at(F(1))
        names = ("baked", "held", "flow", "baked_flow")
        assert sorted(n.name for n in state.nodes if n.name in names) == sorted(names)
        for node in state.nodes:
            if node.name not in names:
                continue
            left, top, right, bottom = (int(round(v)) for v in node.screen_box)
            region = pixels[top : bottom + 1, left : right + 1].reshape(-1, 4)
            assert any(p != background for p in region.tolist()), node.name
    finally:
        session.close()


def _at_pixel(pixels: np.ndarray, x: float, y: float) -> list[int]:
    """The pixel of ``pixels`` (the frame 8 units tall) at scene ``(x, y)``."""
    height, width = pixels.shape[:2]
    frame_width = 8 * width / height
    column = int((x + frame_width / 2) / frame_width * width)
    row = int((4 - y) / 8 * height)
    return pixels[row, column].tolist()


def test_an_arrow_is_drawn_where_its_shaft_and_head_are_predicted():
    # 67.5 pixels a unit: the shaft is 10 pixels wide.
    session = _open("ArrowProbe", 15, {"pixel_width": 960, "pixel_height": 540})
    try:
        pixels = _pixels(session, F(0))
        red = [255, 0, 0, 255]
        background = pixels[0, 0].tolist()
        assert background != red
        # The arrow from the foot (0, 0) to (2, 0): its shaft (0.15 units
        # wide) at x 0.6 and its head (from x 1.3, 0.63 units at its base)
        # off the axis; past its tip, and between two rows of arrows, none.
        for foot in ((0.0, 0.0), (3.0, 0.0), (0.0, 3.0)):
            fx, fy = foot
            assert _at_pixel(pixels, fx + 0.6, fy) == red, foot
            assert _at_pixel(pixels, fx + 1.5, fy + 0.15) == red, foot
            assert _at_pixel(pixels, fx + 2.3, fy) == background, foot
            assert _at_pixel(pixels, fx + 0.6, fy + 0.3) == background, foot
        assert _at_pixel(pixels, 1.5, 1.5) == background
    finally:
        session.close()


def test_a_cache_brought_in_late_is_drawn_at_its_own_time():
    session = _open("LateCache", 15)
    try:
        (cache,) = [n for n in session.state_at(3).nodes if n.name == "cache"]
        drawn = next(
            m for m in session.scene.mobjects if type(m).__name__ == "FieldPicture"
        )

        def colour(value: float) -> np.ndarray:
            return to_bytes(drawn.coloring.evaluate(np.array([value])))[0].astype(int)

        # Cell centres of the picture, one a sample of the grid. Compositing
        # the frame may round a channel by one unit, so a pixel is the
        # queried value's colour within 1 a channel; a step before or after
        # (100 apart) is a colour further off than that.
        for t in (F(2), F(5, 2), F(3)):
            pixels = _pixels(session, t)
            for x, y in ((-3.0, 0.0), (-1.0, 0.0), (1.0, 0.0)):
                (found,) = value_at(
                    session.record, t, [PointProbe(cache.id, "level", (x, y))]
                )
                drawn_here = np.array(_at_pixel(pixels, x, y))
                assert np.abs(drawn_here - colour(found.value)).max() <= 1, (t, x, y)
                for other in (found.value - 100, found.value + 100):
                    assert np.abs(drawn_here - colour(other)).max() > 1, (t, x, y)
    finally:
        session.close()
