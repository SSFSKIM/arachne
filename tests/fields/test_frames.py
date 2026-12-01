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


def _open(scene: str, rate: int) -> Session:
    admission.DEMOTED.clear()
    return Session.open(SCENES, scene, config={**SIZE, "frame_rate": rate})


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
        for node in state.nodes:
            if node.name not in ("baked", "held", "flow", "baked_flow"):
                continue
            left, top, right, bottom = (int(round(v)) for v in node.screen_box)
            region = pixels[top : bottom + 1, left : right + 1].reshape(-1, 4)
            assert any(p != background for p in region.tolist()), node.name
    finally:
        session.close()
