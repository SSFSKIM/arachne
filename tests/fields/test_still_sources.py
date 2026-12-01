"""A source whose values do not change with time, shown by a running
drawing: its geometry is derived once, not at every tick its clock moves,
while what the drawing records (``field.time``) still moves with the tick.
Nothing here draws a frame.
"""

from __future__ import annotations

from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

from arachne import (
    Displaced,
    FieldContours,
    FieldLines,
    FieldPicture,
    FieldVectors,
    Formula,
    PlaneWave,
    T,
    X,
    Y,
    cos,
    sin,
    vec,
)
from arachne.fields import ArraySource, CacheSource, Grid
from arachne.mobject.fields import contours, displaced, lines, picture, vectors
from arachne.mobject.fields.drawing import _drawings
from arachne.session import Session
from arachne.timeline import admission

from . import plane_scenes
from .plane_scenes import line

#: Ticks a drawing runs for.
TICKS = 30

STILL = Formula(
    dimension=2,
    h=X * X + Y * Y,
    v=vec(-Y, X),
    turning=vec(cos(T + 0 * X), sin(T + 0 * Y)),
    breathing=(X * X + Y * Y) * (1 + 0.5 * sin(T)),
    wave=PlaneWave(wavelength=2, speed=1),
)


def _held(steps: int | None) -> ArraySource:
    grid = Grid((3, 3), (0.0, 0.0), 1.0)
    shape = (3, 3) if steps is None else (steps, 3, 3)
    timing = {} if steps is None else {"start": 0, "step": F(1, 2)}
    return ArraySource(grid, {"level": np.ones(shape)}, units={"level": "1"}, **timing)


def test_whether_a_source_s_channel_changes_with_time():
    assert STILL.time_independent("h")
    assert STILL.time_independent("v")
    assert not STILL.time_independent("turning")
    assert not STILL.time_independent("breathing")
    # A wave changes with time.
    assert not STILL.time_independent("wave")
    assert _held(None).time_independent("level")
    assert _held(1).time_independent("level")
    assert not _held(3).time_independent("level")
    assert not CacheSource("fixture:moving-bump").time_independent("density")


def _run(drawing, read) -> int:
    """How many times ``drawing``'s geometry is derived over :data:`TICKS`
    ticks of a running clock, each tick's geometry read; its shown time
    moving with them.
    """
    before = read.cache_info().misses
    for tick in range(TICKS):
        for member in _drawings(drawing):
            member._field_follow(F(tick, 60))
        for member in drawing.family_members_with_points():
            member.points  # noqa: B018
        if isinstance(drawing, FieldPicture):
            drawing.get_pixel_array()
        assert drawing.time == F(tick, 60)
    return read.cache_info().misses - before


def _clear():
    for cached in (
        lines._field_lines,
        contours._contour_levels,
        picture._picture_pixels,
        vectors._arrow_bands,
        displaced._displacements,
    ):
        cached.cache_clear()


@pytest.mark.parametrize(
    ("make", "read", "still", "moving"),
    [
        (
            lambda channel: FieldLines(STILL, channel, [(1, 0), (0.5, 0.5)], length=2),
            lines._field_lines,
            "v",
            "turning",
        ),
        (
            lambda channel: FieldContours(
                STILL, channel, (-1, 1), (-1, 1), levels=[0.25, 0.5], resolution=(9, 9)
            ),
            contours._contour_levels,
            "h",
            "breathing",
        ),
        (
            lambda channel: FieldPicture(
                STILL, channel, (-1, 1), (-1, 1), resolution=(8, 8)
            ),
            picture._picture_pixels,
            "h",
            "breathing",
        ),
        (
            lambda channel: FieldVectors(
                STILL, channel, (-1, 1), (-1, 1), step=0.5, bands=4
            ),
            vectors._arrow_bands,
            "v",
            "turning",
        ),
        (
            lambda channel: Displaced(line(), STILL, channel),
            displaced._displacements,
            "h",
            "breathing",
        ),
    ],
    ids=["lines", "contours", "picture", "vectors", "displaced"],
)
def test_a_still_channel_is_derived_once_and_a_moving_one_at_every_tick(
    make, read, still, moving
):
    _clear()
    assert _run(make(still), read) == 1
    _clear()
    assert _run(make(moving), read) == TICKS


def test_a_scene_s_static_field_lines_are_traced_once_and_report_each_tick():
    _clear()
    admission.DEMOTED.clear()
    session = Session.open(
        Path(plane_scenes.__file__),
        "StillLines",
        config={"pixel_width": 96, "pixel_height": 54},
    )
    try:
        instants = [F(tick, 60) for tick in range(0, 61, 4)]
        for t in instants:
            state = session.state_at(t)
            (node,) = (n for n in state.nodes if n.name == "still")
            assert {q.name: q.value for q in state.quantities[node.id]}[
                "field.time"
            ] == pytest.approx(float(t))
        # Each instant's state reads the lines' place: traced once for all.
        assert lines._field_lines.cache_info().misses == 1
    finally:
        session.close()
