"""Scenes the tests of :func:`arachne.quantities.value_now` execute: a field
drawing on a clock of its own, read from inside the scene by updaters in
each position relative to its driver, and between plays.

Each reading is noted on the scene as ``(where, t, answer, shown)``: who
read, the scene time it read at, what ``value_now`` answered and the source
time the drawing showed then (``drawing.time``, the driven state).
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

from arachne import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Dot,
    FieldContours,
    FieldPicture,
    FieldVectors,
    Formula,
    Group,
    Scene,
    T,
    X,
    Y,
    linear,
    vec,
)
from arachne.assets.timing import set_timing
from arachne.fields import ArraySource, Grid
from arachne.quantities import PointProbe, value_at, value_now

#: A field whose value at ``x`` and source time ``s`` is ``x + 10 s``.
LEVEL = Formula(dimension=2, level=X + 10 * T, units={"level": "K"})
#: The drawing's clock: source time ``RATE * (tick - START)``.
START = Fraction(1, 2)
RATE = 2
#: Where the readouts read, in scene units (the drawing is not moved).
PROBE = (0.5, 0.0)


def level(t: Fraction) -> float:
    """``LEVEL`` at ``PROBE`` at the source time of scene time ``t``'s tick."""
    tick = Fraction(int(t * 60), 60)
    return PROBE[0] + 10 * float(RATE * (tick - START))


class Readouts(Scene):
    """A picture of ``LEVEL`` read by a mobject's updater and by a scene
    updater registered before the picture joined (both run before its
    driver), and by the script between plays; a wait, a play and a wait.

    Beside it, for the answers that are not values: ``meter``, a plain dot;
    ``grid``, a picture of a field held on a grid of 3 by 3 cells about the
    origin, read at a point off it; ``away``, a picture never added.
    """

    def construct(self):
        self.readings = []
        picture = FieldPicture(
            LEVEL, "level", (-1, 1), (-1, 1), resolution=(4, 4), start=START, rate=RATE
        )
        held = ArraySource(
            Grid((3, 3), (-1, -1), 1.0),
            {"v": np.arange(9.0).reshape(3, 3)},
            units={"v": "u"},
        )
        grid = FieldPicture(held, "v", (-1, 1), (-1, 1), resolution=(3, 3))
        grid.shift(LEFT * 4)
        away = FieldPicture(LEVEL, "level", (-1, 1), (-1, 1), resolution=(4, 4))
        meter = Dot(DOWN * 2)
        self.picture, self.grid, self.away, self.meter = picture, grid, away, meter

        def note(where):
            found = value_now(self, picture, "level", PROBE)
            self.readings.append((where, self.time, found, picture.time))

        meter.add_updater(lambda m: note("mobject"))
        self.add_updater(lambda dt: note("scene"))
        self.add(meter, picture, grid)
        note("script")
        self.others = {
            "meter": value_now(self, meter, "level", PROBE),
            "off_grid": value_now(self, grid, "v", (-4.0, 3.0)),
            "on_grid": value_now(self, grid, "v", (-4.0, 0.0)),
            "channel": value_now(self, picture, "pressure", PROBE),
            "away": value_now(self, away, "level", PROBE),
            "grid_space": value_now(self, picture, "level", (0, 0), "grid"),
        }
        self.others_at = self.time
        self.wait(0.5)
        note("script")
        self.play(meter.animate.shift(RIGHT), run_time=1)
        note("script")
        self.wait(0.25)
        note("script")


class SteppedReadouts(Scene):
    """The picture of :class:`Readouts` in a scene with stepped timing
    declared on another mobject, whose clock then runs the picture's driver
    last of all: read by a mobject's updater, by a scene updater registered
    before the picture joined and by one registered after it.
    """

    def construct(self):
        self.readings = []
        picture = FieldPicture(
            LEVEL, "level", (-1, 1), (-1, 1), resolution=(4, 4), start=START, rate=RATE
        )
        meter = Dot(DOWN * 2)
        sketch = Dot(UP * 2)
        self.picture = picture

        def note(where):
            found = value_now(self, picture, "level", PROBE)
            self.readings.append((where, self.time, found, picture.time))

        meter.add_updater(lambda m: note("mobject"))
        self.add_updater(lambda dt: note("scene"))
        self.add(meter, picture, sketch)
        self.add_updater(lambda dt: note("scene_after"))
        set_timing(sketch, 12)
        self.wait(0.5)
        self.play(sketch.animate.shift(RIGHT), run_time=1)
        note("script")


class EarlyValueAt(Scene):
    """Asks ``value_at`` for a picture's value at the scene's present
    instant before the record has kept a capture: at 0, before any play.
    """

    def construct(self):
        picture = FieldPicture(LEVEL, "level", (-1, 1), (-1, 1), resolution=(4, 4))
        self.add(picture)
        record = self.record
        probe = PointProbe(record.origin(picture).id, "level", PROBE)
        value_at(record, self.time, [probe])


#: ``x + 10 s`` and the vector ``(x, 0)``, for the drawings that have no
#: points of their own.
SLOPE = Formula(
    dimension=2,
    level=X + 10 * T,
    flow=vec(X, 0 * Y),
    units={"level": "K", "flow": "u"},
)
#: The composites' move: right by ``SHIFT`` units, linearly, from
#: ``MOVE_START`` for 1 s.
SHIFT = 2
MOVE_START = Fraction(1, 4)


class MovedComposites(Scene):
    """Level curves and arrows of ``SLOPE`` (drawings whose placement is
    their members') shifted right together by a linear play, read at
    ``PROBE`` by a mobject's updater, which runs before their driver.
    """

    def construct(self):
        self.readings = []
        contours = FieldContours(
            SLOPE, "level", (-1, 1), (-1, 1), levels=[0.0], resolution=(9, 9)
        )
        arrows = FieldVectors(SLOPE, "flow", (-1, 1), (-1, 1), step=0.5)
        meter = Dot(DOWN * 2)
        self.contours, self.arrows = contours, arrows

        def note(m):
            self.readings.append(
                (
                    self.time,
                    value_now(self, contours, "level", PROBE),
                    value_now(self, arrows, "flow", PROBE),
                )
            )

        meter.add_updater(note)
        self.add(meter, contours, arrows)
        self.wait(MOVE_START)
        self.play(
            contours.animate.shift(RIGHT * SHIFT),
            arrows.animate.shift(RIGHT * SHIFT),
            rate_func=linear,
            run_time=1,
        )
        self.wait(0.25)


class Removed(Scene):
    """A picture moved by a play and removed by the script after it, and a
    picture never added, each read after the removal.
    """

    def construct(self):
        picture = FieldPicture(LEVEL, "level", (-1, 1), (-1, 1), resolution=(4, 4))
        never = FieldPicture(LEVEL, "level", (-1, 1), (-1, 1), resolution=(4, 4))
        self.add(picture)
        self.play(picture.animate.shift(RIGHT), run_time=0.5)
        self.remove(picture)
        self.after_removal = (
            value_now(self, picture, "level", PROBE),
            value_now(self, never, "level", PROBE),
        )
        self.wait(0.25)


#: The tick ``late`` joins at: between two frames at 15 frames a second.
JOIN = Fraction(61, 60)


class LateJoin(Scene):
    """A picture of ``LEVEL`` made at 0 (source time 0) and put into a group
    already in the scene by a scene updater that reads ``dt``, so runs at
    every tick: at ``JOIN``, inside a play from 1 to 2. It is read there,
    and by a mobject's updater at each instant it runs at.
    """

    def construct(self):
        self.readings = []
        late = FieldPicture(LEVEL, "level", (-1, 1), (-1, 1), resolution=(4, 4))
        group = Group(Dot(DOWN * 2))
        dot = Dot(UP * 3)
        self.late = late

        def join(dt):
            if dt >= 0 and self.time >= JOIN and late not in group.submobjects:
                group.add(late)
                self.joined = (self.time, value_now(self, late, "level", PROBE))

        dot.add_updater(
            lambda m: self.readings.append(
                (self.time, value_now(self, late, "level", PROBE))
            )
        )
        self.add(group, dot)
        self.wait(1)
        self.add_updater(join)
        self.play(dot.animate.shift(RIGHT), run_time=1)
        self.remove_updater(join)
        self.wait(0.25)
