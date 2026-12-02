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

from arachne import DOWN, LEFT, RIGHT, UP, Dot, FieldPicture, Formula, Scene, T, X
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
