"""Scenes the tests of level curves, field lines, displaced objects and the
field findings execute.
"""

from __future__ import annotations

import numpy as np

from arachne import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Displaced,
    Dot,
    FadeIn,
    FadeOut,
    FieldContours,
    FieldLines,
    FieldPicture,
    FieldVectors,
    Formula,
    Group,
    Line,
    PlaneWave,
    Scene,
    T,
    VGroup,
    X,
    Y,
    linear,
    set_timing,
    sin,
    vec,
)
from arachne.fields import ArraySource, Grid
from arachne.mobject.fields.vectors import DEFAULT_ARROW_SCALE
from arachne.mobject.three_d.coloring import ScaleColoring
from tests.fields.fixtures import PLANE, array_grid, bake_flow, bake_grid

#: A bowl that breathes: its rim on the box (-1, 1) squared runs from 0.2 to
#: 3.8 and back, every pi seconds, so a level of 3.5 comes and goes while one
#: of 0.1 stays.
BOWL = Formula(dimension=2, h=(X * X + Y * Y) * (1 + 0.9 * sin(2 * T)))
#: A turning field: its lines are circles about the origin.
TURN = Formula(dimension=2, v=vec(-Y, X), units={"v": "u/s"})
#: A wave 2 long at 1.5 a second, and its sum with one 3 long going back.
WAVE = Formula(dimension=2, h=PlaneWave(wavelength=2, speed=1.5, amplitude=0.5))
PAIR = Formula(
    dimension=2,
    h=PlaneWave(wavelength=2, speed=1.5, amplitude=0.5)
    + PlaneWave(wavelength=3, speed=1, direction=LEFT, amplitude=0.3),
)


def row(count: int = 13, width: float = 6.0) -> VGroup:
    """``count`` dots in a row along the x axis, ``width`` wide, centred."""
    return VGroup(
        *(
            Dot(RIGHT * x, radius=0.06)
            for x in np.linspace(-width / 2, width / 2, count)
        )
    )


def line(width: float = 6.0, curves: int = 120) -> Line:
    """A straight line along the x axis, ``width`` wide, of ``curves``
    curves.
    """
    return Line(LEFT * width / 2, RIGHT * width / 2).insert_n_curves(curves - 1)


class Contours(Scene):
    """Level curves of ``BOWL`` at four levels, the last of which comes and
    goes; moved, scaled, faded out and in, and inside a group moved.
    """

    def construct(self):
        contours = FieldContours(
            BOWL,
            "h",
            (-1, 1),
            (-1, 1),
            levels=[0.1, 0.5, 1.5, 3.5],
            resolution=(24, 24),
        )
        self.add(contours)
        self.wait(0.5)
        self.play(contours.animate.shift(RIGHT * 2), rate_func=linear, run_time=1)
        self.play(contours.animate.scale(0.5), run_time=0.5)
        self.play(FadeOut(contours), run_time=0.5)
        self.play(FadeIn(contours), run_time=0.5)
        box = VGroup(contours)
        self.play(box.animate.shift(UP), rate_func=linear, run_time=1)
        self.wait(0.5)


class Lines(Scene):
    """Field lines of ``TURN`` from two seeds; moved."""

    def construct(self):
        lines = FieldLines(TURN, "v", [(1, 0), (0, 0.5)], length=8, step=0.05)
        self.add(lines)
        self.wait(0.5)
        self.play(lines.animate.shift(LEFT), rate_func=linear, run_time=1)


class Rows(Scene):
    """``WAVE`` on a line and on a row of dots, the dots in a group moved."""

    def construct(self):
        shown = Displaced(line(), WAVE, "h")
        beads = Displaced(row(), WAVE, "h")
        beads.shift(DOWN * 2)
        self.add(shown, beads)
        self.wait(0.5)
        box = VGroup(beads)
        self.play(box.animate.shift(UP), rate_func=linear, run_time=1)
        self.wait(0.5)


class PlaneFixtures(Scene):
    """The fixture grids in the plane drawn by level curves, field lines and
    displaced rows: of the bake grid and of the array grid; for 1 s.
    """

    def construct(self):
        region = ((-1.0, 0.5), (0.5, 1.0))
        held = array_grid(PLANE, steps=5)
        baked_levels = FieldContours(
            bake_grid(PLANE), "level", *region, levels=[120.0, 250.0], resolution=(8, 6)
        )
        held_levels = FieldContours(
            held, "level", *region, levels=[120.0, 250.0], resolution=(8, 6)
        )
        held_lines = FieldLines(held, "flow", [(-0.5, 0.75)], length=1, step=0.05)
        baked_lines = FieldLines(
            bake_flow(PLANE), "flow", [(-0.5, 0.75)], length=1, step=0.05
        )
        dots = VGroup(*(Dot([x, 0.75, 0], radius=0.04) for x in (-0.75, -0.25, 0.25)))
        held_row = Displaced(dots, held, "level", scale=0.001)
        baked_row = Displaced(dots.copy(), bake_grid(PLANE), "level", scale=0.001)
        held_shift = Displaced(dots.copy(), held, "flow", scale=0.05)
        baked_levels.shift(LEFT * 4 + UP)
        held_levels.shift(LEFT * 4 + DOWN * 2)
        held_lines.shift(RIGHT * 3 + UP)
        baked_lines.shift(RIGHT * 3 + DOWN * 2)
        held_row.shift(UP * 2)
        baked_row.shift(DOWN * 1)
        held_shift.shift(DOWN * 3)
        self.add(
            baked_levels,
            held_levels,
            held_lines,
            baked_lines,
            held_row,
            baked_row,
            held_shift,
        )
        self.wait(1)


class OutsideLater(Scene):
    """A picture of an array grid whose steps cover 1 s, shown for 2 s."""

    def construct(self):
        picture = FieldPicture(array_grid(PLANE), "level", (-1, 0.5), (0.5, 1))
        self.add(picture)
        self.wait(2)  # @outside


class TooFastLater(Scene):
    """A wave of 4 a second, its drawing's clock then made 8 times as fast,
    which shows it repeating every 1/32 s: under two ticks.
    """

    def construct(self):
        fast = Formula(dimension=2, h=PlaneWave(wavelength=2, frequency=4))
        picture = FieldPicture(fast, "h", (-1, 1), (-1, 1), resolution=(16, 16))
        self.add(picture)
        self.wait(0.5)
        picture.rate = 8  # @too-fast
        self.wait(0.5)


#: A wave of 10 a second: a period of 1/10 s, under two frames at 15 a
#: second and over two at 60.
QUICK = Formula(dimension=2, h=PlaneWave(wavelength=2, frequency=10))
#: A drawing of it made outside any scene.
MADE_BEFORE = FieldPicture(QUICK, "h", (-1, 1), (-1, 1), resolution=(16, 16))


class Aliased(Scene):
    """``QUICK`` drawn where it is made, and shown."""

    def construct(self):
        box = ((-1, 1), (-1, 1))
        picture = FieldPicture(QUICK, "h", *box, resolution=(16, 16))
        self.add(picture)  # @aliased
        self.wait(0.5)


class AliasedLater(Scene):
    """``QUICK`` drawn outside the scene, then shown in it."""

    def construct(self):
        self.wait(0.5)
        self.add(MADE_BEFORE)  # @aliased-later
        self.wait(0.5)


class AliasedUnshown(Scene):
    """``QUICK`` drawn in the scene and never shown."""

    def construct(self):
        FieldPicture(QUICK, "h", (-1, 1), (-1, 1), resolution=(16, 16))
        self.add(Dot())
        self.wait(0.5)


class AliasedWhenRun(Scene):
    """A wave of 2 a second shown, then its clock made 4 times as fast (a
    period of 1/8 s); and ``QUICK`` shown held still, then started.
    """

    def construct(self):
        slow = Formula(dimension=2, h=PlaneWave(wavelength=2, frequency=2))
        sped = FieldPicture(slow, "h", (-1, 1), (-1, 1), resolution=(16, 16))
        held = FieldPicture(QUICK, "h", (-1, 1), (-1, 1), resolution=(16, 16))
        held.running = False
        self.add(sped, held)
        self.wait(0.5)
        sped.rate = 4  # @by-rate
        self.wait(0.5)
        held.running = True  # @by-start
        self.wait(0.5)


def _late_join(scene: Scene, at: float) -> None:
    """Put a picture into a group the scene holds, inside a play from 1 to
    2, at the first tick at or after ``at``.
    """
    group = Group(Dot(DOWN * 2))
    late = FieldPicture(Formula(dimension=2, h=X), "h", (-1, 1), (-1, 1))
    dot = Dot(UP * 3)
    scene.add(group, dot)
    scene.wait(1)

    def join(mob):
        if scene.time >= at and late not in group.submobjects:
            group.add(late)

    dot.add_updater(join)
    scene.play(dot.animate.shift(RIGHT), run_time=1)  # @join
    dot.remove_updater(join)
    scene.wait(0.5)


class JoinOffGrid(Scene):
    """A picture put into a group a tick after 1, between two frames of a
    render at 15 frames a second.
    """

    def construct(self):
        _late_join(self, 61 / 60)


class JoinAtEnd(Scene):
    """A picture put into a group at the play's last tick."""

    def construct(self):
        _late_join(self, 2)


class TimedField(Scene):
    """Stepped timing declared on a field drawing."""

    def construct(self):
        picture = FieldPicture(
            Formula(dimension=2, h=sin(X - T)), "h", (-1, 1), (-1, 1), resolution=(8, 8)
        )
        self.add(picture)
        set_timing(picture, 3)  # @timed
        self.wait(0.5)


class LevelProbe(Scene):
    """The level curve 1 of ``X * X + Y * Y``, red: the unit circle."""

    def construct(self):
        bowl = Formula(dimension=2, h=X * X + Y * Y)
        self.add(
            FieldContours(
                bowl,
                "h",
                (-2, 2),
                (-2, 2),
                levels=[1.0],
                resolution=(81, 81),
                color="#FF0000",
            )
        )
        self.wait(0.25)


class LineProbe(Scene):
    """The field line of ``TURN`` through (1.5, 0), red: a circle of radius
    1.5.
    """

    def construct(self):
        self.add(FieldLines(TURN, "v", [(1.5, 0)], color="#FF0000", step=0.02))
        self.wait(0.25)


class RowProbe(Scene):
    """``WAVE`` on a red row of 13 dots 0.5 apart, and on a red line 8 wide
    above it, 1.5 up: both displaced by its height, each at once.
    """

    def construct(self):
        dots = row()
        dots.set_color("#FF0000")
        rest = line().shift(UP * 1.5).set_stroke("#FF0000", width=8)
        self.add(Displaced(dots, WAVE, "h"), Displaced(rest, WAVE, "h"))
        self.wait(1)


def _band_test_source() -> ArraySource:
    """Arrows pointing right, of lengths 1 to 2 spread evenly over a grid of
    48 by 27 feet, in an order that mixes neighbours' lengths.
    """
    columns, rows = 48, 27
    count = columns * rows
    lengths = 1 + np.arange(count) / (count - 1)
    order = (np.arange(count) * 389) % count
    grid = np.zeros((columns, rows, 3))
    grid[..., 0] = lengths[order].reshape(columns, rows)
    spacing = 16 / 9 * 8 / columns
    return ArraySource(
        Grid((columns, rows), (-8 * 8 / 9 + spacing / 2, -4 + spacing / 2), spacing),
        {"v": grid},
        units={"v": "u"},
        interpolation="nearest",
    )


class _Bands(Scene):
    """Arrows of lengths 1 to 2 coloured by length over the default scale's
    whole range, in ``bands`` colour bands, each 0.9 of the feet's step at
    its longest, so no two arrows overlap.
    """

    bands = 0

    def construct(self):
        source = _band_test_source()
        step = source.grid.spacing[0]
        low = np.asarray(source.grid.origin)
        arrows = FieldVectors(
            source,
            "v",
            (low[0], low[0] + step * 47),
            (low[1], low[1] + step * 26),
            step=step,
            length_scale=0.45 * step,
            coloring=ScaleColoring(DEFAULT_ARROW_SCALE, range=(1.0, 2.0)),
            bands=self.bands,
        )
        self.add(arrows)
        self.wait(0.25)


class Bands32(_Bands):
    bands = 32


class Bands64(_Bands):
    bands = 64


class PlaneDrawingsAt(Scene):
    """Level curves, field lines and displaced rows of moving sources, for
    the frames two frame rates share.
    """

    def construct(self):
        contours = FieldContours(
            BOWL, "h", (-1, 1), (-1, 1), levels=4, resolution=(16, 16)
        )
        lines = FieldLines(
            Formula(dimension=2, v=vec(-Y, X) * (1 + 0.5 * sin(T))),
            "v",
            [(1, 0), (0.5, 0)],
            step=0.05,
        )
        shown = Displaced(line(4.0, 60), PAIR, "h")
        beads = Displaced(row(9, 4.0), PAIR, "h")
        contours.shift(LEFT * 4)
        lines.shift(RIGHT * 4)
        shown.shift(UP * 2)
        beads.shift(DOWN * 2)
        self.add(contours, lines, shown, beads)
        self.wait(1)
        self.play(contours.animate.shift(UP), run_time=1)


class StillLines(Scene):
    """Field lines of a field that does not change, running for 1 s."""

    def construct(self):
        still = FieldLines(TURN, "v", [(1, 0), (0.5, 0.5)], length=2)
        self.add(still)
        self.wait(1)


#: A field that does not change: a bowl and a spiral's flow.
STILL = Formula(dimension=2, h=X * X + Y * Y - 1, v=vec(-Y, X + 0.3 * Y))


class StillDrawings(Scene):
    """Each drawing of ``STILL``, running for 1 s."""

    def construct(self):
        self.add(
            FieldPicture(STILL, "h", (-1, 1), (-1, 1), resolution=(16, 16)).shift(
                LEFT * 5 + UP * 2
            ),
            FieldContours(
                STILL,
                "h",
                (-1.5, 1.5),
                (-1.5, 1.5),
                levels=[-0.5, 0, 1],
                resolution=(24, 24),
            ).shift(LEFT * 1.5 + UP * 2),
            FieldLines(STILL, "v", [(0.5, 0), (1, 0)], length=3).shift(
                RIGHT * 2 + UP * 2
            ),
            FieldVectors(STILL, "v", (-1, 1), (-1, 1), step=0.5, bands=4).shift(
                RIGHT * 5 + DOWN * 2
            ),
            Displaced(line(4.0, 32), STILL, "h", scale=0.2).shift(LEFT * 3 + DOWN * 2),
        )
        self.wait(1)
