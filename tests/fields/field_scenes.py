"""Scenes the field drawings' tests execute."""

from __future__ import annotations

import numpy as np

from arachne import (
    DOWN,
    LEFT,
    PI,
    RIGHT,
    UP,
    Axes,
    Dot,
    FadeIn,
    FadeOut,
    FieldPicture,
    FieldVectors,
    Formula,
    Group,
    Rotate,
    Scene,
    T,
    X,
    Y,
    linear,
    sin,
    vec,
)
from arachne.fields import ArraySource, Grid
from tests.fields.fixtures import (
    PLANE,
    array_grid,
    bake_flow,
    bake_grid,
    bake_pair,
    scalar_step,
)

#: A field whose value is its source time, and one that moves.
CLOCK = Formula(dimension=2, clock=T + 0 * X, units={"clock": "s"})
WAVE = Formula(dimension=2, height=sin(2 * X - 3 * T), units={"height": "u"})
#: A vector field whose arrows' lengths at a foot of x are (x + 1) |1 - t|.
SWEEP = Formula(dimension=2, flow=vec((X + 1) * (1 - T), 0 * Y), units={"flow": "u/s"})


class ClockTable(Scene):
    """Each case of the source-time table, on a picture of the source time:
    a wait (0 to 1) and a play (1 to 2); held still at 2 and started again
    at 5/2; a wait to 3, a frozen wait to 4 and a wait to 9/2; then a play
    (9/2 to 11/2) during which ``late`` is put into a group already in the
    scene, at 5; a wait to 6. A copy and a grouped drawing run beside.
    """

    def construct(self):
        clock = FieldPicture(CLOCK, "clock", (-1, 1), (-1, 1), resolution=(4, 4))
        twin = clock.copy().shift(RIGHT * 3)
        inner = FieldPicture(WAVE, "height", (-1, 1), (-1, 1), resolution=(4, 4))
        held = Group(inner).shift(LEFT * 3)
        late = FieldPicture(CLOCK, "clock", (-1, 1), (-1, 1), resolution=(4, 4))
        late.shift(UP * 2)
        group = Group(Dot(DOWN * 2))
        dot = Dot(UP * 3)
        self.add(clock, twin, held, group, dot)
        self.wait(1)
        self.play(dot.animate.shift(RIGHT), run_time=1)
        clock.running = False
        self.wait(0.5)
        clock.running = True
        self.wait(0.5)
        self.wait(1, frozen_frame=True)
        self.wait(0.5)

        def join(mob):
            if self.time >= 5 and late not in group.submobjects:
                group.add(late)

        dot.add_updater(join)
        self.play(dot.animate.shift(LEFT), run_time=1)
        dot.remove_updater(join)
        self.wait(0.5)


class Moves(Scene):
    """Arrows of ``SWEEP`` moved by animations of their own, then inside a
    group, then faded out and in; and a picture rotated, on axes.
    """

    def construct(self):
        arrows = FieldVectors(SWEEP, "flow", (-1, 1), (-1, 1), step=0.5, bands=4)
        axes = Axes(x_range=[-2, 2, 1], y_range=[-2, 2, 1], x_length=4, y_length=2)
        picture = FieldPicture(
            WAVE, "height", (-1, 1), (-1, 1), axes=axes, resolution=(4, 4)
        )
        self.add(arrows, axes, picture)
        self.wait(0.25)
        self.play(arrows.animate.shift(RIGHT * 2), rate_func=linear, run_time=1)
        self.play(arrows.animate.scale(0.5), run_time=0.5)
        self.play(Rotate(arrows, PI / 2), run_time=0.5)
        box = Group(arrows)
        self.play(box.animate.shift(UP), rate_func=linear, run_time=1)
        self.play(FadeOut(arrows), run_time=0.25)
        self.play(FadeIn(arrows), run_time=0.25)
        self.play(Rotate(picture, PI / 2), run_time=0.5)
        self.wait(0.25)


class Fixtures(Scene):
    """The fixture grids in the plane drawn by both drawings: a picture and
    arrows of the bake grid and of the array grid; for 2 s.
    """

    def construct(self):
        region = ((-1.0, 0.5), (0.5, 1.0))
        baked = FieldPicture(bake_grid(PLANE), "level", *region, resolution=(4, 3))
        held = FieldPicture(
            array_grid(PLANE, steps=5), "level", *region, resolution=(4, 3)
        )
        flow = FieldVectors(array_grid(PLANE, steps=5), "flow", *region, step=0.5)
        baked_flow = FieldVectors(bake_flow(PLANE), "flow", *region, step=0.25)
        baked.shift(LEFT * 3)
        flow.shift(RIGHT * 3)
        baked_flow.shift(DOWN * 2)
        self.add(baked, held, flow, baked_flow)
        self.drawings = (baked, held, flow, baked_flow)
        self.wait(2)


class Uniform(Scene):
    """Arrows of a uniform field in one colour: one band."""

    def construct(self):
        source = ArraySource(
            Grid((3, 3), (0, 0), 1.0),
            {"v": np.tile([1.0, 0.5, 0.0], (3, 3, 1))},
            units={"v": "u"},
        )
        arrows = FieldVectors(source, "v", (0, 2), (0, 2), step=1, color="#FF0000")
        self.add(arrows)
        self.wait(0.5)


class NearestPicture(Scene):
    """A wave's picture of eight by four cells of one unit, each resampled to
    the nearest cell, over 2 s.
    """

    def construct(self):
        from PIL.Image import Resampling

        picture = FieldPicture(
            WAVE,
            "height",
            (-4, 4),
            (-2, 2),
            resolution=(8, 4),
            resampling_algorithm=Resampling.NEAREST,
        )
        self.add(picture)
        self.wait(2)


class SharedRows(Scene):
    """Arrows of 128 bands and a picture of one two-channel bake, over 1/2 s:
    the rows of each tick are resolved once and held by all.
    """

    def construct(self):
        source = bake_pair(PLANE)
        region = ((-1.0, 0.5), (0.5, 1.0))
        arrows = FieldVectors(source, "flow", *region, step=0.5, bands=128)
        picture = FieldPicture(source, "level", *region, resolution=(4, 3))
        self.add(arrows, picture)
        self.drawings = (arrows, picture)
        self.wait(0.5)


#: Four by three cells of 2 by 1 units centred on the origin, read nearest.
WIDE = Grid((4, 3), (-3.0, -1.0), (2.0, 1.0))


class LateCache(Scene):
    """An array grid of source seconds 0 to 1 (steps 1/2 apart, sample
    ``(i, j)`` of step ``k`` ``1000 i + 100 j + 100 k``: a step moves a
    value by a thirty-second of the colouring's range), brought in at scene
    second 2 with the default colouring, starting there: it runs to scene
    second 3. One picture cell a grid cell, each resampled to the nearest.
    """

    def construct(self):
        from PIL.Image import Resampling

        self.wait(2)
        cache = FieldPicture(
            ArraySource(
                WIDE,
                {
                    "level": np.stack(
                        [10 * scalar_step(WIDE, 0) + 100 * k for k in range(3)]
                    )
                },
                units={"level": "K"},
                interpolation="nearest",
                step=0.5,
            ),
            "level",
            (-4, 4),
            (-1.5, 1.5),
            resolution=(4, 3),
            resampling_algorithm=Resampling.NEAREST,
            start=2,
        )
        self.add(cache)
        self.wait(1)


class ArrowProbe(Scene):
    """Four red arrows of a uniform field ``(2, 0)``, their feet 3 apart at
    (0, 0), (3, 0), (0, 3) and (3, 3).
    """

    def construct(self):
        source = ArraySource(
            Grid((2, 2), (0, 0), 3.0),
            {"v": np.tile([2.0, 0.0, 0.0], (2, 2, 1))},
            units={"v": "u"},
        )
        arrows = FieldVectors(source, "v", (0, 3), (0, 3), step=3, color="#FF0000")
        self.add(arrows)
        self.wait(0.25)
