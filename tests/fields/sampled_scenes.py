"""A scene the sampled source's tests execute: its own functions, sampled
when the scene is made, drawn and asked about while nothing calls them.
"""

from __future__ import annotations

import math
from fractions import Fraction

from PIL.Image import Resampling

from arachne import DOWN, LEFT, RIGHT, UP, FieldPicture, FieldVectors, Scene
from arachne.fields import Grid, sampled
from arachne.mobject.three_d.coloring import ScaleColoring

#: Four by three samples one unit apart, centred on the origin: a picture
#: of (-2, 2) by (-1.5, 1.5) at four by three cells has its cells' centres
#: on the samples.
GRID = Grid((4, 3), (-1.5, -1.0), 1.0)
STEP = Fraction(1, 4)
COUNT = 5
RULES = ("previous", "nearest", "linear")
COLORING = ScaleColoring(["#000000", "#ff0000", "#ffff00", "#ffffff"], range=(-9, 9))


def level(point, t):
    """Every sample told apart, by its position on each axis and its time,
    in which it is not linear: a read between two instants by ``"linear"``
    is not the function's value there.
    """
    return point[0] + 3 * point[1] + 4 * math.cos(math.pi * t)


def flow(point, t):
    return (1 + t * t, point[1] * t)


def counted(func):
    """``func``, guarded: it keeps every call (``calls``) until ``seal()``,
    then keeps (``late``) and refuses every call. The guard is the closure's
    state, not an instance's: a function is copied in process as itself, so
    a copy made before sealing is sealed with it.
    """
    calls: list[tuple] = []
    late: list[tuple] = []
    sealed: list[bool] = []

    def guarded(*arguments):
        if sealed:
            late.append(arguments)
            raise AssertionError(f"called after its source was made: {arguments}")
        calls.append(arguments)
        return func(*arguments)

    guarded.calls = calls
    guarded.late = late
    guarded.seal = lambda: sealed.append(True)
    return guarded


class SampledDrawings(Scene):
    """Three pictures of ``level`` sampled at five instants, read between
    them by each rule, and arrows of ``flow``; a wait to 1, the last
    instant, then a frozen wait to 3/2, past it.
    """

    def construct(self):
        self.counters = [counted(level) for _ in RULES] + [counted(flow)]
        made = [
            sampled(counter, GRID, step=STEP, count=COUNT, between=rule)
            for counter, rule in zip(self.counters, RULES, strict=False)
        ]
        streams = sampled(
            self.counters[-1],
            GRID,
            step=STEP,
            count=COUNT,
            channel="flow",
            unit="u/s",
            rank="vector",
        )
        for counter in self.counters:
            counter.seal()
        previous, nearest, linear = (
            FieldPicture(
                source,
                "value",
                (-2, 2),
                (-1.5, 1.5),
                coloring=COLORING,
                resolution=GRID.shape,
                resampling_algorithm=Resampling.NEAREST,
            )
            for source in made
        )
        previous.shift(LEFT * 4 + UP * 2)
        nearest.shift(RIGHT * 4 + UP * 2)
        linear.shift(DOWN * 2)
        arrows = FieldVectors(streams, "flow", (-1.5, 1.5), (-1, 1), step=1)
        arrows.shift(DOWN * 2 + RIGHT * 4)
        self.add(previous, nearest, linear, arrows)
        self.wait(1)
        self.wait(0.5, frozen_frame=True)
