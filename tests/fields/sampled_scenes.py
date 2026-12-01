"""A scene the sampled source's tests execute: its own functions, sampled
when the scene is made, drawn and asked about while nothing calls them.
"""

from __future__ import annotations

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
COLORING = ScaleColoring(["#000000", "#ff0000", "#ffff00", "#ffffff"], range=(-5, 9))


def level(point, t):
    """Every sample told apart, by its position on each axis and its time."""
    return point[0] + 3 * point[1] + 4 * t


def flow(point, t):
    return (1 + t, point[1] * t)


class Counted:
    """A scene's function that keeps how often it is called, and refuses
    (and keeps) every call once ``sealed``: one per function of one
    execution, kept on its scene.
    """

    def __init__(self, func):
        self.func = func
        self.calls = 0
        self.late = 0
        self.sealed = False

    def __call__(self, point, t):
        if self.sealed:
            self.late += 1
            raise AssertionError("a sampled function was called after its source")
        self.calls += 1
        return self.func(point, t)


class SampledDrawings(Scene):
    """Three pictures of ``level`` sampled at five instants, read between
    them by each rule, and arrows of ``flow``; a wait to 1, the last
    instant, then a frozen wait to 3/2, past it.
    """

    def construct(self):
        self.counters = [Counted(level) for _ in RULES] + [Counted(flow)]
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
            counter.sealed = True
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
