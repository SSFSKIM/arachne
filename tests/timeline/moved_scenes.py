"""Scenes the moved set is read from: a painted parent standing still while
the dot it holds moves, a surface standing still while a dot it holds
moves apart from it, a square moving wholly outside the frame, two
overlapping squares of which the lower moves beside a square moving alone,
an illustration drawn 12 times a second moved by an animation, the same
with line boil, and a still moved.

Frames here are drawn at 480 x 270 over CE's 8-unit frame height: 33.75
pixels a unit.
"""

from __future__ import annotations

import numpy as np

from arachne import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    Boil,
    Dot,
    Square,
    Still,
    Surface,
    ThreeDScene,
    linear,
    set_timing,
)

RED = "#FF0000"
BLUE = "#0000FF"
GREEN = "#00FF00"
YELLOW = "#FFFF00"

#: How far the moving dot, the moving squares and the illustrations go, in
#: units, and over how long.
SHIFT = 3
RUN = 0.5
#: The illustrations' drawings a second.
DRAWINGS = 12
#: The boiled one's boil: changes 20 times a second, so between two
#: drawings too, its points moved by up to 4 px (1080ths of the frame's
#: shorter side): a pixel of the frames here.
BOIL = Boil(rate=20, amplitude=4.0, seed=1)


class StillParent(ThreeDScene):
    """A square holding a dot, which moves right while the square stands."""

    def construct(self):
        parent = Square(side_length=2, color=RED, fill_opacity=1, stroke_width=0)
        dot = Dot(color=YELLOW).move_to(parent)
        parent.add(dot)
        self.add(parent.move_to(LEFT * 2))
        self.play(dot.animate.shift(RIGHT * SHIFT), run_time=RUN, rate_func=linear)


class SurfaceWithChild(ThreeDScene):
    """A flat surface holding a dot of its own, beside it, which moves up
    while the surface stands: the surface's faces are one drawable, the dot
    another.
    """

    def construct(self):
        surface = Surface(
            lambda u, v: np.array([u, v, 0.0]),
            u_range=(-1, 1),
            v_range=(-1, 1),
            resolution=(4, 4),
        ).move_to(LEFT * 3)
        dot = Dot(color=YELLOW).move_to(RIGHT * 2 + DOWN)
        surface.add(dot)
        self.add(surface)
        self.play(dot.animate.shift(UP * 1.5), run_time=RUN, rate_func=linear)


class OffFrame(ThreeDScene):
    """A square moving up wholly left of the frame, and one standing in it."""

    def construct(self):
        away = Square(side_length=1, color=RED, fill_opacity=1, stroke_width=0)
        shown = Square(side_length=1, color=BLUE, fill_opacity=1, stroke_width=0)
        self.add(away.move_to(LEFT * 12), shown)
        self.play(away.animate.shift(UP * 2), run_time=RUN, rate_func=linear)


class Overlapping(ThreeDScene):
    """A red square moving left under a blue one that half covers it, and a
    green square moving down alone, far from both.
    """

    def construct(self):
        lower = Square(side_length=2, color=RED, fill_opacity=1, stroke_width=0)
        upper = Square(side_length=2, color=BLUE, fill_opacity=1, stroke_width=0)
        lone = Square(side_length=1, color=GREEN, fill_opacity=1, stroke_width=0)
        self.add(lower.move_to(RIGHT), upper.move_to(RIGHT * 2))
        self.add(lone.move_to(LEFT * 4 + UP * 2))
        self.play(
            lower.animate.shift(LEFT * 0.5),
            lone.animate.shift(DOWN * 1),
            run_time=RUN,
            rate_func=linear,
        )


class Stepped(ThreeDScene):
    """A square declared an illustration drawn 12 times a second, moved
    right by an animation.
    """

    def construct(self):
        square = Square(side_length=1, color=RED, fill_opacity=1, stroke_width=0)
        self.add(square.move_to(LEFT * 3))
        set_timing(square, DRAWINGS)
        self.play(square.animate.shift(RIGHT * SHIFT), run_time=RUN, rate_func=linear)


class Boiled(ThreeDScene):
    """:class:`Stepped` with an outline, boiled."""

    def construct(self):
        square = Square(side_length=1, color=BLUE, fill_opacity=1, stroke_width=4)
        self.add(square.move_to(LEFT * 3))
        set_timing(square, DRAWINGS, boil=BOIL)
        self.play(square.animate.shift(RIGHT * SHIFT), run_time=RUN, rate_func=linear)


class StillMoved(ThreeDScene):
    """A still moved right, its one frame on display throughout."""

    def construct(self):
        still = Still("fixture:swatch").move_to(LEFT * 2)
        self.add(still)
        self.play(still.animate.shift(RIGHT * SHIFT), run_time=RUN, rate_func=linear)
