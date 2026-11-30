"""Scenes the core's report is read from: a square sliding across the frame,
two opaque planes crossing, a thin line, an opaque wall with a square behind
it, labels fixed in the frame over a surface, a surface under a camera that
turns, a shape with a piece outside the frame, a sphere alone and cut by a
plane, and a scene whose code found what refuses drawing it.

A scene and the one that leaves an object out share ``construct``, so every
mobject they both make has the same stable id in both.
"""

from __future__ import annotations

import numpy as np

from arachne import (
    DEGREES,
    IN,
    LEFT,
    RIGHT,
    UP,
    Dot,
    Line,
    PMobject,
    Rectangle,
    Sphere,
    Square,
    Surface,
    ThreeDScene,
    linear,
)

RED = "#FF0000"
BLUE = "#0000FF"
YELLOW = "#FFFF00"
GREEN = "#00FF00"


class Sliding(ThreeDScene):
    """A red square crossing the frame from left to right in one second."""

    def construct(self):
        square = Square(side_length=1, color=RED, fill_opacity=1, stroke_width=0)
        self.add(square.move_to(LEFT * 5))
        self.play(square.animate.move_to(RIGHT * 5), run_time=1, rate_func=linear)


class Crossed(ThreeDScene):
    """Two opaque planes through the origin, turned about the vertical axis
    by 30 degrees each way: the red one is nearer on the left of the frame,
    the blue one on the right, and they meet on the vertical line through
    the frame's centre.
    """

    def construct(self):
        red = Square(side_length=4, color=RED, fill_opacity=1, stroke_width=0)
        blue = Rectangle(width=4, height=4, color=BLUE, fill_opacity=1, stroke_width=0)
        self.add(red.rotate(30 * DEGREES, axis=UP), blue.rotate(-30 * DEGREES, axis=UP))
        self.wait(0.2)


class Thin(ThreeDScene):
    """A yellow line about one pixel wide at 480 x 270."""

    def construct(self):
        self.add(
            Line(
                LEFT * 3 + UP * 0.5, RIGHT * 3 + UP * 0.5, color=YELLOW, stroke_width=3
            )
        )
        self.wait(0.2)


class Walled(ThreeDScene):
    """An opaque wall, a small square wholly behind it, and a short thin line
    beside them; ``left_out`` makes the line and never adds it.
    """

    left_out = False

    def construct(self):
        wall = Square(side_length=2, color=BLUE, fill_opacity=1, stroke_width=0)
        hidden = Rectangle(
            width=0.5, height=0.5, color=RED, fill_opacity=1, stroke_width=0
        )
        line = Line([2, 2, 0], [2.3, 2, 0], stroke_width=2)
        self.add(wall, hidden.shift(IN))
        if not self.left_out:
            self.add(line)
        self.wait(0.2)


class WalledWithoutLine(Walled):
    left_out = True


class Labelled(ThreeDScene):
    """A flat surface, an opaque square label and a translucent one fixed in
    the frame over it, away from the surface's face boundaries.
    """

    def construct(self):
        surface = Surface(
            lambda u, v: np.array([u, v, 0.0]),
            u_range=(-2, 2),
            v_range=(-2, 2),
            resolution=(4, 4),
        )
        opaque = Square(side_length=0.6, color=YELLOW, fill_opacity=1, stroke_width=0)
        clear = Rectangle(
            width=0.6, height=0.6, color=GREEN, fill_opacity=0.5, stroke_width=0
        )
        self.add(surface)
        self.add_fixed_in_frame_mobjects(
            opaque.move_to(LEFT * 1.5 + UP * 0.5), clear.move_to(RIGHT * 1.5 + UP * 0.5)
        )
        self.wait(0.2)


class Orbited(ThreeDScene):
    """A surface and a dot that moves, then the camera turning about them."""

    def construct(self):
        self.set_camera_orientation(phi=60 * DEGREES, theta=-45 * DEGREES)
        surface = Surface(
            lambda u, v: np.array([u, v, 0.3 * u * v]),
            u_range=(-1.5, 1.5),
            v_range=(-1.5, 1.5),
            resolution=(4, 4),
        )
        dot = Dot([1, 1, 0], color=RED)
        self.add(surface, dot)
        self.play(dot.animate.shift(LEFT * 2), run_time=0.4, rate_func=linear)
        self.move_camera(theta=-20 * DEGREES, run_time=0.4)


class Stray(ThreeDScene):
    """A square, and a rectangle one of whose two pieces lies outside the
    frame, the other inside it, clear of its edges.
    """

    def construct(self):
        square = Square(side_length=0.5, color=BLUE, fill_opacity=1, stroke_width=0)
        stray = Rectangle(
            width=0.5, height=0.5, color=RED, fill_opacity=1, stroke_width=0
        )
        far = Rectangle(width=0.5, height=0.5).move_to(RIGHT * 10)
        stray.append_vectorized_mobject(far)
        self.add(square.move_to(LEFT * 2), stray.move_to(RIGHT * 2, aligned_edge=LEFT))
        self.wait(0.2)


class StrayCloud(ThreeDScene):
    """A point cloud of two points: one near the frame's centre, the other
    far outside the frame.
    """

    def construct(self):
        cloud = PMobject(stroke_width=4)
        cloud.add_points(np.array([[0.0, 1.0, 0.0], [0.0, 30.0, 0.0]]), color=YELLOW)
        self.add(cloud)
        self.wait(0.2)


class Globe(ThreeDScene):
    """A sphere seen from above, whose back faces only its own front faces
    hide; ``cut`` adds an opaque plane below its centre, which hides its
    bottom cap behind its top, still shown at every pixel the sphere covers.
    """

    cut = False

    def construct(self):
        self.add(Sphere(radius=1, resolution=(12, 12)))
        if self.cut:
            plane = Square(side_length=4, color=BLUE, fill_opacity=1, stroke_width=0)
            self.add(plane.shift(0.5 * IN))
        self.wait(0.2)


class GlobeCut(Globe):
    cut = True


class Refused(ThreeDScene):
    """A square, in a scene whose code found what refuses drawing it."""

    def construct(self):
        from arachne.lint.raised import found

        found("annotation.anchor_unknown", "an anchor no rig has")
        self.add(Square(side_length=1, color=RED, fill_opacity=1))
        self.wait(0.2)
