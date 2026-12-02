"""Three scenes for the speed benchmark (``run.py``).

- ``Chapter2D``: about a minute of a teaching chapter: a title, formula steps
  transformed into each other, a plotted function with a dot and a tangent
  moved by a tracker, a readout kept by an updater, labels, and holds of one
  to three seconds between beats;
- ``Heavy3D``: about twenty seconds of a fine surface on 3D axes under a
  rotating and moving camera;
- ``LongScene``: about five minutes of many cheap plays and long holds, with
  a few updaters.

The last play of each ``construct`` carries an explicit ``run_time`` keyword:
the runner's edit adds half a second to it.
"""

from __future__ import annotations

import numpy as np

from arachne import *


class Chapter2D(Scene):
    """A teaching chapter's minute: formulas, a plot and a moving tangent."""

    def construct(self):
        title = Text("Where a cubic turns", font_size=48)
        self.play(Write(title), run_time=2)
        self.wait(2)
        self.play(title.animate.scale(0.6).to_edge(UP), run_time=1)
        self.wait(1)

        steps = [
            MathTex("f(x)", "=", "x^3 - 3x"),
            MathTex("f'(x)", "=", "3x^2 - 3"),
            MathTex("f'(x)", "=", "3(x-1)(x+1)"),
            MathTex("f'(x)", "=", "0", r"\iff", r"x = \pm 1"),
        ]
        current = steps[0]
        self.play(Write(current), run_time=2)
        self.wait(2)
        for step in steps[1:]:
            self.play(TransformMatchingTex(current, step), run_time=1.5)
            self.wait(2)
            current = step
        self.play(current.animate.scale(0.7).to_corner(UR), run_time=1)
        self.wait(1)

        axes = Axes(
            x_range=[-2.5, 2.5, 1],
            y_range=[-3, 3, 1],
            x_length=7,
            y_length=4.8,
            tips=False,
        ).to_edge(DOWN, buff=0.4)
        graph = axes.plot(lambda x: x**3 - 3 * x, x_range=[-2.2, 2.2], color=BLUE)
        self.play(Create(axes), run_time=1.5)
        self.play(Create(graph), run_time=2)
        self.wait(1.5)

        x = ValueTracker(-2.0)
        dot = always_redraw(
            lambda: Dot(
                axes.c2p(x.get_value(), x.get_value() ** 3 - 3 * x.get_value())
            ).set_color(YELLOW)
        )
        tangent = always_redraw(
            lambda: TangentLine(
                graph, alpha=(x.get_value() + 2.2) / 4.4, length=2.5, color=RED
            )
        )
        slope_label = Text("slope", font_size=28).to_corner(UL).shift(DOWN * 0.9)
        slope = DecimalNumber(0, num_decimal_places=2, include_sign=True)
        slope.add_updater(
            lambda m: m.set_value(3 * x.get_value() ** 2 - 3).next_to(
                slope_label, RIGHT
            )
        )
        self.play(FadeIn(dot), Create(tangent), run_time=1)
        self.play(FadeIn(slope_label), FadeIn(slope), run_time=1)
        self.wait(2)

        for target, hold in ((-1.0, 3), (0.0, 2), (1.0, 3), (2.0, 2)):
            self.play(x.animate.set_value(target), run_time=3, rate_func=smooth)
            if target in (-1.0, 1.0):
                name = "local max" if target < 0 else "local min"
                label = Text(name, font_size=26, color=YELLOW)
                label.next_to(dot, UP if target < 0 else DOWN, buff=0.3)
                self.play(FadeIn(label, shift=UP * 0.2), run_time=1)
            self.wait(hold)

        box = SurroundingRectangle(current, color=YELLOW, buff=0.15)
        self.play(Create(box), run_time=1)
        self.wait(3)
        self.play(
            *(FadeOut(m) for m in self.mobjects),
            run_time=2,
        )


class Heavy3D(ThreeDScene):
    """A fine surface on 3D axes, the camera rotated and moved around it."""

    def construct(self):
        axes = ThreeDAxes(x_range=[-3, 3], y_range=[-3, 3], z_range=[-2, 2])
        surface = Surface(
            lambda u, v: axes.c2p(u, v, 0.8 * np.sin(u) * np.cos(v)),
            u_range=[-3, 3],
            v_range=[-3, 3],
            resolution=(40, 40),
            fill_opacity=0.8,
        )
        surface.set_fill_by_checkerboard(BLUE_D, TEAL_E)
        self.set_camera_orientation(phi=65 * DEGREES, theta=-50 * DEGREES)
        self.play(Create(axes), run_time=1)
        self.play(Create(surface), run_time=3)
        self.begin_ambient_camera_rotation(rate=0.25)
        self.wait(4)
        self.stop_ambient_camera_rotation()
        self.move_camera(phi=45 * DEGREES, theta=30 * DEGREES, run_time=3)
        self.play(surface.animate.stretch(0.5, 2), run_time=2)
        self.wait(2)
        self.move_camera(phi=75 * DEGREES, theta=-80 * DEGREES, run_time=3)
        self.play(
            Rotate(surface, angle=PI / 2, axis=OUT, about_point=axes.c2p(0, 0, 0)),
            run_time=2,
        )


class LongScene(Scene):
    """Five minutes of shapes, labels and transforms, with long holds."""

    def construct(self):
        shapes = (
            lambda: Circle(radius=1.2, color=BLUE),
            lambda: Square(side_length=2.2, color=GREEN),
            lambda: Triangle(color=YELLOW).scale(1.4),
            lambda: RegularPolygon(6, color=RED).scale(1.3),
            lambda: Star(5, outer_radius=1.4, color=PURPLE),
        )
        count = ValueTracker(0)
        counter = DecimalNumber(0, num_decimal_places=0).to_corner(UR)
        counter.add_updater(lambda m: m.set_value(count.get_value()))
        orbit = Dot(color=ORANGE).move_to(LEFT * 5.5 + DOWN * 2.5)
        anchor = LEFT * 5.5 + DOWN * 3.0
        self.add(counter)
        for k in range(20):
            if k == 6:
                self.add(orbit)
                orbit.add_updater(lambda m, dt: m.rotate(1.2 * dt, about_point=anchor))
            if k == 12:
                orbit.clear_updaters()
                self.remove(orbit)
            shape = shapes[k % len(shapes)]().set_fill(opacity=0.3)
            label = Text(f"Shape {k + 1}", font_size=30).next_to(shape, DOWN)
            self.play(FadeIn(shape), Write(label), count.animate.set_value(k + 1))
            self.wait(3)
            following = shapes[(k + 1) % len(shapes)]().set_fill(opacity=0.3)
            self.play(Transform(shape, following), run_time=1)
            self.wait(3)
            self.play(
                shape.animate.shift(RIGHT * 2).rotate(PI / 4),
                label.animate.shift(RIGHT * 2),
                run_time=1,
            )
            self.wait(3)
            self.play(FadeOut(shape), FadeOut(label), run_time=1)
            self.wait(2)
        self.play(
            counter.animate.move_to(ORIGIN).scale(2),
            run_time=2,
        )
