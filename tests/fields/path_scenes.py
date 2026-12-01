"""Scenes the trajectories' tests execute."""

from __future__ import annotations

from arachne import (
    BLUE,
    DOWN,
    LEFT,
    RED,
    RIGHT,
    VX,
    VY,
    Axes,
    Group,
    Law,
    Scene,
    Trajectory,
    vec,
)

#: A turn to the left proportional to speed: a circle of radius
#: speed / OMEGA, a whole turn every 2 pi / OMEGA seconds.
OMEGA = 1.5
TURNING = Law(vec(-OMEGA * VY, OMEGA * VX))
#: A constant pull down.
FALL = Law((0, -2))


class Turns(Scene):
    """Two paths from the origin under ``TURNING`` at speed 1.5, so circles
    of radius 1: ``right`` heading right (about (0, 1)) and ``up`` heading up
    (about (-1, 0)). ``up`` is moved left by 1 from 2 to 3, held still from 3
    to 7/2, and runs again from there; both last 5 s of their time.
    """

    def construct(self):
        right = Trajectory(
            TURNING, (0, 0), (1.5, 0), duration=5, color=RED, stroke_width=16
        )
        up = Trajectory(
            TURNING, (0, 0), (0, 1.5), duration=5, color=BLUE, stroke_width=16
        )
        self.add(right, up)
        self.wait(2)
        self.play(up.animate.shift(LEFT), run_time=1)
        up.running = False
        self.wait(0.5)
        up.running = True
        self.wait(3.5)


class Falls(Scene):
    """A fall under ``FALL`` placed on axes (one unit a unit, the axes'
    origin at the scene's (-2, -1)), from (0, 1) heading right at 1, over
    2 s; a copy of it moved down by 1, a copy left as it is, and a turning
    path inside a group, all made before the scene's first instant.
    """

    def construct(self):
        axes = Axes(x_range=[0, 4, 1], y_range=[-2, 2, 1], x_length=4, y_length=4)
        axes.move_to([0.0, -1.0, 0.0])
        fall = Trajectory(FALL, (0, 1), (1, 0), duration=2, axes=axes)
        moved = fall.copy().shift(DOWN)
        twin = fall.copy()
        grouped = Trajectory(TURNING, (0, 0), (1.5, 0), duration=1)
        held = Group(grouped).shift(RIGHT * 3)
        self.axes = axes
        self.add(axes, fall, moved, twin, held)
        self.wait(3)


class Rates(Scene):
    """A path under ``TURNING`` at speed 1.5 from the origin heading right,
    first shown in the scene at 0; its clock's rate set to 2 at 1 s.
    """

    def construct(self):
        path = Trajectory(TURNING, (0, 0), (1.5, 0), duration=5)
        self.add(path)
        self.wait(1)
        path.rate = 2
        self.wait(1)


class Ends(Scene):
    """A path that would leave its source's domain within its duration: a
    wind of nothing over the box from -1 to 1, crossed heading right at 1
    from the origin, over 2 s. It is refused where it is made.
    """

    def construct(self):
        from arachne import Formula, X, Y, reading

        wind = Formula(dimension=2, w=vec(0 * X, 0 * Y), domain=((-1, 1), (-1, 1)))
        out = Trajectory(Law(reading(wind, "w")), (0, 0), (1, 0), duration=2)
        self.add(out)
        self.wait(2)
