"""Scenes ``cpu_bytes.sh`` draws besides ``cpu_bytes_scenes``: each uses nothing of the GPU build,
and each exists only at the head. ``base_head.sh`` draws ``cpu_bytes_scenes`` with a base commit's
engine too, where a name added since cannot be imported, so a scene of a name added since lives
here: drawn with and without the GPU build at one revision, and never at the base.
"""

from __future__ import annotations

from arachne import (
    BLUE,
    DOWN,
    LEFT,
    RED,
    RIGHT,
    UP,
    VX,
    VY,
    Axes,
    BoxShape,
    CacheSource,
    ComplexPlot,
    ContourPlot,
    DensityPlot,
    Displaced,
    Dot,
    ErrorBars,
    FadeIn,
    FieldContours,
    FieldLines,
    FieldPicture,
    FieldVectors,
    Fluid,
    Formula,
    Histogram,
    Inflow,
    Law,
    Line,
    ListLinePlot,
    Outflow,
    PlaneWave,
    RegionPlot,
    ScaleColoring,
    ScatterPlot,
    Scene,
    Slip,
    Still,
    T,
    Trajectory,
    VGroup,
    X,
    Y,
    sin,
    vec,
)


class ManifestStill(Scene):
    """A still opened through its asset's manifest, with no effect: a CPU frame."""

    def construct(self):
        still = Still("fixture:swatch").shift(DOWN)
        self.play(FadeIn(still), run_time=0.5)
        self.play(still.animate.shift(2 * RIGHT).scale(0.5), run_time=0.5)
        self.wait(0.5)


class PlotFamilies(Scene):
    """The plot families in a 2D scene: paths, and pictures Cairo draws."""

    def construct(self):
        axes = Axes(x_range=[-2, 2, 1], y_range=[-2, 2, 1], x_length=3, y_length=3)
        contour = ContourPlot(
            lambda x, y: x * x + y * y,
            (-2, 2),
            (-2, 2),
            levels=3,
            filled=True,
            axes=axes,
        )
        region = RegionPlot(lambda x, y: 1 - x * x - y * y, (-2, 2), (-2, 2), axes=axes)
        density = DensityPlot(lambda x, y: x * y, (-1, 1), (-1, 1), resolution=(24, 24))
        domain = ComplexPlot(lambda z: z * z, (-1, 1), (-1, 1), resolution=(24, 24))
        data = [(-1.5, -1), (-0.5, 1), (0.5, 0), (1.5, 1.5)]
        listed = [
            ScatterPlot(data, axes=axes),
            ListLinePlot(data, axes=axes),
            ErrorBars(data, [0.25, 0.5, 0.25, 0.5], axes=axes),
            Histogram([-1.5, -1, -0.2, 0.1, 0.4, 1.2], bins=4, axes=axes),
        ]
        density.shift(4 * LEFT + UP)
        domain.shift(4 * RIGHT + UP)
        self.add(axes, contour, region)
        self.play(FadeIn(density), FadeIn(domain), *map(FadeIn, listed), run_time=0.5)
        self.play(domain.animate.shift(DOWN), run_time=0.5)


class FieldDrawings(Scene):
    """A wave's colour picture and a field's arrows on the scene's clock, moved:
    an image and paths Cairo draws, derived from their sources at each frame.
    """

    def construct(self):
        wave = Formula(dimension=2, height=sin(2 * X - 3 * T), units={"height": "u"})
        swirl = Formula(dimension=2, flow=vec(-Y, X) * (1 + 0.5 * sin(T)))
        picture = FieldPicture(wave, "height", (-3, 3), (-2, 2), resolution=(48, 32))
        arrows = FieldVectors(
            swirl, "flow", (-2, 2), (-1.5, 1.5), step=0.5, length_scale=0.3
        )
        picture.shift(3 * LEFT)
        arrows.shift(3 * RIGHT)
        self.add(picture, arrows)
        self.wait(0.5)
        self.play(arrows.animate.shift(DOWN).scale(0.75), run_time=0.5)


class CacheDrawings(Scene):
    """A simulation's cache read from its mapped files: its density as a colour
    picture and its flux as arrows, on the scene's clock at half speed, moved.
    """

    def construct(self):
        cache = CacheSource("fixture:moving-bump")
        picture = FieldPicture(cache, "density", (-6, 6), (-1, 1), resolution=(60, 10))
        arrows = FieldVectors(
            cache, "flux", (-6, 6), (-1, 1), step=1, length_scale=0.25, rate=0.5
        )
        picture.shift(UP)
        arrows.shift(2 * DOWN)
        self.add(picture, arrows)
        self.wait(0.5)
        self.play(arrows.animate.shift(UP).scale(0.75), run_time=0.5)


class FluidDrawings(Scene):
    """A stream past a box, computed as it enters: its dye as a colour picture,
    one picture cell a fluid cell, and its velocity as arrows, on the scene's
    clock: an image and paths Cairo draws from the fluid's bake.
    """

    def construct(self):
        flow = Fluid(
            (-4, 4),
            (-1.5, 1.5),
            cell=0.125,
            viscosity=0.005,
            speed=1.0,
            length=0.5,
            duration=1,
            lead=0.25,
            left=Inflow(1.0, dye=[(-0.5, 0.5, 1.0)]),
            right=Outflow(),
            bottom=Slip(),
            top=Slip(),
        )
        flow.obstacle(BoxShape(0.5, 0.5, at=(-2, 0)))
        self.add(flow)
        picture = FieldPicture(
            flow.source,
            "dye",
            flow.x_range,
            flow.y_range,
            resolution=flow.cells,
            coloring=ScaleColoring(["#10223A", "#F2C14E"], range=(0, 1)),
        )
        arrows = FieldVectors(
            flow.source,
            "velocity",
            flow.inner_x_range,
            flow.inner_y_range,
            step=0.5,
            length_scale=0.4,
        )
        self.add(picture, arrows)
        self.wait(1)


class PlaneFieldDrawings(Scene):
    """Level curves of a breathing bowl, field lines of a pulsing swirl, and a
    wave on a line and on a row of dots, on the scene's clock, moved: paths
    Cairo draws, derived from their sources at each frame.
    """

    def construct(self):
        bowl = Formula(dimension=2, h=(X * X + Y * Y) * (1 + 0.5 * sin(2 * T)))
        swirl = Formula(dimension=2, v=vec(-Y, X) * (1 + 0.5 * sin(T)))
        wave = Formula(dimension=2, h=PlaneWave(wavelength=2, speed=1.5, amplitude=0.4))
        contours = FieldContours(bowl, "h", (-1.5, 1.5), (-1.5, 1.5), levels=5)
        lines = FieldLines(swirl, "v", [(0.5, 0), (1.0, 0), (1.5, 0)], step=0.05)
        shown = Displaced(Line(3 * LEFT, 3 * RIGHT).insert_n_curves(59), wave, "h")
        beads = Displaced(
            VGroup(*(Dot(0.5 * x * RIGHT, radius=0.06) for x in range(-6, 7))),
            wave,
            "h",
        )
        contours.shift(4 * LEFT + UP)
        lines.shift(4 * RIGHT + UP)
        shown.shift(1.5 * DOWN)
        beads.shift(3 * DOWN)
        self.add(contours, lines, shown, beads)
        self.wait(0.5)
        self.play(contours.animate.shift(DOWN).scale(0.75), run_time=0.5)


class FieldPaths(Scene):
    """Paths through laws on the scene's clock: two from one point under a turn
    proportional to speed, one of them moved, and a fall placed on axes: paths
    Cairo draws, derived from their integrated tables at each frame.
    """

    def construct(self):
        turning = Law(vec(-1.5 * VY, 1.5 * VX))
        right = Trajectory(turning, (0, 0), (1.5, 0), duration=2, color=RED)
        up = Trajectory(turning, (0, 0), (0, 1.5), duration=2, color=BLUE)
        axes = Axes(x_range=[0, 2, 1], y_range=[-1, 1, 1], x_length=3, y_length=2)
        axes.shift(4 * RIGHT)
        fall = Trajectory(Law((0, -1)), (0, 0.5), (1, 0), duration=2, axes=axes)
        self.add(axes, right, up, fall)
        self.wait(0.5)
        self.play(up.animate.shift(LEFT), run_time=0.5)
        self.wait(0.5)


SCENES = (
    ManifestStill,
    PlotFamilies,
    FieldDrawings,
    CacheDrawings,
    FluidDrawings,
    PlaneFieldDrawings,
    FieldPaths,
)
