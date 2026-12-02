"""Scenes the fluid's tests execute: flows declared, added to the scene,
taken out and added again, flows the solver finds or refuses, and flows
shown by the field drawings.

Each scene keeps the fluids it made in :data:`MADE`, and the drawings it
made in :data:`SHOWN`, by name, so that a test reads a fluid's stable id
and declaration after the session opened.
"""

from __future__ import annotations

import tracemalloc

import numpy as np
from PIL.Image import Resampling

from arachne import (
    Displaced,
    FieldContours,
    FieldLines,
    FieldPicture,
    FieldVectors,
    Line,
    ScaleColoring,
    Scene,
    Square,
)
from arachne.lint.raised import RaisedFinding
from arachne.simulation import BoxShape, HullShape
from arachne.simulation.fluid import Fluid, Inflow, Outflow, Slip, Wall

#: The fluids each scene made, by name.
MADE: dict[str, Fluid] = {}
#: The drawings each scene made of its fluids, by name.
SHOWN: dict[str, object] = {}
#: What :class:`ReadAhead` read of its fluid's bake right after adding it.
READ: dict[str, object] = {}
#: The peak of traced memory across the entry of :class:`Measured`'s fluid,
#: and its content's bytes.
PEAK: dict[str, int] = {}
#: What refused each drawing :class:`Traced` first made over its fluid's
#: edges, by the drawing's name.
REFUSED: dict[str, RaisedFinding] = {}


def stream(duration: float = 4, **changes) -> Fluid:
    """A stream entering from the left past a box, in a channel of 192 by
    48 cells; every number exact in single precision, its Reynolds number
    128.
    """
    given = {
        "cell": 0.0625,
        "viscosity": 0.00390625,
        "speed": 1.0,
        "length": 0.5,
        "duration": duration,
        "left": Inflow(1.0, dye=[(-0.25, 0.25, 1.0)]),
        "right": Outflow(),
        "bottom": Slip(),
        "top": Slip(),
    }
    given.update(changes)
    flow = Fluid((-6, 6), (-1.5, 1.5), **given)
    flow.obstacle(BoxShape(0.5, 0.5, at=(-3, 0)))
    return flow


def channel(
    duration: float = 1, *, cells: tuple[int, int] = (16, 16), **changes
) -> Fluid:
    """A plain channel of ``cells`` cells of 1/16, a uniform stream through it."""
    nx, ny = cells
    given = {
        "cell": 0.0625,
        "viscosity": 0.01,
        "speed": 1.0,
        "length": 0.25,
        "duration": duration,
        "left": Inflow(1.0, dye=0.5),
        "right": Outflow(),
        "bottom": Slip(),
        "top": Slip(),
    }
    given.update(changes)
    return Fluid((0, nx / 16), (0, ny / 16), **given)


def cavity(*, lead: float = 0.0, duration: float = 1) -> Fluid:
    """A closed box of 16 by 16 cells whose lid moves at 1 u/s, its speed
    limit 0.25 u/s: the fluid under the lid comes to move faster than that.
    """
    return Fluid(
        (0, 1),
        (0, 1),
        cell=0.0625,
        viscosity=0.01,
        speed=1.0,
        length=1.0,
        duration=duration,
        lead=lead,
        speed_limit=0.25,
        top=Wall(1.0),
    )


def overflowing(*, lead: float = 0.0) -> Fluid:
    """A closed box of 32 by 32 cells started as a cellular flow too fast
    for single precision: its state goes non-finite within a few ticks.
    """
    k = np.pi

    def start(x, y):
        return 1e15 * np.sin(k * x) * np.cos(k * y), -1e15 * np.cos(k * x) * np.sin(
            k * y
        )

    return Fluid(
        (0, 1),
        (0, 1),
        cell=1 / 32,
        viscosity=0.01,
        speed=1.0,
        length=1.0,
        duration=0.5,
        lead=lead,
        left=Slip(),
        right=Slip(),
        bottom=Slip(),
        top=Slip(),
        velocity=start,
    )


class Stream(Scene):
    """The stream, added at the start and shown for its duration."""

    def construct(self):
        MADE["stream"] = flow = stream()
        self.add(flow)
        self.wait(4)


class OnlyAFluid(Scene):
    """A plain channel and nothing else."""

    def construct(self):
        MADE["channel"] = flow = channel()
        self.add(flow)
        self.wait(1)


class ReadAhead(Scene):
    """The channel added, and its last row read before any play."""

    def construct(self):
        from arachne.timeline.recorder import running

        MADE["channel"] = flow = channel()
        self.add(flow)
        row = running().record.bakes.row(flow._bake.ordinal, 60)
        READ["row"] = None if row is None else (row.index, row.tick, row["dye"].shape)
        self.wait(1)


class ThreeLengths(Scene):
    """Three channels alike but for their reference length (so their
    Reynolds numbers), each 16 by 16 for 0.5 s, added one after another.
    """

    def construct(self):
        for n, length in enumerate((0.25, 0.5, 1.0)):
            MADE[f"length {n}"] = flow = channel(duration=0.5, length=length)
            self.add(flow)
            self.wait(0.25)


class EnteredLater(Scene):
    """The channel added half a second in."""

    def construct(self):
        MADE["channel"] = flow = channel()
        self.wait(0.5)
        self.add(flow)
        self.wait(1)


class Leaving(Scene):
    """The channel in the scene for its first second of two, then taken out."""

    def construct(self):
        MADE["channel"] = flow = channel(duration=2)
        self.add(flow)
        self.wait(1)
        self.remove(flow)
        self.wait(1)


class BackInside(Scene):
    """The channel taken out and added again with no scene time between,
    then after some scene time, both before its declared end (1.5 s).
    """

    def construct(self):
        MADE["channel"] = flow = channel(duration=1.5)
        self.add(flow)
        self.wait(0.5)
        self.remove(flow)
        self.add(flow)
        self.bring_to_front(flow)
        self.wait(0.25)
        self.remove(flow)
        self.wait(0.25)
        self.add(flow)
        self.wait(0.25)


class BackAfter(Scene):
    """The channel (1 s) taken out half a second in and added again at
    1.5 s, past its stay's end.
    """

    def construct(self):
        MADE["channel"] = flow = channel(duration=1)
        self.add(flow)
        self.wait(0.5)
        self.remove(flow)
        self.wait(1)
        self.add(flow)
        self.wait(0.5)


class Twice(Scene):
    """A small channel (16 by 16, 0.5 s) entering twice, the second time
    after its stay.
    """

    def construct(self):
        MADE["small"] = flow = channel(duration=0.5)
        self.add(flow)
        self.wait(1)
        self.remove(flow)
        self.add(flow)
        self.wait(0.5)


class SmallThenLarge(Scene):
    """A small channel, then a larger one (32 by 16) beside it."""

    def construct(self):
        MADE["small"] = small = channel(duration=0.5)
        MADE["large"] = large = channel(duration=0.5, cells=(32, 16))
        self.add(small)
        self.wait(0.25)
        self.add(large)
        self.wait(0.5)


class LargeThenSmall(Scene):
    """The two channels of :class:`SmallThenLarge`, the larger first."""

    def construct(self):
        MADE["small"] = small = channel(duration=0.5)
        MADE["large"] = large = channel(duration=0.5, cells=(32, 16))
        self.add(large)
        self.wait(0.25)
        self.add(small)
        self.wait(0.5)


class TwoLimits(Scene):
    """Two small channels (0.5 s) alike but for their speed limits, 1.5 and
    2.25 u/s, whose ticks take the same number of substeps (two): one flow,
    declared twice.
    """

    def construct(self):
        MADE["lower"] = lower = channel(duration=0.5, speed_limit=1.5)
        MADE["higher"] = higher = channel(duration=0.5, speed_limit=2.25)
        self.add(lower)
        self.wait(0.25)
        self.add(higher)
        self.wait(0.5)


class ShortLead(Scene):
    """The channel from rest with a lead of one tick, shorter than the
    start ramp.
    """

    def construct(self):
        MADE["channel"] = flow = channel(lead=1 / 60)
        self.add(flow)
        self.wait(1)


class InMotion(Scene):
    """The channel started in motion at its inflow's speed, with no lead."""

    def construct(self):
        MADE["channel"] = flow = channel(velocity=lambda x, y: (1.0, 0.0))
        self.add(flow)
        self.wait(1)


class OverflowingInItsLead(Scene):
    def construct(self):
        self.add(overflowing(lead=0.25))
        self.wait(0.5)


class OverflowingInItsStay(Scene):
    def construct(self):
        self.wait(0.25)
        self.add(overflowing())
        self.wait(0.5)


class FastInItsLead(Scene):
    """The cavity with a lead of a second: it passes its speed limit there."""

    def construct(self):
        MADE["cavity"] = flow = cavity(lead=1)
        self.add(flow)
        self.wait(1)


class FastInItsStay(Scene):
    """The cavity from rest, added half a second in."""

    def construct(self):
        MADE["cavity"] = flow = cavity()
        self.wait(0.5)
        self.add(flow)
        self.wait(1)


class AssignedDuringAPlay(Scene):
    """The channel put into the scene by an updater assigning its mobjects:
    the instant it entered is not known.
    """

    def construct(self):
        flow = channel()

        def put(dt):
            if dt and flow not in self.mobjects:
                self.mobjects = [*self.mobjects, flow]

        self.add_updater(put)
        self.wait(0.5)


class ObstacleAfterEntry(Scene):
    def construct(self):
        flow = channel()
        self.add(flow)  # @entry
        flow.obstacle(BoxShape(0.25, 0.25, at=(0.5, 0.5)))


class WithAnOutline(Scene):
    """A channel whose obstacle is a square's outline and whose dye is a
    triangle's.
    """

    def construct(self):
        MADE["channel"] = flow = channel(cells=(32, 16))
        flow.obstacle(Square(0.25).move_to((1.0, 0.5, 0)))
        flow.dye(HullShape([(0.25, 0.25), (0.5, 0.25), (0.25, 0.75)]), value=0.75)
        self.add(flow)
        self.wait(0.5)


class Measured(Scene):
    """A fluid of 128 by 64 cells for 2 s, its entry measured."""

    def construct(self):
        flow = Fluid(
            (-4, 4),
            (-2, 2),
            cell=0.0625,
            viscosity=0.00390625,
            speed=1.0,
            length=0.5,
            duration=2,
            left=Inflow(1.0, dye=0.5),
            right=Outflow(),
            bottom=Slip(),
            top=Slip(),
        )
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            self.add(flow)
            PEAK["entry"] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        PEAK["content"] = flow._declaration.content_bytes
        self.wait(2)


def literal_flow() -> Fluid:
    """The fluid of :class:`LiteralFlow`."""
    flow = Fluid(
        (-4, 4),
        (-2, 2),
        cell=0.0625,
        viscosity=0.00390625,
        speed=1.0,
        length=0.5,
        duration=5,
        lead=0.25,
        left=Inflow(1.0, dye=[(-0.5, 0.0, 1.0), (0.0, 0.5, 0.5)]),
        right=Outflow(),
        bottom=Slip(),
        top=Wall(0.25),
    )
    flow.obstacle(BoxShape(0.5, 0.75, at=(-2.0, 0.125), angle=0.25))
    flow.dye(HullShape([(0.5, -1.5), (1.5, -1.5), (1.0, -0.75)]), value=0.25)
    return flow


class LiteralFlow(Scene):
    """The committed scene of the fluid's determinism: a stream past a box,
    dye in bands and in a triangle, a lead of a quarter second and 5 s of
    stay, 128 by 64 cells; every number a literal, every shape a box or a
    hull.
    """

    def construct(self):
        MADE["flow"] = flow = literal_flow()
        self.add(flow)
        self.wait(5)


# Shown by the field drawings


class Shown(Scene):
    """The stream shown as a colour picture of its dye, one picture cell a
    fluid cell over the region's edges, and as arrows of its velocity half
    a unit apart over the span between its outermost cells' centres; for
    its duration. Its arrows' paths are read at 2 s.
    """

    def construct(self):
        MADE["stream"] = flow = stream()
        self.add(flow)
        SHOWN["picture"] = picture = FieldPicture(
            flow.source, "dye", flow.x_range, flow.y_range, resolution=flow.cells
        )
        SHOWN["arrows"] = arrows = FieldVectors(
            flow.source, "velocity", flow.inner_x_range, flow.inner_y_range, step=0.5
        )
        self.add(picture, arrows)
        self.wait(2)
        READ["arrows"] = (
            arrows.time,
            [band.points.copy() for band in arrows.submobjects],
        )
        self.wait(2)


def painted() -> Fluid:
    """A closed box at rest of 24 by 16 cells of a quarter unit centred on
    the origin, dye painted in its four corner cells (0.2, 0.4, 0.6, 0.8)
    and in the inner cell (7, 5) (1.0): at rest, it stays there.
    """
    flow = Fluid(
        (-3, 3), (-2, 2), cell=0.25, viscosity=0.01, speed=1.0, length=1.0, duration=0.5
    )
    for (i, j), value in PAINTED.items():
        centre = (-3 + 0.125 + 0.25 * i, -2 + 0.125 + 0.25 * j)
        flow.dye(BoxShape(0.125, 0.125, at=centre), value=value)
    return flow


#: The cells :func:`painted` paints, and their dye.
PAINTED = {(0, 0): 0.2, (23, 0): 0.4, (0, 15): 0.6, (23, 15): 0.8, (7, 5): 1.0}
#: Black at no dye, white at 1.
GREYS = ScaleColoring(["#000000", "#FFFFFF"], range=(0, 1))


class Painted(Scene):
    """The painted box's dye as a picture over the region's edges, one
    picture cell a fluid cell, each resampled to the nearest.
    """

    inner = False

    def construct(self):
        MADE["painted"] = flow = painted()
        self.add(flow)
        ranges = (
            (flow.inner_x_range, flow.inner_y_range)
            if self.inner
            else (flow.x_range, flow.y_range)
        )
        SHOWN["picture"] = picture = FieldPicture(
            flow.source,
            "dye",
            *ranges,
            resolution=flow.cells,
            coloring=GREYS,
            resampling_algorithm=Resampling.NEAREST,
        )
        self.add(picture)
        self.wait(0.5)


class PaintedInner(Painted):
    """The painted box's picture given the other pair of ranges: the span
    between the outermost centres.
    """

    inner = True


class Inexact(Scene):
    """A closed box of 24 by 16 cells of 0.1, whose declared width (2.4)
    is not its cells' in single precision, shown as a picture over its
    edges, one picture cell a fluid cell.
    """

    def construct(self):
        MADE["inexact"] = flow = Fluid(
            (0, 2.4),
            (0, 1.6),
            cell=0.1,
            viscosity=0.01,
            speed=1.0,
            length=1.0,
            duration=0.25,
        )
        flow.dye(BoxShape(0.05, 0.05, at=(2.35, 1.55)), value=1.0)
        self.add(flow)
        SHOWN["picture"] = FieldPicture(
            flow.source,
            "dye",
            flow.x_range,
            flow.y_range,
            resolution=flow.cells,
            coloring=GREYS,
        )
        self.add(SHOWN["picture"])
        self.wait(0.25)


#: What :func:`traced`'s displaced line is moved by, of its fluid's velocity.
DISPLACED_SCALE = 0.25
#: The colour each of :func:`traced`'s drawings is stroked in.
TRACED_COLOURS = {"lines": "#FF0000", "contours": "#00FF00", "displaced": "#0000FF"}


def traced(flow: Fluid, name: str, *, edges: bool = False):
    """The drawing ``name`` of ``flow``'s source that samples at the ends
    of what it is given, over the span between its outermost cells'
    centres (over its edges, half a cell further out, if ``edges``):

    - ``"lines"``: field lines of its velocity from five seeds on its left
      side;
    - ``"contours"``: level curves of its dye at 0.25 and 0.75, one grid
      point a fluid cell;
    - ``"displaced"``: a line across it at mid-height, of a curve every two
      cells, displaced by :data:`DISPLACED_SCALE` of its velocity.

    Each is stroked in its colour of :data:`TRACED_COLOURS`.
    """
    xs, ys = (
        (flow.x_range, flow.y_range)
        if edges
        else (flow.inner_x_range, flow.inner_y_range)
    )
    colour = TRACED_COLOURS[name]
    if name == "lines":
        seeds = [(xs[0], y) for y in np.linspace(*ys, 7)[1:-1]]
        return FieldLines(
            flow.source, "velocity", seeds, length=12, step=0.05, color=colour
        )
    if name == "contours":
        return FieldContours(
            flow.source,
            "dye",
            xs,
            ys,
            levels=[0.25, 0.75],
            resolution=flow.cells,
            color=colour,
        )
    middle = (ys[0] + ys[1]) / 2
    base = Line((xs[0], middle, 0), (xs[1], middle, 0))
    base.insert_n_curves(flow.cells[0] // 2 - 1).set_stroke(colour)
    return Displaced(base, flow.source, "velocity", scale=DISPLACED_SCALE)


class Traced(Scene):
    """The stream shown as field lines of its velocity, as level curves of
    its dye and as a line displaced by its velocity (:func:`traced`), each
    over the span between its outermost cells' centres, for its duration;
    each first made over the region's edges, and refused there. Its
    displaced line's points are read at 2 s.
    """

    def construct(self):
        MADE["stream"] = flow = stream()
        self.add(flow)
        for name in TRACED_COLOURS:
            try:
                traced(flow, name, edges=True)
            except RaisedFinding as refused:
                REFUSED[name] = refused
            SHOWN[name] = traced(flow, name)
        self.add(*(SHOWN[name] for name in TRACED_COLOURS))
        self.wait(2)
        displaced = SHOWN["displaced"]
        READ["displaced"] = (displaced.time, displaced.points.copy())
        self.wait(2)


class Outlasting(Scene):
    """The channel (1 s) shown by a drawing for 2 s: past its stay. The
    drawing is a picture of its dye over its edges, or one of
    :func:`traced`'s, as a subclass names it.
    """

    shown = "picture"

    def construct(self):
        flow = channel(duration=1)
        self.add(flow)
        SHOWN[self.shown] = drawing = (
            FieldPicture(
                flow.source, "dye", flow.x_range, flow.y_range, resolution=flow.cells
            )
            if self.shown == "picture"
            else traced(flow, self.shown)
        )
        self.add(drawing)
        self.wait(2)


class OutlastingLines(Outlasting):
    shown = "lines"


class OutlastingContours(Outlasting):
    shown = "contours"


class OutlastingDisplaced(Outlasting):
    shown = "displaced"


class TwoPlays(Scene):
    """A channel of 32 by 16 cells past a box from rest, after a lead as
    long as the start ramp: its dye's picture over two plays of half a
    second.
    """

    def construct(self):
        flow = channel(duration=1, cells=(32, 16), lead=0.25)
        flow.obstacle(BoxShape(0.25, 0.25, at=(1.0, 0.5)))
        self.add(flow)
        self.add(
            FieldPicture(
                flow.source,
                "dye",
                flow.x_range,
                flow.y_range,
                resolution=flow.cells,
                coloring=GREYS,
            )
        )
        self.wait(0.5)
        self.wait(0.5)
