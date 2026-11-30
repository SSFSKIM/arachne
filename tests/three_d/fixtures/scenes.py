"""The plot families' probes: engine scenes whose pixels have a closed form.

Each probe is a ``ThreeDScene`` with a camera orientation, ``build()`` making
its objects (``put(name, mobject)``, in draw order) and ``CHECKS``. A check
states, in its ``what``, the closed form it comes from, and its ``test``
holds it on the core's frame (:class:`View`), returning what failed, or
``None``. A check may compare with the frame of the probe's twin that leaves
out named objects (``view.frame(hide=...)``).

Where a pixel is expected is computed here from the scene's own numbers and the
camera's projection written out (:func:`project`): the rotation of the
orientation, then ``f / (f - z)`` for the camera's focal distance ``f``, then
the frame's scale. A point lies in the pixel ``floor`` of its coordinates. A
probe seen from straight above (``phi = 0``) draws the plane ``z = 0`` as a 2D
scene does. Colours are checked with shading off: the plots' paths are not
shaded in 3D.

A published probe's lines are not moved: its objects' stable ids, which the
fixture index lists, carry the lines that made them. A new probe goes at the
end of the file.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from arachne import (
    DEGREES,
    RIGHT,
    CapStyleType,
    ContourPlot,
    Dot3D,
    Graph,
    LineJointType,
    ListLinePlot,
    ManimColor,
    RegionPlot,
    ScatterPlot,
    StreamLines,
    ThreeDScene,
)

#: A probe's frame, as the Frame IR's class probes' (CE's frame at 16:9).
WIDTH, HEIGHT = 320, 180
#: One frame per wait.
FPS = 15
FRAME_HEIGHT = 8.0
FRAME_WIDTH = FRAME_HEIGHT * WIDTH / HEIGHT
#: Pixels per scene unit on the plane z = 0, seen from above.
SCALE = WIDTH / FRAME_WIDTH
#: The camera's focal distance (``ThreeDCamera``'s default).
FOCAL = 20.0

BACKGROUND = (0, 0, 0, 255)
#: A pixel any drawing has touched: its largest channel off the background by this.
TOUCHED = 16
#: A pixel a stroke covers: as much as half its area, or more.
STROKED = 128
#: How far a colour may be off the one expected, in levels per channel.
LEVELS = 1
#: How far a lit sphere's pixel may move when what lies behind it changes: a
#: seam between two of its faces lets a few levels of what is behind through,
#: as any seam of faces drawn apart does. An object drawn over it moves the
#: pixel by far more.
SEAM = 8

WHITE = "#FFFFFF"
RED = "#FF0000"
GREEN = "#00C000"
BLUE = "#0040FF"
FILL = "#2060E0"


def line_px(stroke_width: float) -> float:
    """A stroke's width in pixels: CE's 0.01 scene units per unit of width."""
    return stroke_width * 0.01 * SCALE


def _rotation(phi: float, theta: float) -> np.ndarray:
    """The camera's rotation for ``phi`` and ``theta`` in degrees (no gamma):
    about z by ``-theta - 90``, then about x by ``-phi``.
    """

    def about_z(a: float) -> np.ndarray:
        c, s = math.cos(a), math.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def about_x(a: float) -> np.ndarray:
        c, s = math.cos(a), math.sin(a)
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])

    return about_x(-phi * DEGREES) @ about_z((-theta - 90) * DEGREES)


def project(points: Any, phi: float, theta: float) -> np.ndarray:
    """Pixel coordinates (x right, y down) of scene points under the camera."""
    seen = np.atleast_2d(np.asarray(points, dtype=float)) @ _rotation(phi, theta).T
    factor = FOCAL / (FOCAL - seen[:, 2])
    x = seen[:, 0] * factor * SCALE + WIDTH / 2
    y = -seen[:, 1] * factor * SCALE + HEIGHT / 2
    return np.stack([x, y], axis=1)


def ink(frame: np.ndarray) -> np.ndarray:
    """How far each pixel's colour is off the background: its largest channel's difference."""
    return np.abs(frame[..., :3].astype(int) - np.array(BACKGROUND[:3])).max(axis=2)


def centres(mask: np.ndarray) -> np.ndarray:
    """The pixel-centre coordinates (x, y) of the pixels ``mask`` holds."""
    rows, columns = np.nonzero(mask)
    return np.stack([columns + 0.5, rows + 0.5], axis=1)


def to_polyline(points: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    """Each point's distance to the polyline through ``polyline``'s points, in order."""
    best = np.full(len(points), np.inf)
    for a, b in zip(polyline[:-1], polyline[1:], strict=True):
        ab = b - a
        t = np.clip(((points - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
        gap = np.hypot(*(points - (a + t[:, None] * ab)).T)
        best = np.minimum(best, gap)
    return best


def rgba(color: str) -> tuple[int, int, int, int]:
    r, g, b, a = (round(255 * c) for c in ManimColor(color).to_rgba())
    return (r, g, b, a)


def near(pixel: Sequence[int], expected: Sequence[int], levels: int = LEVELS) -> bool:
    return all(
        abs(int(p) - int(e)) <= levels for p, e in zip(pixel, expected, strict=True)
    )


@dataclass
class View:
    """What a check reads: the core's frames of a probe and of its twins, and
    where the probe's camera puts a point.
    """

    probe: type[Probe]
    frames_of: Callable[[tuple[str, ...]], list[np.ndarray]]

    def frame(self, hide: tuple[str, ...] = (), index: int = 0) -> np.ndarray:
        return self.frames_of(tuple(hide))[index]

    def at(self, point: Any) -> tuple[int, int]:
        """The pixel (x, y) the point lies in."""
        x, y = project(point, self.probe.phi, self.probe.theta)[0]
        return math.floor(x), math.floor(y)

    def pixel(self, point: Any, hide: tuple[str, ...] = ()) -> tuple[int, ...]:
        x, y = self.at(point)
        return tuple(int(v) for v in self.frame(hide)[y, x])


@dataclass(frozen=True)
class Check:
    """A closed form (``what``) and its test on the core's frame: ``None``
    when it holds, else what failed.
    """

    what: str
    test: Callable[[View], str | None]


class Probe(ThreeDScene):
    """A probe: ``build`` makes its objects as attributes, in draw order;
    ``hide`` names those its twin leaves out.
    """

    #: The fixture's name.
    NAME = ""
    phi = 0.0
    theta = -90.0
    hide: tuple[str, ...] = ()
    CHECKS: tuple[Check, ...] = ()
    #: The frames a fixture keeps, by index.
    INSTANTS: tuple[int, ...] = (0,)

    def construct(self) -> None:
        self.set_camera_orientation(phi=self.phi * DEGREES, theta=self.theta * DEGREES)
        self.build()
        self.wait(1 / FPS)

    def build(self) -> None:
        raise NotImplementedError

    def put(self, name: str, mobject: Any) -> None:
        """Add ``mobject`` as ``name`` unless the twin leaves it out."""
        setattr(self, name, mobject)
        if name not in self.hide:
            self.add(mobject)


def twin(probe: type[Probe], hide: tuple[str, ...]) -> type[Probe]:
    """``probe`` without the objects ``hide`` names."""
    return type(
        f"{probe.__name__}Without{''.join(h.title() for h in hide)}",
        (probe,),
        {"hide": tuple(hide)},
    )


def _touched_within(
    frame: np.ndarray, distance: Callable[[np.ndarray], np.ndarray], bound: float
) -> str | None:
    """Whether every touched pixel's centre is within ``bound`` px by ``distance``."""
    found = centres(ink(frame) >= TOUCHED)
    if len(found) == 0:
        return "nothing is drawn"
    gaps = distance(found)
    over = gaps > bound
    if over.any():
        worst = int(np.argmax(gaps))
        x, y = found[worst] - 0.5
        return (
            f"{int(over.sum())} touched pixels lie farther than {bound:.2f} px, the "
            f"farthest at {int(x)},{int(y)} ({gaps[worst]:.2f} px)"
        )
    return None


def _all_stroked(view: View, points: Any, hide: tuple[str, ...] = ()) -> str | None:
    frame = view.frame(hide)
    missed = []
    for point in np.atleast_2d(points):
        x, y = view.at(point)
        if ink(frame)[y, x] < STROKED:
            missed.append(f"{x},{y}")
    return f"not stroked: {', '.join(missed)}" if missed else None


def _all_colored(
    view: View, points: Any, expected: Sequence[int], hide: tuple[str, ...] = ()
) -> str | None:
    wrong = []
    for point in np.atleast_2d(points):
        found = view.pixel(point, hide)
        if not near(found, expected):
            x, y = view.at(point)
            wrong.append(f"{x},{y} is {found}")
    return f"expected {tuple(expected)}: {'; '.join(wrong)}" if wrong else None


def _ring(radius: float, count: int, phase: float = 0.0) -> np.ndarray:
    angles = 2 * math.pi * (np.arange(count) + phase) / count
    return np.stack([radius * np.cos(angles), radius * np.sin(angles), 0 * angles], 1)


# stream_uniform

#: The seeded rows (y) and where every row's lines run (x), in scene units:
#: lines start at x = -3, -1, 1 and 3 and each runs 3 units to the right.
STREAM_ROWS = (-2.0, -1.0, 0.0, 1.0, 2.0)
STREAM_SPAN = (-3.0, 6.0)
STREAM_WIDTH = 10


def _stream_rows(view: View) -> str | None:
    points = [[x, y, 0.0] for y in STREAM_ROWS for x in (-2.5, -0.5, 1.5, 3.5, 5.5)]
    return _all_stroked(view, points)


def _stream_nowhere_else(view: View) -> str | None:
    rows = [
        project([[STREAM_SPAN[0], y, 0], [STREAM_SPAN[1], y, 0]], 0, -90)
        for y in STREAM_ROWS
    ]

    def distance(points: np.ndarray) -> np.ndarray:
        return np.min([to_polyline(points, row) for row in rows], axis=0)

    return _touched_within(view.frame(), distance, line_px(STREAM_WIDTH) / 2 + 1)


class StreamUniform(Probe):
    """The stream lines of the constant field ``(1, 0, 0)`` seeded without
    noise on the grid x = -3, -1, 1, 3 by y = -2 ... 2, each run 3 units: they
    are straight and parallel, so each seeded row is stroked from x = -3 to
    x = 6 and nothing is drawn between rows.
    """

    NAME = "stream_uniform"
    CHECKS = (
        Check("each seeded row is stroked at five points along it", _stream_rows),
        Check(
            "every touched pixel lies within 1 px of a seeded row's stroke "
            "(its centre within half the stroke's width plus 1 px of the row's segment)",
            _stream_nowhere_else,
        ),
    )

    def build(self) -> None:
        self.put(
            "streams",
            StreamLines(
                lambda p: RIGHT,
                x_range=[-3, 3, 2],
                y_range=[-2, 2, 1],
                noise_factor=0,
                virtual_time=3,
                color=WHITE,
                stroke_width=STREAM_WIDTH,
            ),
        )


# graph_declared

GRAPH_LAYOUT = {
    "a": (-3.0, -1.0, 1.0),
    "b": (3.0, -1.0, 1.0),
    "c": (0.0, -3.0, -1.0),
    "d": (0.0, 3.0, -1.0),
}
#: The two edges by name: the nearer is listed, and drawn, first.
GRAPH_EDGES = {"near": ("a", "b"), "far": ("c", "d")}


def _crossing(view: View) -> np.ndarray:
    """Where the two edges cross in the frame (pixel coordinates)."""
    p = view.probe
    a, b = project([GRAPH_LAYOUT[v] for v in GRAPH_EDGES["near"]], p.phi, p.theta)
    c, d = project([GRAPH_LAYOUT[v] for v in GRAPH_EDGES["far"]], p.phi, p.theta)
    t, _ = np.linalg.solve(np.array([b - a, c - d]).T, c - a)
    return a + t * (b - a)


def _graph_vertices(view: View) -> str | None:
    wrong = []
    for name, point in GRAPH_LAYOUT.items():
        shown = view.pixel(point)
        alone = view.pixel(point, hide=("near", "far"))
        if not near(shown, alone, SEAM) or near(shown, BACKGROUND):
            wrong.append(f"{name} at {view.at(point)}: {shown}, its mark alone {alone}")
    return "; ".join(wrong) or None


def _graph_crossing(view: View) -> str | None:
    x, y = (math.floor(v) for v in _crossing(view))
    shown = tuple(int(v) for v in view.frame()[y, x])
    nearer = tuple(int(v) for v in view.frame(("far",))[y, x])
    farther = tuple(int(v) for v in view.frame(("near",))[y, x])
    if not near(nearer, rgba(RED)):
        return f"at {x},{y} the nearer edge alone draws {nearer}, not its own stroke"
    if not near(farther, rgba(BLUE)):
        return f"at {x},{y} the farther edge alone draws {farther}, not its own stroke"
    if shown != nearer:
        return f"at {x},{y}: {shown}, where the nearer edge alone draws {nearer}"
    return None


class GraphDeclared(Probe):
    """A graph with declared positions in space, its vertices lit spheres, seen
    from ``phi = 50``, ``theta = -70``. Its edges a-b (at z = 1) and c-d (at
    z = -1) cross in the frame; a-b is nearer the camera there and is drawn
    first. Each vertex's centre pixel is its mark, the edges ending inside it,
    and at the crossing the nearer edge is on top.
    """

    NAME = "graph_declared"
    phi = 50.0
    theta = -70.0
    CHECKS = (
        Check(
            "each vertex's centre pixel is its mark: the pixel the graph draws "
            "without its edges, within the few levels a seam of the sphere's faces "
            "lets through, and not the background",
            _graph_vertices,
        ),
        Check(
            "at the pixel where the edges cross in the frame, each edge alone draws "
            "its own stroke, and with both the nearer is on top: the pixel the graph "
            "draws without the farther edge",
            _graph_crossing,
        ),
    )

    def build(self) -> None:
        colors = {"near": RED, "far": BLUE}
        edges = [GRAPH_EDGES[n] for n in GRAPH_EDGES if n not in self.hide]
        config = {
            GRAPH_EDGES[n]: {"stroke_color": colors[n], "stroke_width": 20}
            for n in GRAPH_EDGES
            if n not in self.hide
        }
        graph = Graph(
            list(GRAPH_LAYOUT),
            edges,
            layout={v: np.array(p) for v, p in GRAPH_LAYOUT.items()},
            vertex_type=Dot3D,
            vertex_config={"radius": 0.3, "color": GREEN},
            edge_config=config,
        )
        self.put("graph", graph)


# contour_level

CONTOUR_R = 2.0
CONTOUR_WIDTH = 10


def _contour_band(view: View) -> str | None:
    phi, theta = view.probe.phi, view.probe.theta
    centre = project([0, 0, 0], phi, theta)[0]
    radius = float(np.hypot(*(project([CONTOUR_R, 0, 0], phi, theta)[0] - centre)))
    return _touched_within(
        view.frame(),
        lambda p: np.abs(np.hypot(*(p - centre).T) - radius),
        line_px(CONTOUR_WIDTH) / 2 + 1,
    )


class ContourLevel(Probe):
    """The level curve of ``x^2 + y^2`` at ``r^2 = 4``, seen from above: the
    circle of radius 2 about the origin, projected to the circle of radius
    ``2 * SCALE`` (45 px) about the frame's centre, stroked
    ``line_px(10)`` (2.25 px) wide.
    """

    NAME = "contour_level"
    CHECKS = (
        Check(
            "every touched pixel lies within 1 px of the stroke about the projected "
            "circle of radius 2 * SCALE (its centre within half the stroke's width "
            "plus 1 px of the circle)",
            _contour_band,
        ),
        Check(
            "32 points of the circle, evenly spaced, are stroked",
            lambda view: _all_stroked(view, _ring(CONTOUR_R, 32)),
        ),
    )

    def build(self) -> None:
        self.put(
            "contour",
            ContourPlot(
                lambda x, y: x * x + y * y,
                (-3, 3),
                (-3, 3),
                levels=[CONTOUR_R * CONTOUR_R],
                color=WHITE,
                stroke_width=CONTOUR_WIDTH,
            ),
        )


# region_disc

REGION_R = 2.0
#: How far inside or outside the disc's projected edge a sample stays, in pixels.
CLEAR = 2.5


def _region_inside(view: View) -> str | None:
    inner = REGION_R - CLEAR / SCALE
    points = np.concatenate(
        [[[0.0, 0.0, 0.0]], _ring(0.5 * REGION_R, 16), _ring(inner, 16, 0.5)]
    )
    return _all_colored(view, points, rgba(FILL))


def _region_outside(view: View) -> str | None:
    points = np.concatenate(
        [
            _ring(REGION_R + CLEAR / SCALE, 16),
            _ring(2.6, 16, 0.5),
            _ring(3.4, 16, 0.25),
        ]
    )
    return _all_colored(view, points, BACKGROUND)


class RegionDisc(Probe):
    """The region where ``r^2 - x^2 - y^2 >= 0`` in the box ``[-3, 3]^2``,
    ``r = 2``, filled opaque and unstroked, seen from above: the disc of
    radius ``2 * SCALE`` about the frame's centre.
    """

    NAME = "region_disc"
    CHECKS = (
        Check(
            "pixels sampled inside the disc, 2.5 px or more from its edge, are the fill",
            _region_inside,
        ),
        Check(
            "pixels sampled outside the disc, 2.5 px or more from its edge, inside the "
            "box and outside it, are the background",
            _region_outside,
        ),
    )

    def build(self) -> None:
        self.put(
            "region",
            RegionPlot(
                lambda x, y: REGION_R * REGION_R - x * x - y * y,
                (-3, 3),
                (-3, 3),
                fill_color=FILL,
                fill_opacity=1.0,
                stroke_width=0,
            ),
        )


# list_points

LIST_DATA = ((-4.0, -1.5), (-2.0, 1.0), (0.0, -0.5), (2.0, 2.0), (4.0, 0.5))
LIST_WIDTH = 10


def _list_marks(view: View) -> str | None:
    points = [[x, y, 0.0] for x, y in LIST_DATA]
    return _all_colored(view, points, rgba(RED))


def _list_line(view: View) -> str | None:
    points = np.array([[x, y, 0.0] for x, y in LIST_DATA])
    found = _all_stroked(view, points, hide=("marks",))
    if found:
        return found
    middles = (points[1:] + points[:-1]) / 2
    found = _all_stroked(view, middles, hide=("marks",))
    if found:
        return f"between data, {found}"
    line = project(points, 0, -90)
    return _touched_within(
        view.frame(("marks",)),
        lambda p: to_polyline(p, line),
        line_px(LIST_WIDTH) / 2 + 1,
    )


class ListPoints(Probe):
    """Five data as a scatter plot over a line plot of the same data, seen
    from above: each datum's pixel is its mark, and without the marks the line
    passes through each datum's pixel and between them in order, and nowhere
    else.
    """

    NAME = "list_points"
    CHECKS = (
        Check("each datum's pixel is its mark's colour", _list_marks),
        Check(
            "without the marks, each datum's pixel and each midpoint between "
            "consecutive data is stroked, and every touched pixel lies within 1 px "
            "of the stroke of the polyline through the data in order",
            _list_line,
        ),
    )

    def build(self) -> None:
        self.put(
            "line",
            ListLinePlot(
                LIST_DATA,
                color=WHITE,
                stroke_width=LIST_WIDTH,
                joint_type=LineJointType.ROUND,
                cap_style=CapStyleType.ROUND,
            ),
        )
        self.put("marks", ScatterPlot(LIST_DATA, color=RED, radius=0.15))


PROBES: tuple[type[Probe], ...] = (
    StreamUniform,
    GraphDeclared,
    ContourLevel,
    RegionDisc,
    ListPoints,
)
