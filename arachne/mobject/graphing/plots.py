"""Plot families: contours, regions, densities, complex functions and listed data.

Each family takes its function or its data first and its ranges after, and
takes ``axes=`` to be placed in a coordinate system, as :meth:`.Axes.plot`
places a curve: given axes, a point's coordinates go through the axes'
:meth:`~.Axes.coords_to_point`; without axes, coordinates are the scene's own.
A plot built in the plane is a mobject like any other, so it can be turned
onto any plane in space.

- :class:`ContourPlot`: the level curves of a function of two variables, one
  path object per level, with the bands between levels filled if asked.
- :class:`RegionPlot`: the region where a function is at or above zero, filled.
- :class:`ScatterPlot`, :class:`ListLinePlot`, :class:`Histogram` and
  :class:`ErrorBars`: listed data.
- :class:`DensityPlot` and :class:`ComplexPlot`: a function coloured over a
  grid of its own resolution, held as a picture; drawn in a 2D coordinate
  system, never on :class:`~.ThreeDAxes`.

Level curves come from ``isosurfaces``, as :class:`~.ImplicitFunction`'s do.
A curve that leaves the plot's box ends on the box, and a region is closed
along the box where the function is at or above zero there.
"""

from __future__ import annotations

__all__ = [
    "ComplexPlot",
    "ContourPlot",
    "DensityPlot",
    "ErrorBars",
    "Histogram",
    "ListLinePlot",
    "RegionPlot",
    "ScatterPlot",
]

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from isosurfaces import plot_isoline

from arachne.constants import DEFAULT_DOT_RADIUS
from arachne.mobject.geometry.arc import Dot
from arachne.mobject.graphing.coordinate_systems import CoordinateSystem, ThreeDAxes
from arachne.mobject.three_d.coloring import (
    DomainColoring,
    ScaleColoring,
    SheetColoring,
    to_bytes,
)
from arachne.mobject.types.image_mobject import ImageMobject
from arachne.mobject.types.vectorized_mobject import VGroup, VMobject
from arachne.utils.color import BLUE, WHITE, YELLOW

#: The quadtree ``isosurfaces`` refines a level curve on: ``4**MIN_DEPTH``
#: cells at least, at most ``MAX_QUADS``, as :class:`~.ImplicitFunction`'s.
MIN_DEPTH = 5
MAX_QUADS = 1500

#: The colour scale a density plot and a filled contour plot take by default:
#: five stops of a perceptually even scale from dark violet to yellow.
DEFAULT_SCALE = ("#440154", "#3B528B", "#21918C", "#5EC962", "#FDE725")

#: How many samples a side a count of contour levels is spread over.
LEVEL_SAMPLES = 64

Coloring = ScaleColoring | DomainColoring | SheetColoring

#: A density plot's colouring unless it is given one.
DEFAULT_DENSITY_COLORING = ScaleColoring(DEFAULT_SCALE)


def _range(values: Sequence[float], name: str) -> tuple[float, float]:
    """``values``' first two entries as ``(low, high)``; a step after them is ignored."""
    low, high = float(values[0]), float(values[1])
    if not low < high:
        raise ValueError(f"{name} must run from low to high: {list(values)}.")
    return low, high


def _frozen(values: Any) -> np.ndarray:
    array = np.array(values, dtype=float)
    array.flags.writeable = False
    return array


def place(coords: Any, axes: CoordinateSystem | None) -> np.ndarray:
    """Scene points of ``coords`` (one row of 2 or 3 coordinates per point):
    through ``axes`` when given, missing coordinates taken as 0; the scene's
    own coordinates otherwise.
    """
    coords = np.atleast_2d(np.asarray(coords, dtype=float))
    width = coords.shape[1]
    if axes is None:
        if width > 3:
            raise ValueError(f"A point has 2 or 3 coordinates, not {width}.")
        points = np.zeros((len(coords), 3))
        points[:, :width] = coords
        return points
    count = len(axes.get_axes())
    if width > count:
        raise ValueError(
            f"Points of {width} coordinates cannot be placed on axes of {count}."
        )
    padded = np.zeros((len(coords), count))
    padded[:, :width] = coords
    return np.array([axes.coords_to_point(*row) for row in padded], dtype=float)


def _sample(func: Callable[..., Any], xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """``func(x, y)`` at every ``(xs[j], ys[i])``, as rows ``i`` and columns ``j``."""
    return np.array([[func(float(x), float(y)) for x in xs] for y in ys])


# Level curves and regions


def level_curves(
    func: Callable[[float, float], float],
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    level: float,
) -> list[np.ndarray]:
    """The curves where ``func`` equals ``level`` inside the box, each an
    ``(n, 2)`` polyline; a closed one ends on its first point, an open one
    ends on the box at both ends.
    """
    box = (*x_range, *y_range)
    found = plot_isoline(
        fn=lambda u: func(float(u[0]), float(u[1])) - level,
        pmin=np.array([x_range[0], y_range[0]], dtype=float),
        pmax=np.array([x_range[1], y_range[1]], dtype=float),
        min_depth=MIN_DEPTH,
        max_quads=MAX_QUADS,
    )
    curves = []
    for curve in found:
        points = np.array(curve, dtype=float).reshape(-1, 2)
        if len(points) < 2:
            continue
        if not _closed(points):
            # isosurfaces stops a curve inside the last cell it crosses.
            points[0] = _onto_box(points[0], box)
            points[-1] = _onto_box(points[-1], box)
        curves.append(points)
    return curves


def _closed(curve: np.ndarray) -> bool:
    return len(curve) > 2 and bool(np.array_equal(curve[0], curve[-1]))


def _onto_box(point: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    """``point`` moved straight onto the nearest side of the box."""
    x0, x1, y0, y1 = box
    gaps = (
        abs(point[0] - x0),
        abs(point[0] - x1),
        abs(point[1] - y0),
        abs(point[1] - y1),
    )
    side = int(np.argmin(gaps))
    moved = point.copy()
    moved[side // 2] = box[side]
    moved[0] = min(max(moved[0], x0), x1)
    moved[1] = min(max(moved[1], y0), y1)
    return moved


def _around(point: np.ndarray, box: tuple[float, float, float, float]) -> float:
    """How far round the box's boundary ``point`` lies, counterclockwise from
    its lower left corner.
    """
    x0, x1, y0, y1 = box
    w, h = x1 - x0, y1 - y0
    x, y = float(point[0]), float(point[1])
    if y == y0 and x < x1:
        return x - x0
    if x == x1 and y < y1:
        return w + (y - y0)
    if y == y1 and x > x0:
        return w + h + (x1 - x)
    return 2 * w + h + (y1 - y)


def _higher_on_left(
    func: Callable[[float, float], float], curve: np.ndarray, step: float
) -> bool:
    """Whether ``func`` grows to the left of ``curve`` as it runs: a vote of
    its longest segments, each comparing the function a ``step`` to either side.
    """
    segments = np.diff(curve, axis=0)
    lengths = np.hypot(segments[:, 0], segments[:, 1])
    votes = 0
    for i in np.argsort(-lengths, kind="stable")[:9]:
        if lengths[i] == 0:
            continue
        middle = (curve[i] + curve[i + 1]) / 2
        left = np.array([-segments[i, 1], segments[i, 0]]) / lengths[i] * step
        ahead = func(*(float(v) for v in middle + left))
        behind = func(*(float(v) for v in middle - left))
        votes += 1 if ahead > behind else -1 if ahead < behind else 0
    return votes >= 0


def region_loops(
    func: Callable[[float, float], float],
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    level: float = 0.0,
) -> list[np.ndarray]:
    """The boundary of the part of the box where ``func`` is at or above
    ``level``, as closed ``(n, 2)`` loops with the region on their left: an
    outer loop counterclockwise, a hole clockwise, so that the nonzero rule
    fills the region. A level curve that leaves the box is joined to the next
    one along the box's boundary.
    """
    box = (*x_range, *y_range)
    x0, x1, y0, y1 = box
    w, h = x1 - x0, y1 - y0
    step = min(w, h) * 2.0 ** -(MIN_DEPTH + 4)
    loops: list[np.ndarray] = []
    pieces: list[np.ndarray] = []
    for curve in level_curves(func, x_range, y_range, level):
        if not _higher_on_left(func, curve, step):
            curve = curve[::-1]
        (loops if _closed(curve) else pieces).append(curve)
    if not pieces:
        if func(x0, y0) >= level:
            loops.append(np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]))
        return loops
    total = 2 * (w + h)
    corners = [
        (w, (x1, y0)),
        (w + h, (x1, y1)),
        (2 * w + h, (x0, y1)),
        (total, (x0, y0)),
    ]
    corners += [(s + total, corner) for s, corner in corners]
    starts = [_around(piece[0], box) for piece in pieces]
    ends = [_around(piece[-1], box) for piece in pieces]
    unused = set(range(len(pieces)))
    while unused:
        first = current = min(unused)
        parts = []
        while True:
            unused.discard(current)
            parts.append(pieces[current])
            end = ends[current]
            following = min(
                range(len(pieces)), key=lambda k: ((starts[k] - end) % total, k)
            )
            gap = (starts[following] - end) % total
            parts.extend(
                np.array([corner]) for s, corner in corners if end < s < end + gap
            )
            if following == first:
                break
            current = following
        loop = np.concatenate(parts)
        loops.append(np.concatenate([loop, loop[:1]]))
    return loops


class LevelPath(VMobject):
    """One path object of a contour plot: the curves at :attr:`level`, or the
    region at or above it (``None`` for the whole box), from ``loops``
    (polylines in the plot's coordinates) placed through ``axes``.
    """

    def __init__(
        self,
        level: float | None,
        loops: Sequence[np.ndarray],
        axes: CoordinateSystem | None,
        **kwargs: Any,
    ) -> None:
        self.level = level
        super().__init__(**kwargs)
        for loop in loops:
            points = place(loop, axes)
            self.start_new_path(points[0])
            self.add_points_as_corners(points[1:])


class ContourPlot(VGroup):
    """The level curves of ``func(x, y)`` over a box, one path object per level.

    Parameters
    ----------
    func
        The function, of two numbers.
    x_range, y_range
        The box, each ``(low, high)``.
    levels
        The levels as numbers, or how many: that many levels spread evenly
        between the least and greatest value the function takes on a grid of
        :data:`LEVEL_SAMPLES` a side, neither end included.
    filled
        Whether the bands between levels are filled too: each band is drawn as
        the region at or above its lower level, the lowest first, so that each
        is covered by the next where the function is higher and no seam opens
        between neighbours. Their colours run through :data:`DEFAULT_SCALE`.
    axes
        The coordinate system the plot is placed in; the scene's own if left out.
    kwargs
        The level curves' style.

    The levels are :attr:`levels`; the curves :attr:`lines` (each with its
    :attr:`level`), and the bands :attr:`bands`, empty unless filled.
    """

    def __init__(
        self,
        func: Callable[[float, float], float],
        x_range: Sequence[float],
        y_range: Sequence[float],
        *,
        levels: int | Sequence[float] = 10,
        filled: bool = False,
        axes: CoordinateSystem | None = None,
        **kwargs: Any,
    ) -> None:
        self.function = func
        self.x_range = _range(x_range, "x_range")
        self.y_range = _range(y_range, "y_range")
        self.filled = bool(filled)
        if isinstance(levels, (int, np.integer)):
            if levels < 1:
                raise ValueError(f"A contour plot needs at least one level: {levels}.")
            xs = np.linspace(*self.x_range, LEVEL_SAMPLES)
            ys = np.linspace(*self.y_range, LEVEL_SAMPLES)
            values = _sample(func, xs, ys).astype(float)
            values = values[np.isfinite(values)]
            low, high = float(values.min()), float(values.max())
            chosen = [
                low + (high - low) * k / (levels + 1) for k in range(1, levels + 1)
            ]
        else:
            chosen = [float(v) for v in levels]
        self.levels = tuple(sorted(chosen))
        kwargs.setdefault("stroke_width", 2)
        if "color" not in kwargs and "stroke_color" not in kwargs:
            kwargs["stroke_color"] = WHITE
        lines = []
        for level in self.levels:
            curves = level_curves(func, self.x_range, self.y_range, level)
            lines.append(LevelPath(level, curves, axes, **kwargs))
        self.lines = VGroup(*lines)
        bands = []
        if self.filled:
            scale = ScaleColoring(DEFAULT_SCALE, range=(0.0, 1.0))
            count = len(self.levels) + 1
            colors = scale.evaluate(np.linspace(0, 1, count))
            floors = (None, *self.levels)
            for floor, rgba in zip(floors, colors, strict=True):
                if floor is None:
                    x0, x1 = self.x_range
                    y0, y1 = self.y_range
                    loops = [
                        np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]])
                    ]
                else:
                    loops = region_loops(func, self.x_range, self.y_range, floor)
                bands.append(
                    LevelPath(
                        floor,
                        loops,
                        axes,
                        fill_color=rgba[:3],
                        fill_opacity=1.0,
                        stroke_width=0,
                    )
                )
        self.bands = VGroup(*bands)
        super().__init__(self.bands, self.lines)


class RegionPlot(VMobject):
    """The region of a box where ``func(x, y) >= 0``, filled: its boundary is
    the zero level curve, closed along the box where the function is at or
    above zero there.

    Parameters
    ----------
    func
        The function, of two numbers; the region is where it is at or above 0.
    x_range, y_range
        The box, each ``(low, high)``.
    axes
        The coordinate system the plot is placed in; the scene's own if left out.
    kwargs
        The region's style; by default filled blue at half opacity, unstroked.
    """

    def __init__(
        self,
        func: Callable[[float, float], float],
        x_range: Sequence[float],
        y_range: Sequence[float],
        *,
        axes: CoordinateSystem | None = None,
        **kwargs: Any,
    ) -> None:
        self.function = func
        self.x_range = _range(x_range, "x_range")
        self.y_range = _range(y_range, "y_range")
        if "color" not in kwargs and "fill_color" not in kwargs:
            kwargs["fill_color"] = BLUE
        kwargs.setdefault("fill_opacity", 0.5)
        kwargs.setdefault("stroke_width", 0)
        super().__init__(**kwargs)
        for loop in region_loops(func, self.x_range, self.y_range):
            points = place(loop, axes)
            self.start_new_path(points[0])
            self.add_points_as_corners(points[1:])


# Listed data


class ScatterPlot(VGroup):
    """A dot at each of ``points`` (rows of 2 or 3 coordinates).

    ``radius`` and the rest of ``kwargs`` are each :class:`~.Dot`'s. The
    data are :attr:`data`.
    """

    def __init__(
        self, points: Any, *, axes: CoordinateSystem | None = None, **kwargs: Any
    ) -> None:
        self.data = _frozen(np.atleast_2d(points))
        radius = kwargs.pop("radius", DEFAULT_DOT_RADIUS)
        super().__init__(
            *(Dot(point, radius=radius, **kwargs) for point in place(self.data, axes))
        )


class ListLinePlot(VMobject):
    """A polyline through ``points`` (rows of 2 or 3 coordinates), in order.

    ``kwargs`` are its style; by default stroked yellow, as
    :meth:`.Axes.plot_line_graph`'s line. The data are :attr:`data`.
    """

    def __init__(
        self, points: Any, *, axes: CoordinateSystem | None = None, **kwargs: Any
    ) -> None:
        self.data = _frozen(np.atleast_2d(points))
        if "color" not in kwargs and "stroke_color" not in kwargs:
            kwargs["stroke_color"] = YELLOW
        super().__init__(**kwargs)
        self.set_points_as_corners(place(self.data, axes))


class Histogram(VGroup):
    """The counts of ``values`` in ``bins``, as bars standing on zero.

    ``bins`` is a count of equal bins over the values' range or the bins'
    edges, as :func:`numpy.histogram` takes it. Bar ``i`` spans edge ``i``
    to edge ``i + 1`` and rises to count ``i``; an empty bin's bar holds no
    points. ``kwargs`` are each bar's style; by default filled blue, edged in
    white. The data are :attr:`values`, :attr:`counts` and :attr:`edges`.
    """

    def __init__(
        self,
        values: Any,
        *,
        bins: int | Sequence[float] = 10,
        axes: CoordinateSystem | None = None,
        **kwargs: Any,
    ) -> None:
        self.values = _frozen(np.ravel(values))
        counts, edges = np.histogram(self.values, bins=bins)
        self.counts = _frozen(counts)
        self.edges = _frozen(edges)
        if "color" not in kwargs and "fill_color" not in kwargs:
            kwargs["fill_color"] = BLUE
        kwargs.setdefault("fill_opacity", 0.75)
        if "color" not in kwargs and "stroke_color" not in kwargs:
            kwargs["stroke_color"] = WHITE
        kwargs.setdefault("stroke_width", 1)
        bars = []
        for i, count in enumerate(self.counts):
            bar = VMobject(**kwargs)
            if count > 0:
                left, right = self.edges[i], self.edges[i + 1]
                corners = [
                    [left, 0],
                    [right, 0],
                    [right, count],
                    [left, count],
                    [left, 0],
                ]
                bar.set_points_as_corners(place(corners, axes))
            bars.append(bar)
        super().__init__(*bars)


class ErrorBars(VGroup):
    """A bar of error at each of ``points``, with a cap at each end.

    ``errors`` is one number per point (the bar runs that far to either side)
    or a ``(below, above)`` pair per point. The bar runs along the last
    coordinate: ``y`` for points of two, ``z`` for points of three. The caps
    are ``cap_width`` across, in scene units, along the direction the first
    coordinate grows. ``kwargs`` are each bar's style; by default stroked
    white. The data are :attr:`data` and :attr:`errors` (as pairs).
    """

    def __init__(
        self,
        points: Any,
        errors: Any,
        *,
        axes: CoordinateSystem | None = None,
        **kwargs: Any,
    ) -> None:
        self.data = _frozen(np.atleast_2d(points))
        spread = np.asarray(errors, dtype=float)
        if spread.ndim <= 1:
            spread = np.stack([np.broadcast_to(spread, len(self.data))] * 2, axis=1)
        if spread.shape != (len(self.data), 2):
            raise ValueError(
                f"ErrorBars takes one error or one (below, above) pair per point: "
                f"{len(self.data)} points, errors of shape {spread.shape}."
            )
        self.errors = _frozen(spread)
        cap = float(kwargs.pop("cap_width", 0.15))
        if "color" not in kwargs and "stroke_color" not in kwargs:
            kwargs["stroke_color"] = WHITE
        kwargs.setdefault("stroke_width", 2)
        last = self.data.shape[1] - 1
        bars = []
        for row, (below, above) in zip(self.data, self.errors, strict=True):
            low, high = row.copy(), row.copy()
            low[last] -= below
            high[last] += above
            across = row.copy()
            across[0] += 1.0
            a, b, origin, ahead = place([low, high, row, across], axes)
            direction = ahead - origin
            direction *= cap / 2 / np.linalg.norm(direction)
            bar = VMobject(**kwargs)
            bar.start_new_path(a)
            bar.add_points_as_corners([b])
            for end in (a, b):
                bar.start_new_path(end - direction)
                bar.add_points_as_corners([end + direction])
            bars.append(bar)
        super().__init__(*bars)


# Pictures


class _ColoredPicture(ImageMobject):
    """A function coloured over a grid, held as a picture that fills the plot's
    box: column ``j`` and row ``i`` of ``resolution = (columns, rows)`` sample
    the centre of their cell, in scene space, its coordinates read back
    through the axes; row 0 is the top.
    """

    def __init__(
        self,
        func: Callable[..., Any],
        x_range: Sequence[float],
        y_range: Sequence[float],
        *,
        coloring: Coloring,
        resolution: tuple[int, int],
        axes: CoordinateSystem | None,
        complex_argument: bool,
        **kwargs: Any,
    ) -> None:
        if isinstance(axes, ThreeDAxes):
            raise TypeError(
                f"A {type(self).__name__} on ThreeDAxes would be a surface in "
                "space, which is not drawn: place it on 2D axes, or leave out axes."
            )
        self.function = func
        self.x_range = _range(x_range, "x_range")
        self.y_range = _range(y_range, "y_range")
        self.coloring = coloring
        columns, rows = (int(n) for n in resolution)
        if columns < 1 or rows < 1:
            raise ValueError(
                f"A resolution is at least one sample a side: {resolution}."
            )
        self.resolution = (columns, rows)
        (x0, x1), (y0, y1) = self.x_range, self.y_range
        low, high = place([[x0, y0], [x1, y1]], axes)
        fractions_x = (np.arange(columns) + 0.5) / columns
        fractions_y = 1 - (np.arange(rows) + 0.5) / rows
        scene_x = low[0] + (high[0] - low[0]) * fractions_x
        scene_y = low[1] + (high[1] - low[1]) * fractions_y
        if axes is None:
            xs, ys = scene_x, scene_y
        else:
            xs = np.array([axes.point_to_coords([x, low[1], 0])[0] for x in scene_x])
            ys = np.array([axes.point_to_coords([low[0], y, 0])[1] for y in scene_y])
        if complex_argument:
            values = np.array(
                [[func(complex(x, y)) for x in xs] for y in ys], dtype=complex
            )
        else:
            values = _sample(func, xs, ys).astype(float)
        super().__init__(to_bytes(coloring.evaluate(values)), **kwargs)
        self.stretch_to_fit_width(abs(high[0] - low[0]))
        self.stretch_to_fit_height(abs(high[1] - low[1]))
        self.move_to((low + high) / 2)


class DensityPlot(_ColoredPicture):
    """``func(x, y)`` over a box, coloured by ``coloring`` on a grid of
    ``resolution = (columns, rows)`` samples and held as a picture that fills
    the box.

    By default the colouring is :data:`DEFAULT_SCALE` over the least and
    greatest value sampled (:data:`DEFAULT_DENSITY_COLORING`). A density plot
    is drawn in a 2D coordinate system: given :class:`~.ThreeDAxes` it
    refuses, by name.
    """

    def __init__(
        self,
        func: Callable[[float, float], float],
        x_range: Sequence[float],
        y_range: Sequence[float],
        *,
        coloring: Coloring = DEFAULT_DENSITY_COLORING,
        resolution: tuple[int, int] = (256, 256),
        axes: CoordinateSystem | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            func,
            x_range,
            y_range,
            coloring=coloring,
            resolution=resolution,
            axes=axes,
            complex_argument=False,
            **kwargs,
        )


class ComplexPlot(_ColoredPicture):
    """A complex function ``func(z)`` over a box of the plane ``z = x + iy``,
    coloured by ``coloring`` (domain colouring by default) on a grid of
    ``resolution = (columns, rows)`` samples and held as a picture that fills
    the box.

    A complex plot is drawn in a 2D coordinate system: given
    :class:`~.ThreeDAxes` it refuses, by name.
    """

    def __init__(
        self,
        func: Callable[[complex], complex],
        x_range: Sequence[float],
        y_range: Sequence[float],
        *,
        coloring: Coloring = DomainColoring(),
        resolution: tuple[int, int] = (256, 256),
        axes: CoordinateSystem | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            func,
            x_range,
            y_range,
            coloring=coloring,
            resolution=resolution,
            axes=axes,
            complex_argument=True,
            **kwargs,
        )
