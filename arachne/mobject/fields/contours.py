"""Level curves: a scalar channel shown as the curves where it takes chosen
values.

A :class:`FieldContours` samples its source on a grid of ``resolution =
(columns, rows)`` points over the box ``x_range`` by ``y_range``, its edges
included, and draws, for each of its levels, the curves where the samples,
read linearly along each line of the grid, take the level: through the
points where they cross the grid's lines, straight across each cell
(:func:`level_lines`). The curves are those of the drawing's own samples,
not of the source: the sampling ``field.samples`` and ``field.spacing``
report is the one used, and a coarser grid draws other curves.

Its members are its levels, fixed when it is made, each a derived path
holding however many pieces that level has at the shown time; the record
keeps a level's shown time and not its points. A level with no curve at an
instant holds a path of no extent at a point of a curve that is drawn
(else the box's centre), which moves no box and paints nothing. Each level
is drawn in its colour: its value through a colouring, or one ``color``.
"""

from __future__ import annotations

__all__ = ["FieldContours"]

import functools
import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import numpy as np

from ...constants import DEFAULT_STROKE_WIDTH
from ...fields.source import Source
from ...quantities import MAX_VECTOR
from ...utils.color import ManimColor
from ..graphing.plots import DEFAULT_SCALE
from ..three_d.coloring import ScaleColoring
from ..types.vectorized_mobject import VGroup, VMobject
from ..values import FrozenPoints, adopt
from .drawing import (
    FieldDrawing,
    PlacedPoints,
    axes_place,
    coloring_span,
    field_range,
    fixed_coloring,
)

#: The most levels one drawing shows: ``field.level`` reads them all.
MAX_LEVELS = MAX_VECTOR


def _nodes(sampling: tuple[Any, ...]) -> np.ndarray:
    """The grid points a drawing of ``sampling`` samples, row by row from
    the bottom, ``(rows * columns, 3)``.
    """
    _, x0, x1, y0, y1, columns, rows = sampling
    grid_x, grid_y = np.meshgrid(
        np.linspace(x0, x1, columns), np.linspace(y0, y1, rows)
    )
    return np.column_stack([grid_x.ravel(), grid_y.ravel(), np.zeros(rows * columns)])


def level_lines(
    values: np.ndarray, sampling: tuple[Any, ...], level: float
) -> list[np.ndarray]:
    """The curves where the function that reads ``values`` (``(rows,
    columns)``, on the grid of ``sampling``) linearly along each grid line
    takes ``level``, each an ``(n, 2)`` polyline through the points where it
    crosses the grid's lines, straight across each cell: a closed one ends
    on its first point, an open one ends on the box at both ends. A cell
    whose corners alternate is split as the mean of its corners says, as the
    function that reads it bilinearly splits it.
    """
    _, x0, x1, y0, y1, columns, rows = sampling
    xs = np.linspace(x0, x1, columns)
    ys = np.linspace(y0, y1, rows)
    shifted = np.asarray(values, dtype=np.float64) - level
    above = shifted >= 0
    # The crossing on each grid line between two samples, where there is one:
    # along x, edge (j, i) runs from sample (j, i) to (j, i + 1); along y,
    # from (j, i) to (j + 1, i).
    crossings: dict[int, tuple[float, float]] = {}

    def crossing(key: int) -> tuple[float, float]:
        found = crossings.get(key)
        if found is None:
            if key < rows * columns:
                j, i = divmod(key, columns)
                a, b = shifted[j, i], shifted[j, i + 1]
                share = a / (a - b)
                found = (xs[i] + share * (xs[i + 1] - xs[i]), ys[j])
            else:
                j, i = divmod(key - rows * columns, columns)
                a, b = shifted[j, i], shifted[j + 1, i]
                share = a / (a - b)
                found = (xs[i], ys[j] + share * (ys[j + 1] - ys[j]))
            crossings[key] = found
        return found

    corners = (
        above[:-1, :-1].astype(np.int8)
        | above[:-1, 1:].astype(np.int8) << 1
        | above[1:, 1:].astype(np.int8) << 2
        | above[1:, :-1].astype(np.int8) << 3
    )
    segments: list[tuple[int, int]] = []
    offset = rows * columns
    for j, i in zip(*np.nonzero((corners != 0) & (corners != 15)), strict=True):
        bottom = j * columns + i
        top = (j + 1) * columns + i
        left = offset + j * columns + i
        right = offset + j * columns + i + 1
        case = int(corners[j, i])
        if case in _SADDLES:
            mean = (
                shifted[j, i]
                + shifted[j, i + 1]
                + shifted[j + 1, i]
                + shifted[j + 1, i + 1]
            )
            pieces = _SADDLES[case][0 if mean >= 0 else 1]
        else:
            pieces = _PIECES[case]
        sides = {"b": bottom, "r": right, "t": top, "l": left}
        segments += [(sides[piece[0]], sides[piece[1]]) for piece in pieces]
    return [
        np.array([crossing(key) for key in chain], dtype=np.float64)
        for chain in _chains(segments)
    ]


#: The sides of a cell (bottom, right, top, left) each piece of it joins, by
#: which of its corners are at or above the level (bit 0 its lower left, 1
#: its lower right, 2 its upper right, 3 its upper left); a saddle (5, 10)
#: is split by its mean, at or above the level (first) or below (second).
_PIECES: dict[int, tuple[str, ...]] = {
    1: ("lb",),
    14: ("lb",),
    2: ("br",),
    13: ("br",),
    3: ("lr",),
    12: ("lr",),
    4: ("rt",),
    11: ("rt",),
    6: ("bt",),
    9: ("bt",),
    7: ("lt",),
    8: ("lt",),
}
_SADDLES: dict[int, tuple[tuple[str, ...], tuple[str, ...]]] = {
    5: (("lt", "br"), ("lb", "rt")),
    10: (("lb", "rt"), ("lt", "br")),
}


def _chains(segments: list[tuple[int, int]]) -> list[list[int]]:
    """``segments``, pairs of crossings, joined end to end into chains: the
    open ones first, from an end, then the closed ones, each ending on its
    first crossing.
    """
    joined: dict[int, list[int]] = {}
    for a, b in segments:
        joined.setdefault(a, []).append(b)
        joined.setdefault(b, []).append(a)
    chains = []
    starts = [key for key, near in joined.items() if len(near) == 1]
    for first in [*starts, *joined]:
        if not joined.get(first):
            continue
        chain = [first]
        while joined.get(chain[-1]):
            here = chain[-1]
            following = joined[here].pop()
            joined[following].remove(here)
            chain.append(following)
            if following == first:
                break
        chains.append(chain)
    return chains


def _pieces(curves: list[np.ndarray]) -> np.ndarray | None:
    """Polylines as cubic curves of straight lines, ``(4 * segments, 3)``;
    ``None`` for none.
    """
    found = []
    for curve in curves:
        points = np.column_stack([curve, np.zeros(len(curve))])
        starts, ends = points[:-1], points[1:]
        thirds = np.stack(
            [
                starts,
                starts + (ends - starts) / 3,
                starts + 2 * (ends - starts) / 3,
                ends,
            ],
            axis=1,
        )
        found.append(thirds.reshape(-1, 3))
    return np.concatenate(found) if found else None


@functools.lru_cache(maxsize=4)
def _contour_levels(
    source: Source,
    channel: str,
    sampling: tuple[Any, ...],
    time: Fraction,
    levels: tuple[float, ...],
) -> tuple[FrozenPoints, ...]:
    """The points of each level's curves of ``channel`` of ``source`` at
    ``time``, sampled on the grid of ``sampling``, in the source's
    coordinates; a level with none, a path of no extent at a point of a drawn
    curve (else the box's centre).
    """
    _, x0, x1, y0, y1, columns, rows = sampling
    values = np.asarray(source.read(channel, _nodes(sampling), time).values)
    grid = values.reshape(rows, columns)
    pieces = [_pieces(level_lines(grid, sampling, level)) for level in levels]
    drawn = next((p for p in pieces if p is not None), None)
    anchor = (
        drawn[0] if drawn is not None else np.array([(x0 + x1) / 2, (y0 + y1) / 2, 0.0])
    )
    return tuple(
        adopt(
            np.array(p if p is not None else np.repeat(anchor[np.newaxis], 4, axis=0)),
            FrozenPoints,
        )
        for p in pieces
    )


class FieldContours(FieldDrawing, VGroup):
    """A scalar channel of a source in the plane, as its level curves over
    the box ``x_range`` by ``y_range`` (see the module's docs).

    ``levels`` is how many levels (evenly spaced inside the colouring's
    range, which is fixed, unless given, over the values shown when the
    drawing is made) or the levels themselves, at most :data:`MAX_LEVELS`;
    ``resolution`` is ``(columns, rows)`` of grid points, at least two a
    side; each level is drawn in ``coloring``'s colour of its value (by
    default the plots' scale), or all in ``color``; ``stroke_width`` is the
    curves'; ``axes``, a 2D coordinate system, places the box in its
    coordinates; ``start`` and ``rate`` are its clock from the first sample
    on.

    ``FieldContours(Formula(dimension=2, h=X * X + Y * Y), "h", (-2, 2), (-2, 2), levels=[1, 2, 3])``
    """

    shows_ranks = ("scalar",)
    _field_levels: tuple[float, ...]
    _field_coloring: ScaleColoring | None

    def __init__(
        self,
        source: Source,
        channel: str,
        x_range: Sequence[float],
        y_range: Sequence[float],
        *,
        levels: int | Sequence[float] = 10,
        resolution: tuple[int, int] = (64, 64),
        coloring: ScaleColoring | None = None,
        color: Any = None,
        stroke_width: float = DEFAULT_STROKE_WIDTH,
        axes: Any = None,
        start: float | Fraction = 0,
        rate: float | Fraction = 1,
        **kwargs: Any,
    ) -> None:
        place = None if axes is None else axes_place(axes)
        x0, x1 = field_range(x_range, "x_range")
        y0, y1 = field_range(y_range, "y_range")
        columns, rows = (int(n) for n in resolution)
        if columns < 2 or rows < 2:
            raise ValueError(
                f"Level curves sample a grid of at least two points a side: {resolution}."
            )
        if color is not None and coloring is not None:
            raise ValueError("Level curves take a colour or a colouring, not both.")
        sampling = ("contours", x0, x1, y0, y1, columns, rows)
        super().__init__(**kwargs)
        self._init_field(
            source,
            channel,
            sampling=sampling,
            samples=(columns, rows),
            spacing=((x1 - x0) / (columns - 1), (y1 - y0) / (rows - 1)),
            place=place,
            start=start,
            rate=rate,
        )
        self._field_admit(_nodes(sampling))
        shown = self._field_shows()

        def values() -> np.ndarray | None:
            reading = shown.read(channel, _nodes(sampling), self._field_time)
            return None if reading.time_outside else np.asarray(reading.values)

        fixed = None
        if color is None or isinstance(levels, int):
            fixed = fixed_coloring(coloring or ScaleColoring(DEFAULT_SCALE), values)
        held = _levels(levels, None if fixed is None else coloring_span(fixed))
        if color is not None:
            colors = [ManimColor(color)] * len(held)
            fixed = None
        else:
            assert fixed is not None
            colors = [ManimColor.from_rgba(rgba) for rgba in fixed.evaluate(held)]
        self.__dict__["_field_levels"] = held
        self.__dict__["_field_coloring"] = fixed
        self.add(
            *(
                _LevelCurve(self, index, held, colors[index], stroke_width)
                for index in range(len(held))
            )
        )

    @property
    def levels(self) -> tuple[float, ...]:
        """The values the curves are drawn at, one member each."""
        return self._field_levels

    def _field_settle(self) -> None:
        """A drawing with no points of its own takes its placement from its
        first member.
        """
        members = self.__dict__.get("submobjects", ())
        if members and isinstance(members[0], _LevelCurve):
            place = members[0]._field_place
            if place is not self._field_place:
                self.__dict__["_field_place"] = place


def _levels(
    levels: int | Sequence[float], span: tuple[float, float] | None
) -> tuple[float, ...]:
    """The levels ``levels`` declares: that many, evenly spaced inside
    ``span``, or those given; at least one and at most :data:`MAX_LEVELS`,
    each finite.
    """
    if isinstance(levels, bool):
        raise TypeError(f"Levels are a count or a list of values, not {levels!r}.")
    if isinstance(levels, int):
        count = levels
        if not 1 <= count <= MAX_LEVELS:
            raise ValueError(
                f"Level curves show 1 to {MAX_LEVELS} levels, not {count}."
            )
        assert span is not None
        low, high = span
        return tuple(low + (high - low) * (k + 1) / (count + 1) for k in range(count))
    held = tuple(float(level) for level in levels)
    if not 1 <= len(held) <= MAX_LEVELS:
        raise ValueError(
            f"Level curves show 1 to {MAX_LEVELS} levels, not {len(held)}."
        )
    if not all(math.isfinite(level) for level in held):
        raise ValueError(f"Levels are finite numbers: {list(held)}.")
    return held


class _LevelCurve(PlacedPoints, FieldDrawing, VMobject):
    """One level of a :class:`FieldContours`: its curves, as one path."""

    shows_ranks = ("scalar",)
    _field_part = True
    _field_level: int
    _field_all_levels: tuple[float, ...]

    def __init__(
        self,
        of: FieldContours,
        level: int,
        levels: tuple[float, ...],
        color: ManimColor,
        stroke_width: float,
    ) -> None:
        super().__init__(stroke_color=color, stroke_width=stroke_width, fill_opacity=0)
        own = self.__dict__
        own["_field_level"] = level
        own["_field_all_levels"] = levels
        self._init_field(
            of._field_source,
            of._field_channel,
            sampling=of._field_sampling,
            samples=of._field_samples,
            spacing=of._field_spacing,
            place=of._field_place,
            start=of._field_start,
            rate=of._field_rate,
        )

    def _field_shape(self) -> np.ndarray:
        return _contour_levels(
            self._field_shows(),
            self._field_channel,
            self._field_sampling,
            self._field_time,
            self._field_all_levels,
        )[self._field_level]

    def _morph_key(self) -> str:
        return f"{super()._morph_key()} level {self._field_level}"
