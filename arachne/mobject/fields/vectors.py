"""Arrows: a vector channel shown as an arrow at each foot of a grid.

A :class:`FieldVectors` puts one arrow at each foot of a grid of feet over
the box ``x_range`` by ``y_range``, ``step`` apart along both axes from the
box's lower left corner. Each arrow runs from its foot by the source's
vector there, times ``length_scale``, exactly: its tip is
``foot + length_scale * value``. An arrow of no length draws nothing.

The arrows are coloured by their length through a colouring, in
``bands`` colour bands of equal width over its range (each band the scale's
colour at its middle), or all in one ``color``. They are drawn as one
derived path per band: the drawing's members are its bands, fixed when it
is made, each holding the arrows whose length falls in it at the shown time
as subpaths of one filled path, so the record keeps a band's shown time and
not its points. A band with no arrow at an instant holds a path of no extent
at the foot of an arrow that is drawn, which moves no box and paints
nothing.
"""

from __future__ import annotations

__all__ = ["FieldVectors"]

import functools
import math
from collections.abc import Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import numpy as np

from ...fields.source import Source
from ...utils.color import BLUE_E, GREEN, RED, YELLOW, ManimColor
from ..three_d.coloring import ScaleColoring
from ..types.vectorized_mobject import VGroup, VMobject
from ..values import FrozenPoints, adopt
from .drawing import (
    FieldDrawing,
    PlacedPoints,
    axes_place,
    coloring_span,
    fixed_coloring,
)

if TYPE_CHECKING:
    pass

#: The scale arrows are coloured through unless given one: by length, from
#: none to the longest shown when the drawing is made.
DEFAULT_ARROW_SCALE = (BLUE_E, GREEN, YELLOW, RED)

#: The arrows' colour bands unless given a count.
DEFAULT_BANDS = 128

#: An arrow's head: its length, a share of the arrow's, at most a share of
#: the feet's step; its half-width, a share of its length; the shaft's
#: half-width, a share of the step, never wider than the head.
HEAD_SHARE = 0.35
HEAD_MAX = 0.3
HEAD_HALF_WIDTH = 0.45
SHAFT_HALF_WIDTH = 0.025


def _range(values: Sequence[float], name: str) -> tuple[float, float]:
    low, high = float(values[0]), float(values[1])
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        raise ValueError(f"{name} runs from low to high: {list(values)}.")
    return low, high


def _feet(sampling: tuple[Any, ...]) -> np.ndarray:
    """The feet of arrows of ``sampling``, row by row from the bottom,
    ``(nx * ny, 3)``.
    """
    _, x0, y0, step, nx, ny, _ = sampling
    xs = x0 + step * np.arange(nx)
    ys = y0 + step * np.arange(ny)
    grid_x, grid_y = np.meshgrid(xs, ys)
    return np.column_stack([grid_x.ravel(), grid_y.ravel(), np.zeros(nx * ny)])


def _polygons(feet: np.ndarray, vectors: np.ndarray, step: float) -> np.ndarray:
    """Each arrow as a closed polygon of seven corners, as cubic curves of
    straight lines: ``(n, 28, 3)``.
    """
    lengths = np.linalg.norm(vectors, axis=1)
    along = vectors / lengths[:, np.newaxis]
    across = np.column_stack([-along[:, 1], along[:, 0], np.zeros(len(along))])
    head = np.minimum(HEAD_SHARE * lengths, HEAD_MAX * step)
    half = HEAD_HALF_WIDTH * head
    shaft = np.minimum(SHAFT_HALF_WIDTH * step, 0.3 * half)
    tips = feet + vectors
    neck = tips - along * head[:, np.newaxis]

    def at(base: np.ndarray, width: np.ndarray) -> np.ndarray:
        return base + across * width[:, np.newaxis]

    corners = np.stack(
        [
            at(feet, shaft),
            at(neck, shaft),
            at(neck, half),
            tips,
            at(neck, -half),
            at(neck, -shaft),
            at(feet, -shaft),
        ],
        axis=1,
    )
    starts = corners
    ends = np.roll(corners, -1, axis=1)
    thirds = np.stack(
        [starts, starts + (ends - starts) / 3, starts + 2 * (ends - starts) / 3, ends],
        axis=2,
    )
    return thirds.reshape(len(feet), 28, 3)


@functools.lru_cache(maxsize=4)
def _arrow_bands(
    source: Source,
    channel: str,
    sampling: tuple[Any, ...],
    time: Fraction,
    magnitudes: tuple[float, float],
    bands: int,
) -> tuple[FrozenPoints, ...]:
    """The points of each band of arrows of ``sampling`` showing ``channel``
    of ``source`` at ``time``, in the source's coordinates: the arrows whose
    length (before the scale) falls in the band, as subpaths; a band with
    none, a path of no extent at the foot of a drawn arrow.
    """
    step, scale = sampling[3], sampling[6]
    feet = _feet(sampling)
    values = np.asarray(source.read(channel, feet, time).values)
    lengths = np.linalg.norm(values, axis=1)
    drawn = np.isfinite(lengths) & (lengths > 0)
    low, high = magnitudes
    if bands == 1:
        band = np.zeros(len(feet), dtype=np.int64)
    else:
        share = np.where(drawn, (lengths - low) / (high - low), 0.0)
        band = np.clip(np.floor(share * bands), 0, bands - 1).astype(np.int64)
    where = np.flatnonzero(drawn)
    anchor = feet[where[0]] if len(where) else feet[0]
    polygons = (
        _polygons(feet[where], values[where] * scale, step) if len(where) else None
    )
    found = []
    for index in range(bands):
        mine = np.flatnonzero(band[where] == index) if len(where) else []
        if len(mine):
            assert polygons is not None
            points = polygons[mine].reshape(-1, 3)
        else:
            points = np.repeat(anchor[np.newaxis], 4, axis=0)
        found.append(adopt(np.array(points), FrozenPoints))
    return tuple(found)


class FieldVectors(FieldDrawing, VGroup):
    """A vector channel of a source in the plane, as arrows on a grid of
    feet ``step`` apart over the box ``x_range`` by ``y_range`` (see the
    module's docs).

    ``length_scale`` scales every arrow; ``coloring`` (a
    :class:`~.ScaleColoring` of the arrows' lengths, by default
    :data:`DEFAULT_ARROW_SCALE` from 0 to the longest shown when the drawing
    is made) is drawn in ``bands`` colour bands, or every arrow is ``color``;
    ``axes``, a 2D coordinate system, places the feet in its coordinates.
    Arrows in space (``z_range``) are not drawn yet.
    """

    shows_ranks = ("vector",)

    def __init__(
        self,
        source: Source,
        channel: str,
        x_range: Sequence[float],
        y_range: Sequence[float],
        z_range: Sequence[float] | None = None,
        *,
        step: float = 0.5,
        length_scale: float = 1.0,
        coloring: ScaleColoring | None = None,
        bands: int = DEFAULT_BANDS,
        color: Any = None,
        axes: Any = None,
        **kwargs: Any,
    ) -> None:
        if z_range is not None:
            raise ValueError("Arrows in space are not drawn yet: leave out z_range.")
        place = None if axes is None else axes_place(axes)
        x0, x1 = _range(x_range, "x_range")
        y0, y1 = _range(y_range, "y_range")
        step = float(step)
        if not (math.isfinite(step) and step > 0):
            raise ValueError(f"A step is above 0, not {step}.")
        length_scale = float(length_scale)
        if not math.isfinite(length_scale):
            raise ValueError(f"A length scale is finite, not {length_scale}.")
        bands = int(bands)
        if bands < 1:
            raise ValueError(
                f"Arrows are drawn in one colour band or more, not {bands}."
            )
        if color is not None and coloring is not None:
            raise ValueError("Arrows take a colour or a colouring, not both.")
        nx = math.floor((x1 - x0) / step + 1e-9) + 1
        ny = math.floor((y1 - y0) / step + 1e-9) + 1
        sampling = ("arrows", x0, y0, step, nx, ny, length_scale)
        super().__init__(**kwargs)
        self._init_field(
            source,
            channel,
            sampling=sampling,
            samples=(nx, ny),
            spacing=(step, step),
            place=place,
        )
        shown = self._field_shows()
        domain = shown.domain()
        if domain is not None and not domain.contains(_feet(sampling)).all():
            raise ValueError(
                f"The arrows sample their source outside the source's domain"
                f" ({domain.low} to {domain.high}): keep x_range and y_range inside it."
            )
        if color is not None:
            bands = 1
            colors = [ManimColor(color)]
            magnitudes = (0.0, 1.0)
        else:
            if coloring is None:
                coloring = ScaleColoring(DEFAULT_ARROW_SCALE)

            def lengths() -> np.ndarray:
                reading = shown.read(channel, _feet(sampling), self._field_time)
                found = np.linalg.norm(np.asarray(reading.values), axis=1)
                longest = float(np.nanmax(found)) if np.isfinite(found).any() else 0.0
                return np.array([0.0, longest if longest > 0 else 1.0])

            coloring = fixed_coloring(coloring, lengths)
            magnitudes = coloring_span(coloring)
            width = (magnitudes[1] - magnitudes[0]) / bands
            middles = magnitudes[0] + width * (np.arange(bands) + 0.5)
            colors = [ManimColor.from_rgba(rgba) for rgba in coloring.evaluate(middles)]
        self.__dict__["_field_coloring"] = coloring
        members = [
            _ArrowBand(self, index, bands, magnitudes, colors[index])
            for index in range(bands)
        ]
        self.add(*members)

    @property
    def bands(self) -> int:
        """How many colour bands the arrows are drawn in."""
        return len(self.submobjects)

    def _field_settle(self) -> None:
        """A drawing with no points of its own takes its placement from its
        first member.
        """
        members = self.__dict__.get("submobjects", ())
        if members and isinstance(members[0], _ArrowBand):
            place = members[0]._field_place
            if place is not self._field_place:
                self.__dict__["_field_place"] = place


class _ArrowBand(PlacedPoints, FieldDrawing, VMobject):
    """One colour band of a :class:`FieldVectors`: the arrows whose length
    falls in it, as one filled path.
    """

    shows_ranks = ("vector",)
    _field_band: int
    _field_bands: int
    _field_magnitudes: tuple[float, float]

    def __init__(
        self,
        of: FieldVectors,
        band: int,
        bands: int,
        magnitudes: tuple[float, float],
        color: ManimColor,
    ) -> None:
        super().__init__(fill_color=color, fill_opacity=1.0, stroke_width=0)
        own = self.__dict__
        own["_field_band"] = band
        own["_field_bands"] = bands
        own["_field_magnitudes"] = magnitudes
        self._init_field(
            of._field_source,
            of._field_channel,
            sampling=of._field_sampling,
            samples=of._field_samples,
            spacing=of._field_spacing,
            place=of._field_place,
        )

    def _field_shape(self) -> np.ndarray:
        return _arrow_bands(
            self._field_shows(),
            self._field_channel,
            self._field_sampling,
            self._field_time,
            self._field_magnitudes,
            self._field_bands,
        )[self._field_band]

    def _morph_key(self) -> str:
        return f"{super()._morph_key()} band {self._field_band}"
