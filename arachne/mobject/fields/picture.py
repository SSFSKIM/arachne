"""The colour picture: a scalar channel coloured over a box of its plane.

A :class:`FieldPicture` samples its source at the centres of a grid of
``resolution = (columns, rows)`` cells over the box ``x_range`` by
``y_range`` (row 0 at the top), colours each value through its colouring
(a :class:`~.ScaleColoring`) and shows the result as an image that fills
the box, placed by its placement. Its recorded state is its source, its
channel, its colouring, its sampling, its placement, its opacity and the
source time it shows (and, for a bake, the shown tick's rows); its pixels
are made from those when a frame is drawn, never stored. A cell's colour is
its centre's value through the colouring exactly; the pixels between cells
are the image's resampling of colours, which carry no value.

A colouring given with no range is fixed when the picture is made, over the
least and greatest values it shows then, so its colours mean the same
values at every instant.
"""

from __future__ import annotations

__all__ = ["FieldPicture"]

import functools
from collections.abc import Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL.Image import Resampling

from ...fields.source import Source
from ..graphing.plots import DEFAULT_SCALE
from ..three_d.coloring import ScaleColoring, to_bytes
from ..types.image_mobject import AbstractImageMobject
from ..values import FrozenPixels, adopt
from .drawing import (
    FieldDrawing,
    PlacedPoints,
    axes_place,
    field_range,
    fixed_coloring,
)

if TYPE_CHECKING:
    from typing import Self

    from ..mobject import Mobject


def _centres(sampling: tuple[Any, ...]) -> np.ndarray:
    """The positions a picture of ``sampling`` samples, row by row from the
    top, ``(rows * columns, 3)``.
    """
    _, x0, x1, y0, y1, columns, rows = sampling
    xs = x0 + (x1 - x0) * (np.arange(columns) + 0.5) / columns
    ys = y1 - (y1 - y0) * (np.arange(rows) + 0.5) / rows
    grid_x, grid_y = np.meshgrid(xs, ys)
    return np.column_stack([grid_x.ravel(), grid_y.ravel(), np.zeros(rows * columns)])


@functools.lru_cache(maxsize=8)
def _picture_pixels(
    source: Source,
    channel: str,
    sampling: tuple[Any, ...],
    time: Fraction,
    coloring: ScaleColoring,
    opacity: float,
) -> FrozenPixels:
    """The pixels of a picture of ``sampling`` showing ``channel`` of
    ``source`` at ``time`` through ``coloring``, ``opacity`` opaque: RGBA
    bytes, a row a cell row, NaN (outside) transparent.
    """
    columns, rows = sampling[5], sampling[6]
    reading = source.read(channel, _centres(sampling), time)
    rgba = coloring.evaluate(np.asarray(reading.values).reshape(rows, columns))
    if opacity < 1:
        rgba[..., 3] *= opacity
    return adopt(to_bytes(rgba), FrozenPixels)


class FieldPicture(PlacedPoints, FieldDrawing, AbstractImageMobject):
    """A scalar channel of a source in the plane, coloured over the box
    ``x_range`` by ``y_range`` (see the module's docs).

    ``coloring`` is a :class:`~.ScaleColoring` (by default the plots' scale
    over the values shown when the picture is made); ``resolution`` is
    ``(columns, rows)``; ``axes``, a 2D coordinate system, places the box
    in its coordinates (a :class:`~.ThreeDAxes` is refused, by name);
    ``start`` and ``rate`` are its clock from the first sample on (a source
    brought in at scene time 2 whose time begins at 0 takes ``start=2``).

    ``FieldPicture(Formula(dimension=2, h=sin(X - T)), "h", (-4, 4), (-2, 2))``
    """

    shows_ranks = ("scalar",)
    _field_coloring: ScaleColoring
    _field_opacity: float

    def __init__(
        self,
        source: Source,
        channel: str,
        x_range: Sequence[float],
        y_range: Sequence[float],
        *,
        coloring: ScaleColoring | None = None,
        resolution: tuple[int, int] = (256, 256),
        axes: Any = None,
        resampling_algorithm: Resampling = Resampling.BICUBIC,
        start: float | Fraction = 0,
        rate: float | Fraction = 1,
        **kwargs: Any,
    ) -> None:
        place = None if axes is None else axes_place(axes)
        x0, x1 = field_range(x_range, "x_range")
        y0, y1 = field_range(y_range, "y_range")
        columns, rows = (int(n) for n in resolution)
        if columns < 1 or rows < 1:
            raise ValueError(f"A resolution is at least one cell a side: {resolution}.")
        if coloring is None:
            coloring = ScaleColoring(DEFAULT_SCALE)
        super().__init__(
            scale_to_resolution=0, resampling_algorithm=resampling_algorithm, **kwargs
        )
        sampling = ("picture", x0, x1, y0, y1, columns, rows)
        self._init_field(
            source,
            channel,
            sampling=sampling,
            samples=(columns, rows),
            spacing=((x1 - x0) / columns, (y1 - y0) / rows),
            place=place,
            start=start,
            rate=rate,
        )
        shown = self._field_shows()
        domain = shown.domain()
        if domain is not None and not shown.contains(_centres(sampling)).all():
            raise ValueError(
                f"The picture samples its source outside the source's domain"
                f" ({domain.low} to {domain.high}): keep x_range and y_range inside it."
            )

        def values() -> np.ndarray | None:
            reading = shown.read(channel, _centres(sampling), self._field_time)
            return None if reading.time_outside else np.asarray(reading.values)

        self.__dict__["_field_coloring"] = fixed_coloring(coloring, values)
        self.__dict__["_field_opacity"] = 1.0

    @property
    def coloring(self) -> ScaleColoring:
        """How a value becomes a colour."""
        return self._field_coloring

    @property
    def opacity(self) -> float:
        """How opaque the picture is, from 0 to 1."""
        return self._field_opacity

    @property
    def pixel_array(self) -> FrozenPixels:
        """The picture's pixels, as :meth:`get_pixel_array` makes them."""
        return self.get_pixel_array()

    @pixel_array.setter
    def pixel_array(self, value: Any) -> None:
        raise AttributeError(
            "a FieldPicture's pixels are its source's values, coloured: show"
            " another source with another picture"
        )

    def get_pixel_array(self) -> FrozenPixels:
        """The pixels: the source read at the cells' centres at the shown
        time, through the colouring.
        """
        return _picture_pixels(
            self._field_shows(),
            self._field_channel,
            self._field_sampling,
            self._field_time,
            self._field_coloring,
            self._field_opacity,
        )

    def _field_shape(self) -> np.ndarray:
        """The box's corners: top left, top right, bottom left, bottom right."""
        _, x0, x1, y0, y1, _, _ = self._field_sampling
        return np.array([[x0, y1, 0.0], [x1, y1, 0.0], [x0, y0, 0.0], [x1, y0, 0.0]])

    def set_opacity(self, alpha: float) -> Self:
        """Show the picture ``alpha`` opaque, from 0 to 1."""
        self.__dict__["_field_opacity"] = min(max(float(alpha), 0.0), 1.0)
        return self

    def fade(self, darkness: float = 0.5, family: bool = True) -> Self:
        """Show the picture ``1 - darkness`` opaque."""
        self.set_opacity(1 - darkness)
        super().fade(darkness, family)
        return self

    def interpolate_color(
        self, mobject1: Mobject, mobject2: Mobject, alpha: float
    ) -> Self:
        """The opacity between ``mobject1``'s and ``mobject2``'s."""
        start = self._field_same(mobject1)
        end = self._field_same(mobject2)
        low, high = start._field_opacity, end._field_opacity  # type: ignore[attr-defined]
        self.__dict__["_field_opacity"] = float(low + (high - low) * alpha)
        return self
