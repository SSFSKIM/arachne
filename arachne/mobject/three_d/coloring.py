"""Colourings: how a value at a point becomes a colour, declared as frozen values.

A plot that colours by a value keeps its colouring as a field beside the colours
it made, so what the colours mean is part of the scene's state, and the same
colouring can be evaluated again elsewhere. Each colouring evaluates an array of
values at once: :meth:`evaluate` returns RGBA in ``[0, 1]`` with one row per
value, the shape of the values with a last axis of 4.

- :class:`ScaleColoring`: a real value through a colour scale.
- :class:`DomainColoring`: a complex value, its argument as hue (an argument of
  0 is red, and the hue turns with the argument counterclockwise), with optional
  bands of modulus.
- :class:`SheetColoring`: one colour per sheet, by a sheet's index.

A value that is not finite (``nan``, an infinity) is given a transparent colour.
"""

from __future__ import annotations

__all__ = ["DomainColoring", "ScaleColoring", "SheetColoring"]

import dataclasses
import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from arachne.utils.color import ManimColor

#: A colour as four floats in ``[0, 1]``.
RGBA = tuple[float, float, float, float]


def _rgba(color: Any) -> RGBA:
    r, g, b, a = (float(c) for c in ManimColor(color).to_rgba())
    return (r, g, b, a)


def _is_stop(entry: Any) -> bool:
    """Whether ``entry`` is a ``(colour, value)`` pair rather than a colour."""
    return (
        isinstance(entry, tuple)
        and len(entry) == 2
        and isinstance(entry[1], (int, float, np.integer, np.floating))
        and not isinstance(entry[1], bool)
    )


@dataclasses.dataclass(frozen=True)
class ScaleColoring:
    """A real value through a colour scale.

    ``scale`` is a sequence of colours, spread evenly over ``range``, or of
    ``(colour, value)`` pairs, each colour placed at its value (the values in
    increasing order; two stops at one value make a step there). A value is
    coloured by interpolating the two stops around it, component by component;
    a value below the first stop takes its colour, one above the last takes the
    last's, and a value at a step takes the step's upper colour. ``range`` is ``(low, high)`` for a scale of colours alone; left
    out, it is the least and greatest finite value of each array evaluated.
    ``jumps`` declares the values at which the colouring changes abruptly, so
    that a mesh coloured at its points can be cut there; evaluation does not
    read it.

    Kept as given in plain form: ``scale`` as ``((r, g, b, a), value)`` pairs,
    ``value`` ``None`` for a scale of colours alone.
    """

    scale: Any
    range: tuple[float, float] | None = dataclasses.field(default=None, kw_only=True)
    jumps: tuple[float, ...] = dataclasses.field(default=(), kw_only=True)

    def __post_init__(self) -> None:
        entries = list(self.scale)
        if not entries:
            raise ValueError("A ScaleColoring needs at least one colour.")
        stops = [_is_stop(entry) for entry in entries]
        if any(stops) and not all(stops):
            raise ValueError(
                "A ScaleColoring's scale is colours alone or (colour, value) pairs, "
                "not a mix of the two."
            )
        scale: tuple[tuple[RGBA, float | None], ...]
        if all(stops):
            values = [float(value) for _, value in entries]
            scale = tuple(
                (_rgba(color), value)
                for (color, _), value in zip(entries, values, strict=True)
            )
            if any(b < a for a, b in zip(values, values[1:], strict=False)):
                raise ValueError(
                    f"A ScaleColoring's values must not decrease: {values}."
                )
            if self.range is not None:
                raise ValueError(
                    "A ScaleColoring whose colours carry their values takes no range."
                )
        else:
            scale = tuple((_rgba(color), None) for color in entries)
        object.__setattr__(self, "scale", scale)
        if self.range is not None:
            low, high = (float(v) for v in self.range)
            if not low <= high:
                raise ValueError(
                    f"A ScaleColoring's range must be (low, high): {self.range}."
                )
            object.__setattr__(self, "range", (low, high))
        object.__setattr__(self, "jumps", tuple(float(v) for v in self.jumps))

    def pivots(self, values: np.ndarray) -> np.ndarray:
        """The value of each stop of the scale, for evaluating ``values``."""
        given = [value for _, value in self.scale]
        if given[0] is not None:
            return np.array(given, dtype=float)
        if self.range is not None:
            low, high = self.range
        else:
            finite = values[np.isfinite(values)]
            low, high = (
                (float(finite.min()), float(finite.max()))
                if finite.size
                else (0.0, 1.0)
            )
        return np.linspace(low, high, len(self.scale))

    def evaluate(self, values: Any) -> np.ndarray:
        """The colour of each of ``values``, RGBA in ``[0, 1]``."""
        v = np.asarray(values, dtype=float)
        colors = np.array([color for color, _ in self.scale], dtype=float)
        out = np.zeros((*v.shape, 4))
        finite = np.isfinite(v)
        if len(colors) == 1:
            out[finite] = colors[0]
            return out
        pivots = self.pivots(v)
        x = v[finite]
        index = np.clip(
            np.searchsorted(pivots, x, side="right") - 1, 0, len(pivots) - 2
        )
        low, high = pivots[index], pivots[index + 1]
        width = high - low
        with np.errstate(divide="ignore", invalid="ignore"):
            t = np.where(width > 0, (x - low) / np.where(width > 0, width, 1.0), 1.0)
        t = np.clip(t, 0.0, 1.0)[:, None]
        found = colors[index] * (1 - t) + colors[index + 1] * t
        # Past either end, the end's own stop: below a step at the first
        # value, the step's lower colour.
        found[x < pivots[0]] = colors[0]
        found[x > pivots[-1]] = colors[-1]
        out[finite] = found
        return out


def _hsv_to_rgb(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Hue, saturation and value in ``[0, 1]`` to RGB, elementwise."""
    sector = h * 6.0
    i = np.floor(sector).astype(int) % 6
    f = sector - np.floor(sector)
    p = v * (1 - s)
    q = v * (1 - s * f)
    t = v * (1 - s * (1 - f))
    choices = [
        np.stack([v, t, p], -1),
        np.stack([q, v, p], -1),
        np.stack([p, v, t], -1),
        np.stack([p, q, v], -1),
        np.stack([t, p, v], -1),
        np.stack([v, p, q], -1),
    ]
    out = np.zeros((*h.shape, 3))
    for k, choice in enumerate(choices):
        out[i == k] = choice[i == k]
    return out


@dataclasses.dataclass(frozen=True)
class DomainColoring:
    """A complex value's argument as hue, with optional bands of modulus.

    The hue is the argument as a fraction of a turn: an argument of 0 is red,
    a quarter turn yellow-green, half a turn cyan, three quarters violet.
    ``saturation`` is the colours' saturation, in ``[0, 1]``. With ``bands``
    a number greater than 1, the modulus is drawn in bands between successive
    powers of it: across each band the colour's value rises from 0.6 at its
    inner edge to 1 at its outer, so each power of ``bands`` is an abrupt edge.
    Without bands the value is 1 everywhere. A value of modulus 0 with bands, and
    a value that is not finite, take no hue: the first black, the second
    transparent.
    """

    bands: float | None = dataclasses.field(default=None, kw_only=True)
    saturation: float = dataclasses.field(default=1.0, kw_only=True)

    def __post_init__(self) -> None:
        if self.bands is not None:
            if not float(self.bands) > 1:
                raise ValueError(f"DomainColoring's bands must exceed 1: {self.bands}.")
            object.__setattr__(self, "bands", float(self.bands))
        saturation = float(self.saturation)
        if not 0 <= saturation <= 1:
            raise ValueError(
                f"DomainColoring's saturation must lie in [0, 1]: {self.saturation}."
            )
        object.__setattr__(self, "saturation", saturation)

    def evaluate(self, values: Any) -> np.ndarray:
        """The colour of each of ``values`` (complex), RGBA in ``[0, 1]``."""
        z = np.asarray(values, dtype=complex)
        out = np.zeros((*z.shape, 4))
        finite = np.isfinite(z)
        w = z[finite]
        hue = np.mod(np.angle(w) / (2 * math.pi), 1.0)
        if self.bands is None:
            value = np.ones(w.shape)
        else:
            modulus = np.abs(w)
            value = np.zeros(w.shape)
            banded = modulus > 0
            level = np.log(modulus[banded]) / math.log(self.bands)
            value[banded] = 0.6 + 0.4 * np.mod(level, 1.0)
        saturation = np.full(w.shape, self.saturation)
        out[finite, :3] = _hsv_to_rgb(hue, saturation, value)
        out[finite, 3] = 1.0
        return out


@dataclasses.dataclass(frozen=True)
class SheetColoring:
    """One colour per sheet: sheet ``i`` takes ``colors[i % len(colors)]``.

    Kept as given in plain form: ``colors`` as ``(r, g, b, a)`` tuples.
    """

    colors: Any

    def __post_init__(self) -> None:
        colors: Sequence[Any] = list(self.colors)
        if not colors:
            raise ValueError("A SheetColoring needs at least one colour.")
        object.__setattr__(self, "colors", tuple(_rgba(color) for color in colors))

    def evaluate(self, values: Any) -> np.ndarray:
        """The colour of each sheet index of ``values``, RGBA in ``[0, 1]``."""
        sheets = np.asarray(values)
        if not np.issubdtype(sheets.dtype, np.integer):
            raise TypeError(f"Sheet indices are integers, not {sheets.dtype}.")
        table = np.array(self.colors, dtype=float)
        return table[np.mod(sheets, len(table))]


def to_bytes(rgba: np.ndarray) -> np.ndarray:
    """RGBA in ``[0, 1]`` as uint8, each component rounded to the nearest level."""
    return np.round(np.clip(rgba, 0.0, 1.0) * 255).astype(np.uint8)
