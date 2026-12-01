"""Gridded sources: values on a grid, at steps in time, and the one way they
are read.

**The layout.** A channel's values at one instant are an array of shape
``grid.shape`` (``(nx, ny)`` in the plane, ``(nx, ny, nz)`` in space), with
three trailing components for a vector. On a plane grid a vector may be
stored with two, ``(nx, ny, 2)``, its third component 0: it is kept so
(a bake's rows uncopied) and every read, and a whole array asked for, has
the three, z 0, put back. Sample ``[i, j, k]`` sits at
``origin + (i, j, k) * spacing``: the origin is the centre of the first
cell, not its corner. Read ``"nearest"``, a source's domain is its cells'
extents (half a spacing past the outermost centres), the upper edge
excluded, since a tie goes to the higher index; read ``"linear"``, the
span between the outermost centres. :meth:`Grid.contains` is that rule,
the one the readers apply. Nothing is clamped: a position outside
reads NaN and says so. :func:`read_nearest` and :func:`read_linear` are that
reading, for any array in the layout; a gridded source added later
uses them as they are.

**In time**, a gridded source is stepped: its steps sit at
``start + k * step`` of its own time, and between two steps it reads by a
declared rule, ``"previous"``, ``"nearest"`` (a tie goes to the later) or
``"linear"``. A time before the first step or after the last is outside.
A bake is the stepped source whose steps are the 60 Hz ticks of its stay and
whose rule is ``"previous"``.

:class:`ArraySource` holds its arrays, copied in when it is made;
:func:`sampled` makes one from a scene's own function, called once per
sample then and never again.
:class:`BakeSource` names channels of a bake (:mod:`arachne.timeline.bake`),
read by the record's bakes, and its time is scene time; a drawing of one is
handed the shown tick's rows by its driver (:meth:`BakeSource.resolved`),
because a frame is drawn with no record in reach.
"""

from __future__ import annotations

__all__ = [
    "ArraySource",
    "BakeSource",
    "Grid",
    "read_linear",
    "read_nearest",
    "sampled",
]

import hashlib
import itertools
import math
import struct
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from ..timeline.bake import BakeRef
from ..timeline.clock import TICK_RATE
from .source import (
    Box,
    ChannelSpec,
    GriddedSource,
    Reading,
    check_rank,
    exact_time,
    frozen,
    immutable,
    positions_of,
    source_class,
)

if TYPE_CHECKING:
    from ..timeline.bake import Bakes

#: How close, in cells, a position must come to a sample to read as on it:
#: a position computed as ``origin + i * spacing`` comes back to ``i`` only
#: to within rounding.
SNAP = 1e-9

#: The ways a gridded source reads between samples in space, and in time.
SPACE_RULES = ("nearest", "linear")
TIME_RULES = ("previous", "nearest", "linear")


@dataclass(frozen=True)
class Grid:
    """A grid of samples: its ``shape`` (samples along each axis), the
    ``origin`` (the first sample's centre) and the ``spacing`` along each
    axis, in the plane (two axes) or in space (three). A single number for
    the spacing serves every axis.
    """

    shape: tuple[int, ...]
    origin: tuple[float, ...]
    spacing: tuple[float, ...]

    def __post_init__(self) -> None:
        shape = tuple(int(n) for n in self.shape)
        if len(shape) not in (2, 3) or any(n < 1 for n in shape):
            raise ValueError(
                f"A grid has two or three axes of one sample or more, not {self.shape}."
            )
        origin = tuple(float(v) for v in self.origin)
        spacing = self.spacing
        if isinstance(spacing, (int, float)):
            spacing = (spacing,) * len(shape)
        spacing = tuple(float(v) for v in spacing)
        if len(origin) != len(shape) or len(spacing) != len(shape):
            raise ValueError(
                f"A grid of {len(shape)} axes has as many origin coordinates and"
                f" spacings: {origin}, {spacing}."
            )
        if not all(math.isfinite(v) for v in origin) or not all(
            math.isfinite(v) and v > 0 for v in spacing
        ):
            raise ValueError("A grid's origin is finite and its spacing above 0.")
        object.__setattr__(self, "shape", shape)
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "spacing", spacing)

    @property
    def dimension(self) -> int:
        return len(self.shape)

    def domain(self, interpolation: str) -> Box:
        """Where a source on this grid read by ``interpolation`` has values:
        read ``"nearest"``, the cells' extents, their upper edge excluded (a
        tie goes to the higher index, which past the last cell is none).
        """
        half = 0.5 if interpolation == "nearest" else 0.0
        low = tuple(
            o - half * s for o, s in zip(self.origin, self.spacing, strict=True)
        )
        high = tuple(
            o + (n - 1 + half) * s
            for o, s, n in zip(self.origin, self.spacing, self.shape, strict=True)
        )
        return Box(low, high, open_high=interpolation == "nearest")

    def contains(self, positions: Any, interpolation: str) -> np.ndarray:
        """Per position, whether a read by ``interpolation`` has a value
        there: the readers' own rule, in cells, so that what a drawing admits
        is what it reads.
        """
        return _inside(self, self.to_grid(positions_of(positions)), interpolation)

    def to_grid(self, positions: np.ndarray) -> np.ndarray:
        """``positions`` (``(n, 3)``) in cells of this grid: ``(n, axes)``,
        within :data:`SNAP` of a sample taken as on it.
        """
        axes = self.dimension
        cells = (positions[:, :axes] - np.array(self.origin)) / np.array(self.spacing)
        nearest = np.round(cells)
        return np.where(np.abs(cells - nearest) <= SNAP, nearest, cells)

    def from_grid(self, cells: Sequence[float]) -> tuple[float, float, float]:
        """The position, in the source's coordinates, of the grid point ``cells``."""
        found = [
            o + c * s for o, c, s in zip(self.origin, cells, self.spacing, strict=True)
        ]
        return (*found, *(0.0,) * (3 - len(found)))  # type: ignore[return-value]

    def _bytes(self) -> bytes:
        axes = self.dimension
        return (
            bytes([axes])
            + struct.pack(f"<{axes}q", *self.shape)
            + struct.pack(f"<{2 * axes}d", *self.origin, *self.spacing)
        )


def _inside(grid: Grid, found: np.ndarray, interpolation: str) -> np.ndarray:
    """Per row of ``found`` (positions in cells), whether a read by
    ``interpolation`` has a value there.
    """
    shape = np.array(grid.shape)
    if interpolation == "nearest":
        index = np.floor(found + 0.5)
        return np.all((index >= 0) & (index < shape), axis=1)
    return np.all((found >= 0) & (found <= shape - 1), axis=1)


def _layout(values: np.ndarray, grid: Grid) -> np.ndarray:
    array = np.asarray(values)
    check_rank(array.shape, grid.shape, "An array read on a grid")
    return array


def _three(values: np.ndarray, vector: bool) -> np.ndarray:
    """``values`` with a plane vector's left-out third component, 0, put
    back; anything else as it is.
    """
    if not vector or values.shape[-1] == 3:
        return values
    return np.concatenate([values, np.zeros((*values.shape[:-1], 1))], axis=-1)


def _whole(values: np.ndarray, grid: Grid) -> np.ndarray:
    """A channel's whole array in the layout, in memory nothing can write: a
    plane vector stored with two components comes back with three (a copy);
    a stored array as it is.
    """
    return immutable(_three(values, values.ndim > grid.dimension))


def _empty(n: int, vector: bool) -> np.ndarray:
    return np.full((n, 3) if vector else (n,), np.nan)


def read_nearest(
    values: np.ndarray, grid: Grid, positions: Any, *, cells: bool = False
) -> Reading:
    """``values`` (one instant, in the grid's layout) at ``positions``, each
    the value of the sample nearest it (a tie goes to the higher index);
    outside the cells' extents, NaN and outside.
    """
    array = _layout(values, grid)
    points = positions_of(positions)
    found = grid.to_grid(points)
    index = np.floor(found + 0.5).astype(np.int64)
    inside = _inside(grid, found, "nearest")
    vector = array.ndim > grid.dimension
    out = _empty(len(points), vector)
    hit = index[inside]
    out[inside] = _three(array[tuple(hit.T)], vector)
    out.flags.writeable = False
    named: tuple[tuple[tuple[int, ...], ...], ...] = ()
    if cells:
        named = tuple(
            ((tuple(int(i) for i in row),) if ok else ())
            for row, ok in zip(index, inside, strict=True)
        )
    return Reading(out, inside, False, "nearest", named)


def read_linear(
    values: np.ndarray, grid: Grid, positions: Any, *, cells: bool = False
) -> Reading:
    """``values`` (one instant, in the grid's layout) at ``positions``, each
    interpolated linearly along every axis between the samples around it;
    outside the span between the outermost centres, NaN and outside. An
    axis of one sample has values only on that sample's line. The cells a
    position read are those of weight above 0, in order.
    """
    array = _layout(values, grid)
    points = positions_of(positions)
    found = grid.to_grid(points)
    shape = np.array(grid.shape)
    inside = _inside(grid, found, "linear")
    vector = array.ndim > grid.dimension
    out = _empty(len(points), vector)
    named: list[tuple[tuple[int, ...], ...]] = [()] * len(points)
    where = np.flatnonzero(inside)
    if len(where):
        g = found[where]
        low = np.where(shape > 1, np.minimum(np.floor(g), shape - 2), 0).astype(
            np.int64
        )
        part = np.where(shape > 1, g - low, 0.0)
        total = np.zeros((len(where), 3) if vector else (len(where),))
        corners = list(itertools.product((0, 1), repeat=grid.dimension))
        weights = []
        for corner in corners:
            step = np.array(corner)
            weight = np.prod(np.where(step == 1, part, 1.0 - part), axis=1)
            index = np.minimum(low + step, shape - 1)
            sampled = _three(array[tuple(index.T)], vector)
            # A corner of no weight adds nothing: not even a NaN it holds.
            contribution = np.where(
                (weight > 0)[:, np.newaxis] if vector else weight > 0,
                (weight[:, np.newaxis] if vector else weight) * sampled,
                0.0,
            )
            total = total + contribution
            weights.append((index, weight))
        out[where] = total
        if cells:
            for row, position in enumerate(where):
                held = sorted(
                    {
                        tuple(int(i) for i in index[row])
                        for index, weight in weights
                        if weight[row] > 0
                    }
                )
                named[position] = tuple(held)
    out.flags.writeable = False
    return Reading(out, inside, False, "linear", tuple(named) if cells else ())


_READERS = {"nearest": read_nearest, "linear": read_linear}


def _time_outside(n: int, vector: bool, inside: np.ndarray, how: str) -> Reading:
    values = _empty(n, vector)
    values.flags.writeable = False
    return Reading(values, inside, True, how, ())


def _exact_grid(grid: Any, what: str) -> None:
    """Refuse a grid that is not exactly the engine's :class:`Grid`: a
    subclass's methods would run as a frame is drawn or a query answered.
    """
    if type(grid) is Grid:
        return
    if isinstance(grid, Grid):
        raise TypeError(
            f"{what} is laid out on the engine's Grid: {type(grid).__qualname__},"
            f" defined in {type(grid).__module__}, is a class of its own, whose"
            " code would run as the field is read."
        )
    raise TypeError(f"{what} is laid out on a Grid, not {grid!r}.")


def _flat_plane(array: np.ndarray, rank: str, grid: Grid, what: str) -> None:
    """Refuse a plane vector whose stored third component is not 0."""
    flat = rank == "vector" and grid.dimension == 2 and array.shape[-1] == 3
    if flat and np.any(array[..., 2] != 0):
        raise ValueError(
            f"{what} is a vector in the plane: its third component is 0"
            " everywhere (store two components, or a zero third)."
        )


def _space_rule(interpolation: str) -> str:
    if interpolation not in SPACE_RULES:
        raise ValueError(
            f"A grid is read 'nearest' or 'linear', not {interpolation!r}."
        )
    return interpolation


def _plain_text(value: Any) -> Any:
    """``value`` as an exact ``str`` when it is a string (a subclass's
    instance made again as the engine's own); anything else as it is, for
    the check it meets to refuse.
    """
    return str.__str__(value) if isinstance(value, str) else value


def _plainly_named(mapping: Mapping[Any, Any], what: str) -> dict[str, Any]:
    """``mapping`` with each key an exact ``str``; a key that is not a
    string, or two that are one, refused.
    """
    named: dict[str, Any] = {}
    for key, value in mapping.items():
        if not isinstance(key, str):
            raise TypeError(f"{what} is a string, not {key!r}.")
        plain = _plain_text(key)
        if plain in named:
            raise ValueError(f"{what} {plain!r} is given twice.")
        named[plain] = value
    return named


def _plain_time(value: Any, what: str) -> Fraction:
    """``value``, a time or a time step, as an exact ``Fraction`` of exact
    integers, whatever class it came as.
    """
    found = exact_time(value, what)
    return Fraction(int.__index__(found.numerator), int.__index__(found.denominator))


def _text(text: str) -> bytes:
    data = text.encode()
    return len(data).to_bytes(4, "big") + data


@source_class
class ArraySource(GriddedSource):
    """A gridded source holding its arrays (see the module's docs).

    ``channels`` maps a name to an array of shape ``grid.shape`` (a scalar)
    or ``grid.shape + (3,)`` (a vector; in the plane also ``+ (2,)``),
    copied in; with ``step`` given,
    each array has a leading axis of steps, which sit at
    ``start + k * step`` of source time (``start`` 0 by default) and are
    read between by ``between``. With no ``step`` the source has its one
    instant's values at every time. ``units`` names every channel's unit,
    and nothing else (``"1"`` for a dimensionless one: none is assumed);
    ``interpolation`` is how it reads between
    samples in space.
    """

    grid: Grid
    dimension: int
    key: bytes
    interpolation: str
    start: Fraction | None
    step: Fraction | None
    steps: int | None
    between: str
    _arrays: tuple[tuple[str, np.ndarray], ...]
    _specs: tuple[tuple[str, ChannelSpec], ...]

    def __init__(
        self,
        grid: Grid,
        channels: Mapping[str, Any],
        *,
        units: Mapping[str, str],
        interpolation: str = "linear",
        start: float | Fraction | None = None,
        step: float | Fraction | None = None,
        between: str = "linear",
    ) -> None:
        _exact_grid(grid, "An ArraySource")
        if not channels:
            raise ValueError("An ArraySource holds at least one channel.")
        # What it keeps is the engine's own: a str or Fraction of a class of
        # the caller's would keep its class's code, and whatever it carries.
        interpolation = _space_rule(_plain_text(interpolation))
        between = _plain_text(between)
        if between not in TIME_RULES:
            raise ValueError(
                f"Steps are read between by 'previous', 'nearest' or 'linear',"
                f" not {between!r}."
            )
        channels = _plainly_named(channels, "A channel's name")
        units = {
            name: _plain_text(unit)
            for name, unit in _plainly_named(units, "A unit's channel").items()
        }
        missing = sorted(set(channels) - set(units))
        extra = sorted(set(units) - set(channels))
        if missing or extra:
            raise ValueError(
                f"Units name every channel and nothing else: missing {missing},"
                f" not channels {extra}."
            )
        stepped = step is not None
        if not stepped and start is not None:
            raise ValueError("A start is the first step's time: give the step too.")
        step_time = _plain_time(step, "A step") if stepped else None
        if step_time is not None and step_time <= 0:
            raise ValueError(f"A step is above 0, not {step}.")
        start_time = (
            _plain_time(start if start is not None else 0, "A start")
            if stepped
            else None
        )
        arrays = []
        specs = []
        count = None
        for name, given in channels.items():
            array = frozen(given)
            shape = array.shape[1:] if stepped else array.shape
            if stepped:
                if array.ndim < 1 or len(array) < 1:
                    raise ValueError(f"Channel {name!r} holds no step.")
                if count is None:
                    count = len(array)
                elif len(array) != count:
                    raise ValueError(
                        f"Channel {name!r} holds {len(array)} steps, not {count}."
                    )
            rank = check_rank(shape, grid.shape, f"Channel {name!r}")
            _flat_plane(array, rank, grid, f"Channel {name!r}")
            arrays.append((name, array))
            specs.append((name, ChannelSpec(rank, units[name])))
        digest = hashlib.blake2b(digest_size=16)
        digest.update(b"array" + grid._bytes())
        digest.update(_text(interpolation) + _text(between))
        digest.update(_text(f"{start_time}/{step_time}"))
        for (name, array), (_, spec) in zip(arrays, specs, strict=True):
            digest.update(_text(name) + _text(spec.rank) + _text(spec.unit))
            digest.update(_text(f"{array.shape}"))
            digest.update(array.tobytes())
        self._set(
            grid=grid,
            dimension=grid.dimension,
            interpolation=interpolation,
            start=start_time,
            step=step_time,
            steps=count,
            between=between,
            _arrays=tuple(arrays),
            _specs=tuple(specs),
            key=digest.digest(),
        )

    def channels(self) -> Mapping[str, ChannelSpec]:
        return MappingProxyType(dict(self._specs))

    def domain(self) -> Box:
        return self.grid.domain(self.interpolation)

    def span(self, bakes: Bakes | None = None) -> tuple[Fraction, Fraction] | None:
        if self.step is None:
            return None
        assert self.start is not None
        assert self.steps is not None
        return (self.start, self.start + (self.steps - 1) * self.step)

    def time_independent(self, channel: str) -> bool:
        """Whether the grid holds one step of values: none in time, or one."""
        self._channel(channel)
        return self.step is None or self.steps == 1

    def _steps_at(self, time: Fraction) -> list[tuple[int, float]] | None:
        """The steps ``time`` reads and their weights, or ``None`` outside."""
        if self.step is None:
            return [(-1, 1.0)]
        assert self.start is not None
        assert self.steps is not None
        at = (Fraction(time) - self.start) / self.step
        if at < 0 or at > self.steps - 1:
            return None
        low = math.floor(at)
        part = at - low
        if part == 0:
            return [(low, 1.0)]
        if self.between == "previous":
            return [(low, 1.0)]
        if self.between == "nearest":
            return [(low + 1 if part >= Fraction(1, 2) else low, 1.0)]
        return [(low, float(1 - part)), (low + 1, float(part))]

    def _array(self, channel: str, index: int) -> np.ndarray:
        array = dict(self._arrays)[channel]
        return array if index < 0 else array[index]

    def grid_values(
        self, channel: str, time: Fraction, *, bakes: Bakes | None = None
    ) -> np.ndarray:
        self._channel(channel)
        steps = self._steps_at(time)
        if steps is None:
            raise ValueError(f"The time {time} is outside the source's {self.span()}.")
        if len(steps) == 1:
            return _whole(self._array(channel, steps[0][0]), self.grid)
        (low, a), (high, b) = steps
        blended = a * self._array(channel, low) + b * self._array(channel, high)
        blended.flags.writeable = False
        return _whole(blended, self.grid)

    def read(
        self,
        channel: str,
        positions: np.ndarray,
        time: Fraction,
        *,
        bakes: Bakes | None = None,
        cells: bool = False,
    ) -> Reading:
        spec = self._channel(channel)
        reader = _READERS[self.interpolation]
        steps = self._steps_at(time)
        if steps is None:
            points = positions_of(positions)
            inside = self.contains(points)
            return _time_outside(
                len(points), spec.rank == "vector", inside, self.interpolation
            )
        found = [
            (reader(self._array(channel, index), self.grid, positions, cells=cells), w)
            for index, w in steps
        ]
        if len(found) == 1:
            return found[0][0]
        (first, a), (second, b) = found
        values = a * first.values + b * second.values
        values.flags.writeable = False
        return Reading(values, first.inside, False, first.how, first.cells)

    def __repr__(self) -> str:
        names = ", ".join(name for name, _ in self._specs)
        return f"ArraySource({self.grid}, channels {names})"


#: The most a sampled source holds, in bytes: past it, a coarser grid, fewer
#: instants, or an imported simulation's cache.
SAMPLED_CEILING = 64 * 2**20


def sampled(
    func: Callable[..., Any],
    grid: Grid,
    *,
    start: float | Fraction | None = None,
    step: float | Fraction | None = None,
    count: int | None = None,
    channel: str = "value",
    unit: str = "1",
    rank: str = "scalar",
    interpolation: str = "linear",
    between: str = "linear",
) -> ArraySource:
    """A scene's own function as a gridded source: ``func`` is called once
    per sample, now, and never again; the source holds the samples.

    ``func`` takes a sample's position, an array of three coordinates (the
    third 0 on a plane grid), and returns a number, or for a ``"vector"``
    ``rank`` three components (two on a plane grid, or a third that is 0).
    A field that changes in time gives ``step`` and ``count``: ``func`` is
    then called as ``func(position, t)`` at the ``count`` instants
    ``start + k * step`` of source time (``start`` 0 by default; ``t`` a
    float), and between two of them the source reads by ``between``. A
    field with no ``step`` is called with the position alone and has its
    values at every time. ``interpolation`` is how it reads between samples
    in space. The samples are an :class:`ArraySource` of one ``channel`` in
    ``unit``; one whose arrays would pass 64 MiB is refused before any call.

    ``sampled(lambda p, t: math.exp(-t) * math.sin(p[0]), Grid((81, 41),
    (-4, -2), 0.1), step=Fraction(1, 30), count=91)``
    """
    if not callable(func):
        raise TypeError(f"A sampled source samples a function, not {func!r}.")
    _exact_grid(grid, "A sampled source")
    spec = ChannelSpec(rank, unit)
    _space_rule(interpolation)
    if between not in TIME_RULES:
        raise ValueError(
            f"Steps are read between by 'previous', 'nearest' or 'linear',"
            f" not {between!r}."
        )
    if (step is None) != (count is None):
        raise ValueError(
            "A field that changes in time gives its step and its count of"
            " instants together."
        )
    if step is None and start is not None:
        raise ValueError("A start is the first instant's time: give the step too.")
    instants = 1
    first = step_time = Fraction(0)
    if step is not None:
        if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
            raise TypeError(f"A count of instants is a whole number, not {count!r}.")
        instants = int(count)
        if instants < 1:
            raise ValueError(f"A sampled source has at least one instant, not {count}.")
        step_time = exact_time(step, "A step")
        if step_time <= 0:
            raise ValueError(f"A step is above 0, not {step}.")
        first = exact_time(start if start is not None else 0, "A start")
    components = 1
    if spec.rank == "vector":
        components = 2 if grid.dimension == 2 else 3
    size = 8 * instants * math.prod(grid.shape) * components
    if size > SAMPLED_CEILING:
        raise ValueError(
            f"Sampling {_named(func)} on a grid of {grid.shape} at {instants}"
            f" instants holds {_mib(size)} MiB, over the {_mib(SAMPLED_CEILING)} MiB"
            " a sampled source may hold: sample on a coarser grid or at fewer"
            " instants, or bring the values in as a simulation's cache"
            " (CacheSource)."
        )
    values = np.empty((instants, *grid.shape, components))
    for k in range(instants):
        t = None if step is None else float(first + k * step_time)
        for index in np.ndindex(grid.shape):
            position = np.array(grid.from_grid(index))
            value = func(position) if t is None else func(position, t)
            values[(k, *index)] = _sample(func, value, spec.rank, grid, position, t)
    if spec.rank == "scalar":
        values = values[..., 0]
    if step is None:
        values = values[0]
    return ArraySource(
        grid,
        {channel: values},
        units={channel: unit},
        interpolation=interpolation,
        start=start,
        step=step,
        between=between,
    )


def _mib(size: int) -> str:
    """``size`` bytes in MiB, to the 8 bytes a sample is: never rounded onto
    the ceiling.
    """
    return f"{size / 2**20:.6f}".rstrip("0").rstrip(".")


def _named(func: Any) -> str:
    return getattr(func, "__qualname__", None) or repr(func)


def _sample(
    func: Any, value: Any, rank: str, grid: Grid, position: np.ndarray, t: float | None
) -> np.ndarray:
    """``value``, what ``func`` returned at ``position`` and ``t``, as the
    components a sample of ``rank`` keeps; anything else is refused, naming
    where it was returned.
    """
    where = f"at the position {tuple(float(v) for v in position)}"
    if t is not None:
        where += f" and source time {t:g}"
    try:
        raw = np.asarray(value)
    except (TypeError, ValueError) as error:
        raise TypeError(
            f"{_named(func)} returned {value!r} {where}, not a number."
        ) from error
    if raw.dtype.kind == "c":
        raise TypeError(
            f"{_named(func)} returned {value!r} {where}: a complex value, which a"
            " field's channel is not. Sample its real part, its imaginary part or"
            " its modulus, each as a source of its own."
        )
    try:
        found = raw.astype(np.float64)
    except (TypeError, ValueError) as error:
        raise TypeError(
            f"{_named(func)} returned {value!r} {where}, not a number."
        ) from error
    plane = grid.dimension == 2
    if rank == "scalar":
        if found.shape != ():
            raise ValueError(
                f"{_named(func)} returns a number for a scalar channel; {where} it"
                f" returned {value!r}."
            )
        found = found.reshape(1)
    elif found.shape not in (((2,), (3,)) if plane else ((3,),)):
        kept = "two or three components" if plane else "three components"
        raise ValueError(
            f"{_named(func)} returns a vector of {kept}; {where} it returned {value!r}."
        )
    elif plane:
        if len(found) == 3 and found[2] != 0:
            raise ValueError(
                f"{_named(func)} returns a vector in the plane: its third component"
                f" is 0 everywhere, but {where} it returned {value!r}."
            )
        found = found[:2]
    if not np.all(np.isfinite(found)):
        raise ValueError(f"{_named(func)}'s value is not finite {where}: {value!r}.")
    return found


@source_class
class BakeSource(GriddedSource):
    """A gridded source over channels of a bake: ``channels`` maps a name to
    the bake's channel holding its rows, each row in the grid's layout. Its
    steps are the ticks of the bake's stay, read ``"previous"``, and its
    time is scene time. ``units`` gives each channel's unit, and ``ranks``
    which are ``"vector"`` (each is ``"scalar"`` unless it says otherwise);
    a row of another shape is refused when it is read.
    """

    bake: BakeRef
    grid: Grid
    dimension: int
    key: bytes
    interpolation: str
    _names: tuple[tuple[str, str], ...]
    _specs: tuple[tuple[str, ChannelSpec], ...]

    def __init__(
        self,
        bake: BakeRef,
        grid: Grid,
        channels: Mapping[str, str],
        *,
        units: Mapping[str, str],
        interpolation: str = "linear",
        ranks: Mapping[str, str] | None = None,
    ) -> None:
        if not isinstance(bake, BakeRef):
            raise TypeError(f"A BakeSource reads a bake by its BakeRef, not {bake!r}.")
        _exact_grid(grid, "A BakeSource")
        if not channels:
            raise ValueError("A BakeSource reads at least one channel.")
        _space_rule(interpolation)
        ranked = dict(ranks or {})
        for mapping, what in ((units, "Units"), (ranked, "Ranks")):
            extra = sorted(set(mapping) - set(channels))
            if extra:
                raise ValueError(
                    f"{what} are given for channels that are not there: {extra}."
                )
        missing = sorted(set(channels) - set(units))
        if missing:
            raise ValueError(f"Units name every channel: missing {missing}.")
        names = tuple((name, str(baked)) for name, baked in channels.items())
        specs = tuple(
            (name, ChannelSpec(ranked.get(name, "scalar"), units[name]))
            for name, _ in names
        )
        digest = hashlib.blake2b(digest_size=16)
        digest.update(b"bake" + bake.ordinal.to_bytes(8, "big") + grid._bytes())
        digest.update(_text(interpolation))
        for (name, baked), (_, spec) in zip(names, specs, strict=True):
            for part in (name, baked, spec.rank, spec.unit):
                digest.update(_text(part))
        self._set(
            bake=bake,
            grid=grid,
            dimension=grid.dimension,
            interpolation=interpolation,
            _names=names,
            _specs=specs,
            key=digest.digest(),
        )

    def channels(self) -> Mapping[str, ChannelSpec]:
        return MappingProxyType(dict(self._specs))

    def domain(self) -> Box:
        return self.grid.domain(self.interpolation)

    def needs_bakes(self) -> bool:
        return True

    def span(self, bakes: Bakes | None = None) -> tuple[Fraction, Fraction] | None:
        if bakes is None:
            raise ValueError("A bake's source reads its stay from the record's bakes.")
        occurrence = bakes.occurrence(self.bake.ordinal)
        if occurrence is None:
            return None
        return (
            Fraction(occurrence.first_tick, TICK_RATE),
            Fraction(occurrence.last_tick, TICK_RATE),
        )

    def _rows(self, time: Fraction, bakes: Bakes | None) -> Any:
        """The rows ``time`` reads: those of the tick at or before it, within
        the stay's span (a time past the last tick is outside, not the last
        row held).
        """
        if bakes is None:
            raise ValueError("A bake's source is read with the record's bakes.")
        span = self.span(bakes)
        if span is not None and not span[0] <= Fraction(time) <= span[1]:
            return None
        return bakes.row(self.bake.ordinal, math.floor(Fraction(time) * TICK_RATE))

    def _row_array(self, row: Any, channel: str) -> np.ndarray:
        array = row[dict(self._names)[channel]]
        spec = self._channel(channel)
        rank = check_rank(
            array.shape, self.grid.shape, f"The bake's row of {channel!r}"
        )
        if rank != spec.rank:
            raise ValueError(
                f"The bake's row of {channel!r} is a {rank}; the source declares a"
                f" {spec.rank}."
            )
        _flat_plane(array, rank, self.grid, f"The bake's row of {channel!r}")
        return array

    def grid_values(
        self, channel: str, time: Fraction, *, bakes: Bakes | None = None
    ) -> np.ndarray:
        row = self._rows(time, bakes)
        if row is None:
            raise ValueError(f"The bake holds no row at the time {time}.")
        return _whole(self._row_array(row, channel), self.grid)

    def read(
        self,
        channel: str,
        positions: np.ndarray,
        time: Fraction,
        *,
        bakes: Bakes | None = None,
        cells: bool = False,
    ) -> Reading:
        spec = self._channel(channel)
        row = self._rows(time, bakes)
        if row is None:
            points = positions_of(positions)
            inside = self.contains(points)
            return _time_outside(
                len(points), spec.rank == "vector", inside, self.interpolation
            )
        reader = _READERS[self.interpolation]
        return reader(self._row_array(row, channel), self.grid, positions, cells=cells)

    def resolved(self, time: Fraction, bakes: Bakes | None) -> GriddedSource:
        """The rows of the tick ``time`` falls in, as a source that needs no
        bakes: views over a sealed stay's own bytes, which cost no copy. A
        bake a drawing shows is sealed before the drawing enters the scene;
        a stay not yet sealed is refused, its live rows never held.
        """
        if bakes is None:
            raise ValueError("A bake's source is read with the record's bakes.")
        occurrence = bakes.occurrence(self.bake.ordinal)
        if occurrence is None:
            raise ValueError(
                f"The bake {self.bake.ordinal} is not sealed: a bake a drawing shows"
                " is sealed before the drawing enters the scene."
            )
        tick = math.floor(Fraction(time) * TICK_RATE)
        row = self._rows(time, bakes)
        arrays = (
            None
            if row is None
            else tuple((name, self._row_array(row, name)) for name, _ in self._names)
        )
        digest = hashlib.blake2b(digest_size=16)
        digest.update(self.key + tick.to_bytes(8, "big", signed=True))
        if arrays is None:
            digest.update(b"none")
        else:
            # A sealed stay's content is keyed by its digest: the row is the
            # content's row of this tick.
            digest.update(
                occurrence.content + (tick - occurrence.first_tick).to_bytes(8, "big")
            )
        return _BakeTick(self, tick, arrays, digest.digest())

    def __repr__(self) -> str:
        names = ", ".join(name for name, _ in self._names)
        return f"BakeSource(bake {self.bake.ordinal}, {self.grid}, channels {names})"


@source_class
class _BakeTick(GriddedSource):
    """A bake's rows at one tick, as a drawing holds them: read at that
    tick's time and none other.
    """

    _of: BakeSource
    tick: int
    _arrays: tuple[tuple[str, np.ndarray], ...] | None
    grid: Grid
    dimension: int
    interpolation: str
    key: bytes

    def __init__(
        self,
        of: BakeSource,
        tick: int,
        arrays: tuple[tuple[str, np.ndarray], ...] | None,
        key: bytes,
    ) -> None:
        self._set(
            _of=of,
            tick=tick,
            _arrays=arrays,
            grid=of.grid,
            dimension=of.dimension,
            interpolation=of.interpolation,
            key=key,
        )

    def channels(self) -> Mapping[str, ChannelSpec]:
        return self._of.channels()

    def domain(self) -> Box:
        return self._of.domain()

    def span(self, bakes: Bakes | None = None) -> tuple[Fraction, Fraction] | None:
        moment = Fraction(self.tick, TICK_RATE)
        return (moment, moment)

    def _here(self, time: Fraction) -> bool:
        return self._arrays is not None and Fraction(time) == Fraction(
            self.tick, TICK_RATE
        )

    def grid_values(
        self, channel: str, time: Fraction, *, bakes: Bakes | None = None
    ) -> np.ndarray:
        self._channel(channel)
        if not self._here(time):
            raise ValueError(f"These rows are of the tick {self.tick}, not of {time}.")
        assert self._arrays is not None
        return _whole(dict(self._arrays)[channel], self.grid)

    def read(
        self,
        channel: str,
        positions: np.ndarray,
        time: Fraction,
        *,
        bakes: Bakes | None = None,
        cells: bool = False,
    ) -> Reading:
        spec = self._channel(channel)
        if not self._here(time):
            points = positions_of(positions)
            inside = self.contains(points)
            return _time_outside(
                len(points), spec.rank == "vector", inside, self.interpolation
            )
        assert self._arrays is not None
        reader = _READERS[self.interpolation]
        return reader(dict(self._arrays)[channel], self.grid, positions, cells=cells)

    def __repr__(self) -> str:
        return f"{self._of!r} at tick {self.tick}"
