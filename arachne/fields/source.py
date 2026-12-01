"""The field source: the one question every drawing of a field asks.

A **source** answers the value of a named channel at positions and a time,
and how it was read: ``"exact"`` (evaluated from its declaration), or
``"nearest"`` or ``"linear"`` over a grid's samples, naming the cells read
when asked. A drawing samples its source where its geometry needs it, and
the point query of :mod:`arachne.quantities` hands the same question to the
same source, so a check reads the number a picture was drawn from.

A source is a value. It is immutable, compared and hashed by its content
(:attr:`Source.key`, a digest computed when it is made), and holds numbers,
tuples, arrays it owns and other sources, never a function of the scene's:
an array is copied into memory nothing can write (a ``bytes`` buffer, which
NumPy refuses to make writable again), and its grid and domain are the
engine's own types. Only an engine class is a
source: each is registered once with :func:`source_class`, which refuses a
class whose module is not a file of the engine's package, and a drawing
takes a source only if its type is exactly a registered class, so a scene's
subclass, whose methods would run while a frame is drawn or a query is
answered, is refused where the drawing is made, by name.

Positions are rows of three coordinates in the source's own coordinates, in
scene units; a source in the plane (``dimension`` 2) reads the first two and
ignores the third. A vector value always has three components, the third
zero in the plane. Time is the source's own (:mod:`.clock`), an exact
number. Units are strings of the registered set of :mod:`arachne.quantities`;
a source registers the units it declares.
"""

from __future__ import annotations

__all__ = [
    "ChannelSpec",
    "GriddedSource",
    "Reading",
    "Source",
    "source_class",
]

import math
import os
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING, Any, TypeVar, cast

import numpy as np

from .. import quantities

if TYPE_CHECKING:
    from ..lint.raised import RaisedFinding
    from ..quantities import Quantity
    from ..timeline.bake import Bakes
    from .gridded import Grid

#: The engine's package directory: a source class's module is a file in it.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + os.sep

#: The registered source classes.
_SOURCES: set[type] = set()

#: The ranks a channel may have.
RANKS = ("scalar", "vector")

_C = TypeVar("_C", bound=type)


def _engine_class(cls: type, role: str) -> None:
    """Refuse ``cls`` unless its module is a file of the engine's package."""
    module = sys.modules.get(cls.__module__)
    path = getattr(module, "__file__", None)
    if path is None or not os.path.abspath(path).startswith(_ROOT):
        raise ValueError(
            f"A {role} is a class of the engine's own; {cls.__qualname__} is"
            f" defined in {path or cls.__module__}."
        )


def source_class(cls: _C) -> _C:
    """Register ``cls``, an engine class and a :class:`Source`, as a source a
    drawing may hold; returns it, so it decorates the class. A class whose
    module is not a file of the engine's package is refused.
    """
    if not (isinstance(cls, type) and issubclass(cls, Source)):
        raise TypeError(f"A source class derives from Source, not {cls!r}.")
    _engine_class(cls, "source")
    _SOURCES.add(cls)
    return cls


def checked_source(source: Any, what: str = "A field drawing") -> Source:
    """``source``, whose type is exactly a registered source class; anything
    else (a scene's subclass of one included) is refused, by name.
    """
    kind = type(source)
    if kind not in _SOURCES:
        if isinstance(source, Source):
            raise TypeError(
                f"{what} takes the engine's sources only: {kind.__qualname__},"
                f" defined in {kind.__module__}, is a class of its own, whose code"
                " would run as a frame is drawn. Declare the field with the"
                " engine's sources (Formula, ArraySource, BakeSource)."
            )
        raise TypeError(f"{what} takes a source (a Formula, a grid), not {source!r}.")
    return cast("Source", source)


@dataclass(frozen=True)
class ChannelSpec:
    """A channel's rank (``"scalar"`` or ``"vector"``) and unit."""

    rank: str
    unit: str

    def __post_init__(self) -> None:
        if self.rank not in RANKS:
            raise ValueError(f"A channel is 'scalar' or 'vector', not {self.rank!r}.")
        quantities.register_unit(self.unit)


@dataclass(frozen=True, eq=False)
class Reading:
    """A source's answer for ``n`` positions at one time.

    ``values`` is ``(n,)`` for a scalar channel and ``(n, 3)`` for a vector
    one, NaN where a position is outside; ``inside`` says, per position,
    whether it is inside the source's domain; ``time_outside`` whether the
    time is outside the source's range, for the whole read (every value is
    then NaN); ``how`` is ``"exact"``, ``"nearest"`` or ``"linear"``; and
    ``cells``, filled only when asked, is per position the grid cells read
    (none for a position outside, and none for an exact read).
    """

    values: np.ndarray
    inside: np.ndarray
    time_outside: bool
    how: str
    cells: tuple[tuple[tuple[int, ...], ...], ...] = ()


class Source:
    """A field source (see the module's docs). Abstract: every source is an
    immutable value of a registered class (:func:`source_class`).

    A subclass sets :attr:`dimension` and its :attr:`key` (a digest of its
    content) with :meth:`_set` when it is made, and answers the methods
    below.
    """

    __slots__ = ()

    #: 2 for a source in the plane, 3 for one in space.
    dimension: int
    #: The digest of the source's content: two sources with one key are one.
    key: bytes

    def channels(self) -> Mapping[str, ChannelSpec]:
        """Each channel, by name."""
        raise NotImplementedError

    def domain(self) -> Box | None:
        """Where the source has values, or ``None`` for all of space."""
        raise NotImplementedError

    def span(self, bakes: Bakes | None = None) -> tuple[Fraction, Fraction] | None:
        """The first and last source time it has values at, or ``None`` for
        all time (or, for a source that reads a bake, a stay not yet sealed).
        """
        raise NotImplementedError

    def contains(self, positions: Any) -> np.ndarray:
        """Per position (rows of 2 or 3 coordinates), whether a read there
        has a value: the domain's rule, the very one :meth:`read` applies.
        """
        points = positions_of(positions)
        domain = self.domain()
        if domain is None:
            return np.ones(len(points), dtype=bool)
        return domain.contains(points)

    def shortest_length(self, channel: str) -> float | None:
        """The shortest length the source declares for ``channel`` (a wave's
        wavelength, an envelope's width), or ``None`` when it declares none.
        """
        return None

    def time_independent(self, channel: str) -> bool:
        """Whether ``channel``'s values are the same at every source time
        the source has values at: what lets a drawing derive its geometry
        once rather than at every tick its clock moves. ``False`` unless the
        source can say so.
        """
        return False

    def shortest_period(self, channel: str) -> float | None:
        """The shortest period, in source seconds, the source declares for
        ``channel`` (a wave's), or ``None`` when it declares none.
        """
        return None

    def plain_waves(self, channel: str) -> tuple[tuple[float, float], ...] | None:
        """The amplitude and wavelength of each plain wave (travelling or
        standing) of which ``channel`` is a sum, constant terms allowed, or
        ``None`` when it is anything else: what a drawing that joins its
        samples by straight lines states its bound by.
        """
        return None

    # What a drawing of it reports and refuses: the two hooks a drawing
    # calls, and the only questions it asks of a source's kind.

    def summaries(self, time: Fraction, channel: str) -> tuple[Quantity, ...]:
        """The quantities a drawing showing ``channel`` at source time
        ``time`` reports for the source, besides its own: none, unless the
        source declares some (a formula's waves, a cache's own time).
        """
        return ()

    def span_finding(
        self,
        time: Fraction,
        *,
        t: Fraction | None,
        subject: Any,
        bakes: Bakes | None = None,
    ) -> RaisedFinding | None:
        """The finding that refuses the drawing ``subject``, which would show
        the source at source time ``time`` at the scene time ``t`` (``None``
        outside a scene): ``None`` when the source has values then; else
        ``field.outside``, unless the source refuses in its own words.
        """
        span = self.span(bakes)
        if span is None or span[0] <= time <= span[1]:
            return None
        from ..lint.raised import RaisedFinding
        from ..timeline.origins import origin_of

        at = "" if t is None else f" at the scene's {float(t):g} s"
        return RaisedFinding(
            "field.outside",
            f"a {type(subject).__name__} would show its source at source time"
            f" {float(time):g} s{at}, outside the source's time, from"
            f" {float(span[0]):g} s to {float(span[1]):g} s (a source brought in"
            " later takes start=, the scene time at which its time is 0)",
            detail={
                "subject": origin_of(subject).id,
                "why": "time",
                "t": None if t is None else float(t),
                "source_time": float(time),
                "span": [float(span[0]), float(span[1])],
            },
        )

    def needs_bakes(self) -> bool:
        """Whether reading it needs the record's bakes."""
        return False

    def resolved(self, time: Fraction, bakes: Bakes | None) -> Source:
        """A source that reads as this one at ``time`` and needs no bakes:
        this one, for a source that never needs them.
        """
        return self

    def read(
        self,
        channel: str,
        positions: np.ndarray,
        time: Fraction,
        *,
        bakes: Bakes | None = None,
        cells: bool = False,
    ) -> Reading:
        """``channel`` at ``positions`` (``(n, 3)``) and ``time``."""
        raise NotImplementedError

    # Values compare and hash by content.

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Source):
            return NotImplemented
        return type(self) is type(other) and self.key == other.key

    def __hash__(self) -> int:
        return hash((type(self).__qualname__, self.key))

    def __copy__(self) -> Source:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> Source:
        return self

    def __reduce__(self) -> tuple[Any, ...]:
        # Made again with its fields as they are, its arrays read-only again.
        return (_rebuild, (type(self), dict(vars(self))))

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"A {type(self).__name__} is immutable.")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"A {type(self).__name__} is immutable.")

    def _set(self, **fields: Any) -> None:
        """Set the source's fields as it is made."""
        for name, value in fields.items():
            object.__setattr__(self, name, value)

    def _channel(self, channel: str) -> ChannelSpec:
        """``channel``'s spec; an unknown one is a ``KeyError`` naming those
        the source has.
        """
        found = self.channels().get(channel)
        if found is None:
            raise KeyError(
                f"The source has no channel {channel!r}; its channels are"
                f" {', '.join(map(repr, self.channels())) or 'none'}."
            )
        return found


def _read_only(value: Any) -> Any:
    """``value`` with every array it holds (in tuples too) put in memory
    nothing can write.
    """
    if isinstance(value, np.ndarray):
        return immutable(value)
    if isinstance(value, tuple):
        return tuple(_read_only(item) for item in value)
    return value


def _rebuild(cls: type[Source], state: Mapping[str, Any]) -> Source:
    made = object.__new__(cls)
    for name, value in state.items():
        object.__setattr__(made, name, _read_only(value))
    return made


class GriddedSource(Source):
    """A source whose values sit on a :class:`~.gridded.Grid` (in the layout
    :mod:`.gridded` states), stepped in time or not. Besides positions, it
    hands over one channel's whole array at one time.
    """

    __slots__ = ()

    grid: Grid
    #: ``"nearest"`` or ``"linear"``: how it reads between samples.
    interpolation: str

    def contains(self, positions: Any) -> np.ndarray:
        return self.grid.contains(positions, self.interpolation)

    def grid_values(
        self, channel: str, time: Fraction, *, bakes: Bakes | None = None
    ) -> np.ndarray:
        """``channel``'s whole array at ``time``, read-only, in the grid's
        layout; a time outside the source's range is a ``ValueError``.
        """
        raise NotImplementedError


@dataclass(frozen=True)
class Box:
    """A box in a source's coordinates: per axis, its least and greatest
    coordinate, the least included and the greatest too unless that axis is
    ``open_high`` (a grid read ``"nearest"``, whose upper edge reads the
    cell past the last). ``open_high`` is given for every axis at once, or
    one flag per axis, and kept as one per axis.
    """

    low: tuple[float, ...]
    high: tuple[float, ...]
    open_high: bool | tuple[bool, ...] = False

    def __post_init__(self) -> None:
        low = tuple(float(v) for v in self.low)
        high = tuple(float(v) for v in self.high)
        if len(low) != len(high) or len(low) not in (2, 3):
            raise ValueError("A box has two or three axes, a low and a high each.")
        if not all(a <= b for a, b in zip(low, high, strict=True)):
            raise ValueError(
                f"A box runs from low to high on each axis: {low}, {high}."
            )
        flags = self.open_high
        if isinstance(flags, (bool, np.bool_)):
            flags = (bool(flags),) * len(low)
        flags = tuple(bool(flag) for flag in flags)
        if len(flags) != len(low):
            raise ValueError(f"A box's open_high has one flag per axis: {flags}.")
        object.__setattr__(self, "low", low)
        object.__setattr__(self, "high", high)
        object.__setattr__(self, "open_high", flags)

    @property
    def open_faces(self) -> tuple[bool, ...]:
        """Per axis, whether its greatest coordinate is left out."""
        return cast("tuple[bool, ...]", self.open_high)

    @classmethod
    def of(cls, ranges: Any) -> Box:
        """A box from ``ranges``: a :class:`Box` (a subclass's made again as
        the engine's own), or one ``(low, high)`` per axis.
        """
        if type(ranges) is Box:
            return ranges
        if isinstance(ranges, Box):
            return Box(tuple(ranges.low), tuple(ranges.high), ranges.open_faces)
        pairs = [tuple(pair) for pair in ranges]
        if any(len(pair) != 2 for pair in pairs):
            raise ValueError(f"A domain is one (low, high) per axis, not {ranges!r}.")
        return Box(tuple(p[0] for p in pairs), tuple(p[1] for p in pairs))

    def contains(self, positions: np.ndarray) -> np.ndarray:
        """Per row of ``positions``, whether it lies in the box (the axes the
        box has; a plane's box reads none past the second).
        """
        axes = len(self.low)
        points = np.asarray(positions, dtype=float)[:, :axes]
        low, high = np.array(self.low), np.array(self.high)
        below = np.where(np.array(self.open_faces), points < high, points <= high)
        return np.all((points >= low) & below, axis=1)


def positions_of(positions: Any) -> np.ndarray:
    """``positions`` as ``(n, 3)`` floats: rows of two coordinates gain a zero."""
    array = np.atleast_2d(np.asarray(positions, dtype=float))
    if array.ndim != 2 or array.shape[1] not in (2, 3):
        raise ValueError(
            f"Positions are rows of 2 or 3 coordinates, not of shape {array.shape}."
        )
    if array.shape[1] == 2:
        array = np.column_stack([array, np.zeros(len(array))])
    return array


def exact_time(value: Any, what: str) -> Fraction:
    """``value``, a time or a time step, exactly."""
    from ..timeline.clock import exact

    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        if not isinstance(value, np.number):
            raise TypeError(f"{what} is a number, not {value!r}.")
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{what} is finite, not {value!r}.")
    return exact(value)


def units_of(names: Iterable[str], units: Mapping[str, str] | None) -> dict[str, str]:
    """Each of ``names``' unit from ``units`` (``"1"`` where it names none);
    a unit for a channel that is not there is refused.
    """
    names = list(names)
    given = dict(units or {})
    unknown = sorted(set(given) - set(names))
    if unknown:
        raise ValueError(f"Units are given for channels that are not there: {unknown}.")
    return {name: given.get(name, "1") for name in names}


def frozen(values: Any) -> np.ndarray:
    """A float64 copy of ``values`` that nothing can write."""
    return immutable(np.asarray(values, dtype=np.float64))


def immutable(array: np.ndarray) -> np.ndarray:
    """``array`` in memory nothing can write: as it is when it already views
    a ``bytes`` buffer, else copied into one. NumPy refuses to make such an
    array writable again, through it or through its base, so no holder of
    one can change a source's values.
    """
    base: Any = array
    while isinstance(base, np.ndarray):
        if base.flags.writeable:
            break
        base = base.base
    else:
        if isinstance(base, bytes):
            return array
    data = np.ascontiguousarray(array)
    return np.frombuffer(data.tobytes(), dtype=data.dtype).reshape(data.shape)


def plain_value(value: np.ndarray) -> float | tuple[float, ...]:
    """One position's value: a number, or a vector's three numbers."""
    if np.ndim(value) == 0:
        return float(value)
    return tuple(float(v) for v in np.ravel(value))


def check_rank(found: Sequence[int], grid_shape: tuple[int, ...], what: str) -> str:
    """The rank of an array of shape ``found`` laid out on a grid of
    ``grid_shape``: its shape for a scalar, with three trailing components
    for a vector; on a plane grid a vector may be stored with two, its
    third component 0, which a read supplies.
    """
    found = tuple(found)
    if found == grid_shape:
        return "scalar"
    if found == (*grid_shape, 3) or (
        len(grid_shape) == 2 and found == (*grid_shape, 2)
    ):
        return "vector"
    flat = f" (or {(*grid_shape, 2)})" if len(grid_shape) == 2 else ""
    raise ValueError(
        f"{what} has shape {found}; on a grid of {grid_shape} a scalar channel"
        f" has shape {grid_shape} and a vector one {(*grid_shape, 3)}{flat}."
    )
