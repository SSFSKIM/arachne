"""Bakes: what a simulation computed, kept in the record by 60 Hz tick.

One container serves every simulation. It has two parts.

A :class:`BakeContent` is immutable and holds nothing of a scene: no mobject,
no stable id, no instant. It is the identity of what computed it
(:class:`BakeIdentity`), its row count, its **channels** (per row, an array
of one shape, one type and one unit) and its **event tables** (rows of
unsigned integers, the first column a row index). It is keyed by the
BLAKE2b-128 digest of its canonical bytes (:meth:`BakeContent.canonical_bytes`),
so two equal contents are one, wherever and whenever they were computed.

An :class:`Occurrence` is a record's use of one content: one uninterrupted
stay of what made it in the scene, from its first tick to its last (row
``i`` is tick ``first_tick + i``, shown at every instant of
``[(first_tick + i)/60, (first_tick + i + 1)/60)``), which mobject each row
of a channel's first axis is about (a channel may be about none), what was
found, and the digest of the declaration it was computed from. Occurrences
are numbered by the order their stays began in the execution.

:class:`Bakes` is the record's (``Record.bakes``): its contents by key and
its occurrences by ordinal. A producer reserves an ordinal as a stay begins
(:meth:`Bakes.begin`), holding whatever computes it until the stay is sealed
(:meth:`Bakes.seal`), when it is dropped. A read by tick (:meth:`Bakes.row`)
or by instant (:meth:`Bakes.at`, the last tick at or before it) answers a
sealed occurrence's row, or ``None`` outside its stay.

What computes a stay may also answer for it before it is sealed: its
``row(tick)``, when it has one, answers :meth:`Bakes.row` for the rows it has
computed (a lint's forward run reads them while the script runs), its
``events(name)`` answers :meth:`Bakes.events` for them alike, and its
``settle()``, when it has one, is called before every read of the bakes, so
a stay still open when the script has ended seals itself then. What a
producer keeps from one stay to the next (:attr:`Bakes.held`) is owned by
the record the same way, and settled after the stays.
"""

from __future__ import annotations

__all__ = [
    "LAYOUT_VERSION",
    "BakeContent",
    "BakeFinding",
    "BakeIdentity",
    "BakeRef",
    "Bakes",
    "Binding",
    "Channel",
    "EventTable",
    "Occurrence",
    "Row",
    "bakes_of",
]

import hashlib
import math
import operator
import struct
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from .clock import TICK_RATE

if TYPE_CHECKING:
    from .record import Record

#: The version of the canonical bytes' layout.
LAYOUT_VERSION = 1
#: Each channel type and its code in the canonical bytes.
DTYPES: Mapping[str, tuple[int, np.dtype]] = MappingProxyType(
    {
        "f32": (1, np.dtype("<f4")),
        "f64": (2, np.dtype("<f8")),
        "i32": (3, np.dtype("<i4")),
        "u32": (4, np.dtype("<u4")),
    }
)
#: The one quiet NaN each float type stores a non-finite value as.
_NAN_BITS = {
    "f32": (np.dtype("<u4"), 0x7FC00000),
    "f64": (np.dtype("<u8"), 0x7FF8000000000000),
}
#: How many values :meth:`Channel.adopt` checks at once (4 MiB of ``f32``).
_ADOPT_PIECE = 2**20


class _Frozen:
    """An object no attribute of which is set or deleted once made."""

    __slots__ = ()

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"A {type(self).__name__} is immutable.")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"A {type(self).__name__} is immutable.")


def _view(data: bytes, dtype: np.dtype, shape: tuple[int, ...]) -> np.ndarray:
    """An array over ``data``, which it does not own: neither writable nor
    able to be made so, a new view (whose shape is its own) at each read.
    """
    return np.frombuffer(data, dtype=dtype).reshape(shape)


@dataclass(frozen=True, slots=True)
class BakeIdentity:
    """What computed a content: the producer and its version, the solver and
    its version, the integrator, the build (toolchain, target and target
    features) and the features that change numbers, in any order (the
    canonical bytes sort them).
    """

    producer: str
    producer_version: str
    solver: str
    solver_version: str
    integrator: str
    build: str
    features: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.features, str):
            raise TypeError("A bake identity's features are a tuple of strings.")
        object.__setattr__(self, "features", tuple(self.features))
        fields: tuple[object, ...] = (self.producer, self.producer_version)
        fields += (self.solver, self.solver_version, self.integrator, self.build)
        if not all(isinstance(text, str) for text in fields):
            raise TypeError("A bake identity's fields are strings.")
        for feature in self.features:
            if not isinstance(feature, str) or not feature or "," in feature:
                # The canonical bytes join the features with commas.
                raise ValueError(
                    f"A feature is a non-empty string without a comma, not {feature!r}."
                )

    def strings(self) -> tuple[str, ...]:
        """The seven strings of the canonical bytes, in order."""
        return (
            self.producer,
            self.producer_version,
            self.solver,
            self.solver_version,
            self.integrator,
            self.build,
            ",".join(sorted(self.features)),
        )


class Channel(_Frozen):
    """Per row, an array of one shape: ``values`` is ``[rows, *shape]`` of
    the type ``dtype`` (one of :data:`DTYPES`), little-endian, every
    non-finite value the type's one quiet NaN. The values are kept as bytes:
    what :attr:`values` hands out is a read-only view over them.
    """

    __slots__ = ("_data", "_shape", "dtype", "unit")

    dtype: str
    unit: str
    _data: bytes
    _shape: tuple[int, ...]

    def __init__(self, dtype: str, unit: str, values: Any) -> None:
        if dtype not in DTYPES:
            raise ValueError(f"A channel's type is one of {', '.join(DTYPES)}.")
        if not isinstance(unit, str):
            raise TypeError("A channel's unit is a string.")
        stored = np.array(values, dtype=DTYPES[dtype][1], order="C")
        if stored.ndim < 1:
            raise ValueError("A channel's values have a row axis first.")
        if dtype in _NAN_BITS:
            bits, nan = _NAN_BITS[dtype]
            stored.view(bits)[~np.isfinite(stored)] = nan
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "unit", unit)
        object.__setattr__(self, "_data", stored.tobytes())
        object.__setattr__(self, "_shape", tuple(int(n) for n in stored.shape))

    @classmethod
    def adopt(
        cls, dtype: str, unit: str, data: bytes, shape: tuple[int, ...]
    ) -> Channel:
        """A channel that keeps ``data`` itself as its values, with no copy:
        for a producer that writes its rows in place into a ``bytes`` object
        of their final size, a bake too large to hold twice.

        ``shape`` is ``(rows, *row_shape)``. ``data`` is exactly that many
        values of ``dtype``, little-endian, every non-finite value already
        the type's one quiet NaN. That is checked in pieces, so that the
        check holds no second copy, and data that is not so is refused, never
        rewritten. Only ``f32`` is adopted for now. In every other way the
        channel is the one :class:`Channel` makes of the same values.
        """
        if dtype != "f32":
            raise ValueError(f"A channel adopts f32 values only, not {dtype!r}.")
        if not isinstance(unit, str):
            raise TypeError("A channel's unit is a string.")
        if type(data) is not bytes:
            # What could change would change under the content's key.
            raise TypeError(
                f"A channel adopts a bytes object, not a {type(data).__name__}."
            )
        try:
            kept = tuple(operator.index(n) for n in shape)
        except TypeError:
            raise TypeError(
                f"A channel's shape is a tuple of integers, not {shape!r}."
            ) from None
        if not kept:
            raise ValueError("A channel's values have a row axis first.")
        if min(kept) < 0:
            raise ValueError(f"A channel's shape has no negative length: {kept}.")
        stored = DTYPES[dtype][1]
        size = math.prod(kept) * stored.itemsize
        if len(data) != size:
            raise ValueError(
                f"{dtype} values of shape {kept} are {size} bytes; "
                f"these are {len(data)} bytes."
            )
        values = np.frombuffer(data, dtype=stored)
        try:
            # The view :attr:`values` will make; some shapes no array can take.
            values.reshape(kept)
        except ValueError as error:
            raise ValueError(
                f"A channel's shape {kept} is not an array's: {error}"
            ) from None
        bits, nan = _NAN_BITS[dtype]
        words = np.frombuffer(data, dtype=bits)
        for start in range(0, values.size, _ADOPT_PIECE):
            end = start + _ADOPT_PIECE
            odd = np.isfinite(values[start:end])
            np.logical_not(odd, out=odd)
            odd &= words[start:end] != nan
            if odd.any():
                index = start + int(odd.argmax())
                raise ValueError(
                    f"Value {index} is non-finite and not the one quiet NaN "
                    f"(0x{int(words[index]):0{2 * stored.itemsize}X}); "
                    "a channel adopts canonical values only."
                )
        channel = cls.__new__(cls)
        setting = object.__setattr__
        setting(channel, "dtype", dtype)
        setting(channel, "unit", unit)
        setting(channel, "_data", data)
        setting(channel, "_shape", kept)
        return channel

    @property
    def values(self) -> np.ndarray:
        """``[rows, *shape]``, read-only."""
        return _view(self._data, DTYPES[self.dtype][1], self._shape)

    @property
    def shape(self) -> tuple[int, ...]:
        """The shape of one row."""
        return self._shape[1:]

    @property
    def rows(self) -> int:
        return self._shape[0]

    def __reduce__(self) -> tuple[Any, ...]:
        return (Channel, (self.dtype, self.unit, self.values))

    def __repr__(self) -> str:
        return f"Channel({self.dtype}, {self.unit!r}, rows of {self.shape})"


class EventTable(_Frozen):
    """Rows of ``columns`` unsigned 32-bit integers, the first a row index,
    sorted lexicographically; kept as bytes, handed out read-only.
    """

    __slots__ = ("_data", "_shape")

    _data: bytes
    _shape: tuple[int, ...]

    def __init__(self, rows: Any) -> None:
        given = np.asarray(rows)
        if given.ndim != 2 or given.shape[1] < 1:
            raise ValueError("An event table is rows of one or more columns.")
        if given.dtype.kind not in "iuf":
            raise ValueError("An event table holds unsigned 32-bit integers.")
        if given.dtype.kind == "f":
            # float64 holds every float32 and every integer up to 2**32
            # exactly, so the bounds compare exactly.
            given = given.astype(np.float64)
            if not (np.all(np.isfinite(given)) and np.all(given == np.floor(given))):
                raise ValueError("An event table holds unsigned 32-bit integers.")
            low, high = float(given.min(initial=0)), float(given.max(initial=0))
        else:
            low, high = int(given.min(initial=0)), int(given.max(initial=0))
        if low < 0 or high > 0xFFFFFFFF:
            raise ValueError("An event table holds unsigned 32-bit integers.")
        stored = np.array(given, dtype="<u4", order="C")
        if len(stored):
            stored = np.ascontiguousarray(stored[np.lexsort(stored.T[::-1])])
        object.__setattr__(self, "_data", stored.tobytes())
        object.__setattr__(self, "_shape", tuple(int(n) for n in stored.shape))

    @property
    def rows(self) -> np.ndarray:
        """``[n, columns]``, read-only."""
        return _view(self._data, np.dtype("<u4"), self._shape)

    @property
    def columns(self) -> int:
        return self._shape[1]

    def __len__(self) -> int:
        return self._shape[0]

    def __reduce__(self) -> tuple[Any, ...]:
        return (EventTable, (self.rows,))


class BakeContent(_Frozen):
    """One simulation's result, immutable, keyed by the digest of its
    canonical bytes; holding nothing of a scene.
    """

    identity: BakeIdentity
    ticks: int
    key: bytes
    _channels: dict[str, Channel]
    _events: dict[str, EventTable]

    __slots__ = ("_channels", "_events", "identity", "key", "ticks")

    def __init__(
        self,
        identity: BakeIdentity,
        ticks: int,
        channels: Mapping[str, Channel],
        events: Mapping[str, EventTable] | None = None,
    ) -> None:
        if not isinstance(ticks, int) or ticks < 1:
            raise ValueError("A content holds one row or more.")
        tables = dict(events or {})
        if not isinstance(identity, BakeIdentity):
            raise TypeError("A content's identity is a BakeIdentity.")
        for name, channel in channels.items():
            if not isinstance(channel, Channel):
                raise TypeError(f"Channel {name!r} is no Channel.")
            if channel.rows != ticks:
                raise ValueError(
                    f"Channel {name!r} holds {channel.rows} rows, not {ticks}."
                )
        for name, table in tables.items():
            if not isinstance(table, EventTable):
                raise TypeError(f"Event table {name!r} is no EventTable.")
            if len(table) and int(table.rows[:, 0].max()) >= ticks:
                raise ValueError(f"Event table {name!r} names a row past the last.")
        setting = object.__setattr__
        setting(self, "identity", identity)
        setting(self, "ticks", ticks)
        # Plain dicts behind read-only views, so that a record holding it pickles.
        setting(
            self,
            "_channels",
            {name: channels[name] for name in sorted(channels, key=str.encode)},
        )
        setting(
            self,
            "_events",
            {name: tables[name] for name in sorted(tables, key=str.encode)},
        )
        digest = hashlib.blake2b(digest_size=16)
        for chunk in self._chunks():
            digest.update(chunk)
        setting(self, "key", digest.digest())

    @property
    def channels(self) -> Mapping[str, Channel]:
        """Each channel, in bytewise order of name."""
        return MappingProxyType(self._channels)

    @property
    def events(self) -> Mapping[str, EventTable]:
        """Each event table, in bytewise order of name."""
        return MappingProxyType(self._events)

    def canonical_bytes(self) -> bytes:
        """The content's canonical bytes, integers little-endian: ``ARBK``; the
        layout version; the identity's seven strings; the row count; the
        channels in bytewise order of name (name, type code, rank and each
        dimension of a row, unit, values in row-major order with the row axis
        first); the event tables in bytewise order of name (name, column
        count, row count, rows). A string is its UTF-8 length and bytes.
        """
        return b"".join(self._chunks())

    def _chunks(self) -> Iterator[bytes]:
        yield b"ARBK" + _u32(LAYOUT_VERSION)
        for text in self.identity.strings():
            yield _text(text)
        yield _u32(self.ticks) + _u32(len(self.channels))
        for name, channel in self.channels.items():
            shape = channel.shape
            yield (
                _text(name)
                + struct.pack("<BB", DTYPES[channel.dtype][0], len(shape))
                + b"".join(_u32(dim) for dim in shape)
                + _text(channel.unit)
            )
            yield channel._data
        yield _u32(len(self.events))
        for name, table in self.events.items():
            yield _text(name) + struct.pack("<B", table.columns) + _u32(len(table))
            yield table._data

    def __reduce__(self) -> tuple[Any, ...]:
        # Made again, so that the key is computed again from what is loaded.
        return (BakeContent, (self.identity, self.ticks, self._channels, self._events))

    def __repr__(self) -> str:
        return f"BakeContent({self.key.hex()}, ticks={self.ticks})"


def _u32(value: int) -> bytes:
    return struct.pack("<I", value)


def _text(text: str) -> bytes:
    data = text.encode()
    return _u32(len(data)) + data


@dataclass(frozen=True, slots=True)
class BakeRef:
    """What a mobject holds of a stay: its occurrence's ordinal."""

    ordinal: int


@dataclass(frozen=True, slots=True)
class Binding:
    """Which mobject (by stable id) a channel's row (``index`` on its first
    axis), or the whole channel (``index`` ``None``), is about.
    """

    id: str
    channel: str
    index: int | None = None


@dataclass(frozen=True)
class BakeFinding:
    """What was found at a row of a stay: a lint code, the row, the mobjects
    it is about by stable id, and the code's detail fields.
    """

    code: str
    row: int
    ids: tuple[str, ...] = ()
    detail: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "ids", tuple(self.ids))
        object.__setattr__(self, "detail", MappingProxyType(dict(self.detail)))

    def __reduce__(self) -> tuple[Any, ...]:
        return (BakeFinding, (self.code, self.row, self.ids, dict(self.detail)))


@dataclass(frozen=True)
class Occurrence:
    """A record's use of one content: the stay from ``first_tick`` to
    ``last_tick`` (row ``i`` is tick ``first_tick + i``), whether its world
    ran no scene code as it stepped (``closed``), the digest of the
    declaration it was computed from, its bindings and its findings.
    """

    ordinal: int
    content: bytes
    first_tick: int
    last_tick: int
    closed: bool
    declaration: bytes
    bindings: tuple[Binding, ...] = ()
    findings: tuple[BakeFinding, ...] = ()

    def index(self, tick: int) -> int | None:
        """The row of ``tick``, or ``None`` outside the stay."""
        if self.first_tick <= tick <= self.last_tick:
            return tick - self.first_tick
        return None


@dataclass(frozen=True)
class Row:
    """One row of an occurrence: its index in the stay, its tick, and each
    channel's array there, read-only.
    """

    index: int
    tick: int
    values: Mapping[str, np.ndarray]

    def __getitem__(self, channel: str) -> np.ndarray:
        return self.values[channel]


class Bakes:
    """A record's bakes: contents by key, occurrences by ordinal."""

    def __init__(self) -> None:
        self._contents: dict[bytes, BakeContent] = {}
        self._occurrences: dict[int, Occurrence] = {}
        #: What computes each stay not yet sealed, by ordinal.
        self._live: dict[int, Any] = {}
        self._next = 0
        #: What a producer keeps through the run for an object of the scene
        #: from one stay to its next (a solver's world), by that object; each
        #: value's ``settle()``, when it has one, is called after the open
        #: stays' on every read, and lets go of what the run no longer needs.
        self.held: dict[Any, Any] = {}

    def _settle(self) -> None:
        """Let each open stay seal itself if what computes it is done."""
        for live in (*self._live.values(), *self.held.values()):
            settle = getattr(live, "settle", None)
            if settle is not None:
                settle()

    @property
    def contents(self) -> Mapping[bytes, BakeContent]:
        """Every content an occurrence uses, by key."""
        self._settle()
        return MappingProxyType(self._contents)

    @property
    def occurrences(self) -> tuple[Occurrence, ...]:
        """The sealed occurrences, by ordinal."""
        self._settle()
        return tuple(self._occurrences[n] for n in sorted(self._occurrences))

    def begin(self, live: Any = None) -> int:
        """Reserve the next ordinal for a stay that begins now, holding
        ``live`` (what computes it) until it is sealed.
        """
        ordinal = self._next
        self._next += 1
        self._live[ordinal] = live
        return ordinal

    def live(self, ordinal: int) -> Any:
        """What computes the stay ``ordinal`` while it is not sealed."""
        return self._live[ordinal]

    def seal(
        self,
        ordinal: int,
        content: BakeContent,
        *,
        first_tick: int,
        closed: bool,
        declaration: bytes,
        bindings: tuple[Binding, ...] = (),
        findings: tuple[BakeFinding, ...] = (),
    ) -> Occurrence:
        """Fix the stay ``ordinal`` as ``content`` from ``first_tick``, and
        drop what computed it. A content equal to one held is that one.
        """
        if ordinal not in self._live:
            raise KeyError(f"No stay {ordinal} is open.")
        if not isinstance(first_tick, int) or first_tick < 0:
            raise ValueError("A stay's first tick is a tick of the scene: 0 or more.")
        for binding in bindings:
            channel = content.channels.get(binding.channel)
            if channel is None:
                raise ValueError(f"A binding names no channel {binding.channel!r}.")
            rows = channel.shape[0] if channel.shape else 0
            if binding.index is not None and not 0 <= binding.index < rows:
                raise ValueError(f"A binding's index is past {binding.channel!r}.")
        for finding in findings:
            if not 0 <= finding.row < content.ticks:
                raise ValueError(f"A finding's row {finding.row} is outside the stay.")
        content = self._contents.setdefault(content.key, content)
        occurrence = Occurrence(
            ordinal,
            content.key,
            first_tick,
            first_tick + content.ticks - 1,
            closed,
            declaration,
            tuple(bindings),
            tuple(findings),
        )
        del self._live[ordinal]
        self._occurrences[ordinal] = occurrence
        return occurrence

    def occurrence(self, ordinal: int) -> Occurrence | None:
        """The sealed occurrence ``ordinal``, or ``None``."""
        self._settle()
        return self._occurrences.get(ordinal)

    def content_of(self, ordinal: int) -> BakeContent | None:
        """The content of the sealed occurrence ``ordinal``, or ``None``."""
        self._settle()
        occurrence = self._occurrences.get(ordinal)
        return None if occurrence is None else self._contents[occurrence.content]

    def row(self, ordinal: int, tick: int) -> Row | None:
        """The occurrence ``ordinal``'s row at ``tick``, or ``None`` outside
        its stay; for a stay not sealed, the row what computes it answers
        (``None`` when it answers none).
        """
        self._settle()
        occurrence = self._occurrences.get(ordinal)
        if occurrence is None:
            live = self._live.get(ordinal)
            reading = getattr(live, "row", None)
            return None if reading is None else reading(tick)
        index = occurrence.index(tick)
        if index is None:
            return None
        content = self._contents[occurrence.content]
        return Row(
            index,
            tick,
            MappingProxyType(
                {
                    name: channel.values[index]
                    for name, channel in content.channels.items()
                }
            ),
        )

    def events(self, ordinal: int, name: str) -> np.ndarray | None:
        """The occurrence ``ordinal``'s event table ``name`` (``[n, columns]``,
        its first column a row of the stay), read-only, or ``None`` when it
        has none; for a stay not sealed, the table of the rows what computes
        it has computed (``None`` when it answers none).
        """
        self._settle()
        occurrence = self._occurrences.get(ordinal)
        if occurrence is None:
            live = self._live.get(ordinal)
            reading = getattr(live, "events", None)
            return None if reading is None else reading(name)
        table = self._contents[occurrence.content].events.get(name)
        return None if table is None else table.rows

    def at(self, ordinal: int, t: Fraction) -> Row | None:
        """The row shown at the instant ``t``: its last tick at or before."""
        return self.row(ordinal, math.floor(t * TICK_RATE))


def bakes_of(record: Record) -> Bakes:
    """``record``'s bakes, made empty when it has none yet."""
    if record.bakes is None:
        record.bakes = Bakes()
    return record.bakes
