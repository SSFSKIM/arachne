"""Laws, and the paths a point follows through one.

A field line asks a source for a vector at a position. A point that moves
under a law may also be pushed by its own velocity (a charge turned by a
magnetic field, a body slowed by drag), which no source's question carries.
A **law** (:class:`Law`) gives a point's acceleration as a closed expression
of :mod:`.expr`, built with the same operators and functions from the
position (:data:`~.expr.X`, :data:`~.expr.Y`, :data:`~.expr.Z`), the time
(:data:`~.expr.T`), the velocity (:data:`VX`, :data:`VY`, :data:`VZ`) and the
values of sources (:func:`reading`). The engine evaluates it; nothing of the
scene runs.

:func:`metric_law` turns a metric, a symmetric matrix of expressions of the
position, into the law of its straightest paths (its geodesics), the
metric's derivatives taken by central differences at a declared step: great
circles on a sphere's angles, the free paths of any curved surface or space
given by its metric.

:func:`integrate` follows a point from a position and a velocity at source
time 0 by the classical fourth-order Runge-Kutta method, a fixed number of
steps a 60 Hz tick of source time, into a table by tick of its positions,
velocities and the length travelled (:class:`PathTable`). The whole path is
computed at once, so a law reads only sources whose every instant is known
then: a closed source (a :class:`~.expr.Formula`) or a grid held in arrays
(an :class:`~.gridded.ArraySource`); any other (a bake, a cache) is refused
where the reading is made. A read outside a source's domain or time ends the
path, whatever the law makes of the missing value. A
path ends early, at the last tick it reached, where a source it reads has no
value (outside its domain, or its time) or its state stops being finite;
the table says which and when. :class:`~arachne.mobject.fields.Trajectory`
draws one.
"""

from __future__ import annotations

__all__ = [
    "VX",
    "VY",
    "VZ",
    "Law",
    "PathTable",
    "checked_law",
    "integrate",
    "metric_law",
    "reading",
]

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy as np

from ..timeline.clock import TICK_RATE
from .expr import (
    Expr,
    LawNode,
    _canonical,
    _law_nodes,
    _node,
    _symbols,
    _term,
    _text,
    _value,
    _waves,
    vec,
)
from .source import Source, checked_source, exact_time, frozen


@_node
@dataclass(frozen=True, slots=True, eq=True)
class Velocity(LawNode):
    """A component of the point's velocity (``VX``, ``VY``, ``VZ``), in
    units a second of source time.
    """

    name: str
    rank: str = field(default="scalar", init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", str(self.name))
        if self.name not in ("VX", "VY", "VZ"):
            raise ValueError(f"The velocities are VX, VY and VZ, not {self.name!r}.")

    def _evaluate(self, env: Mapping[str, Any]) -> Any:
        return env[self.name]

    def _bytes(self) -> bytes:
        return self.name.encode()

    def __repr__(self) -> str:
        return self.name


VX = Velocity("VX")
VY = Velocity("VY")
VZ = Velocity("VZ")


@_node
@dataclass(frozen=True, slots=True, eq=True)
class SourceReading(LawNode):
    """A channel of a source, read at the point's position and the law's
    time (see :func:`reading`).
    """

    source: Source
    channel: str
    rank: str = field(default="scalar", init=False)

    def __post_init__(self) -> None:
        from .expr import Formula
        from .gridded import ArraySource

        source = checked_source(self.source, "A law's reading")
        if type(source) not in (Formula, ArraySource):
            known = (
                "a bake's instants are not known then"
                if source.needs_bakes()
                else "it reads a closed source or a grid held in arrays alone"
            )
            raise ValueError(
                f"A law reads no {type(source).__name__}: a path is computed whole"
                f" when it is made, and {known}. Read a Formula or an ArraySource."
            )
        channel = str(self.channel)
        spec = source.channels().get(channel)
        if spec is None:
            raise ValueError(
                f"The source has no channel {channel!r}; its channels are"
                f" {', '.join(map(repr, source.channels()))}."
            )
        object.__setattr__(self, "channel", channel)
        object.__setattr__(self, "rank", spec.rank)

    def _evaluate(self, env: Mapping[str, Any]) -> Any:
        n = max(np.size(env["X"]), np.size(env["Y"]), np.size(env["Z"]))
        positions = np.column_stack(
            [np.broadcast_to(env[axis], (n,)) for axis in ("X", "Y", "Z")]
        )
        found = self.source.read(self.channel, positions, env["time"])
        if found.time_outside:
            env["outside"].add("time")
        elif not found.inside.all():
            env["outside"].add("domain")
        return np.asarray(found.values)

    def _bytes(self) -> bytes:
        return (
            _text(type(self.source).__qualname__)
            + self.source.key
            + _text(self.channel)
        )

    def __repr__(self) -> str:
        return f"reading({self.source!r}, {self.channel!r})"


def reading(source: Source, channel: str) -> Expr:
    """The value of ``channel`` of ``source`` at the point's position and
    the law's time, as an expression a law holds: a closed source (a
    :class:`~.expr.Formula`) or a grid held in arrays (an
    :class:`~.gridded.ArraySource`). Any other source is refused by name.
    """
    return SourceReading(source, channel)


@_node
@dataclass(frozen=True, slots=True, eq=True)
class Straightest(LawNode):
    """The acceleration of a point on a straightest path of a metric (see
    :func:`metric_law`): ``-Γ^k_ij v^i v^j``, the Christoffel symbols of the
    metric at the point from its derivatives by central differences
    ``step`` apart.
    """

    metric: tuple[tuple[Expr, ...], ...]
    step: float
    rank: str = field(default="vector", init=False)

    def _evaluate(self, env: Mapping[str, Any]) -> Any:
        d = len(self.metric)
        h = self.step
        n = max(np.size(env[axis]) for axis in ("X", "Y", "Z", "VX", "VY", "VZ"))
        point = np.column_stack(
            [np.broadcast_to(env[axis], (n,)) for axis in ("X", "Y", "Z")]
        )
        velocity = np.column_stack(
            [np.broadcast_to(env[axis], (n,)) for axis in ("VX", "VY", "VZ")]
        )[:, :d]
        # The point, then the point moved by +h and by -h along each axis.
        offsets = np.zeros((2 * d + 1, 3))
        for axis in range(d):
            offsets[1 + axis, axis] = h
            offsets[1 + d + axis, axis] = -h
        moved = (point[np.newaxis] + offsets[:, np.newaxis]).reshape(-1, 3)
        shifted = {"X": moved[:, 0], "Y": moved[:, 1], "Z": moved[:, 2], "T": env["T"]}
        size = len(moved)
        g = np.empty((size, d, d))
        for a in range(d):
            for b in range(a, d):
                found = np.broadcast_to(_value(self.metric[a][b], shifted), (size,))
                g[:, a, b] = g[:, b, a] = found
        g = g.reshape(2 * d + 1, n, d, d)
        # derivative[n, m, a, b]: the derivative of g_ab along axis m.
        derivative = ((g[1 : 1 + d] - g[1 + d :]) / (2 * h)).transpose(1, 0, 2, 3)
        with np.errstate(all="ignore"):
            try:
                inverse = np.linalg.inv(g[0])
            except np.linalg.LinAlgError:
                return np.full((n, 3), np.nan)
            # first[n, l, i, j] = d_i g_lj + d_j g_li - d_l g_ij
            first = (
                derivative.transpose(0, 2, 1, 3)
                + derivative.transpose(0, 2, 3, 1)
                - derivative
            )
            christoffel = 0.5 * np.einsum("nkl,nlij->nkij", inverse, first)
            found = -np.einsum("nkij,ni,nj->nk", christoffel, velocity, velocity)
        acceleration = np.zeros((n, 3))
        acceleration[:, :d] = found
        return acceleration

    def _bytes(self) -> bytes:
        parts = [len(self.metric).to_bytes(4, "big"), np.float64(self.step).tobytes()]
        for row in self.metric:
            for entry in row:
                tree = _canonical(entry)
                parts.append(len(tree).to_bytes(4, "big") + tree)
        return b"".join(parts)

    def __repr__(self) -> str:
        return f"metric_law({[list(row) for row in self.metric]!r}, step={self.step!r})"


def metric_law(g: Sequence[Sequence[Any]], *, step: float = 1e-4) -> Law:
    """The law of the straightest paths of the metric ``g``: a symmetric
    matrix, two or three rows of two or three expressions of the position
    (``X``, ``Y`` and, for three, ``Z``) or numbers. Its derivatives are
    taken by central differences ``step`` apart.

    ``metric_law([[1, 0], [0, sin(X) ** 2]])``: a sphere in its angles, ``X``
    from the pole and ``Y`` around it; its straightest paths are great
    circles.
    """
    rows = [list(row) for row in g]
    d = len(rows)
    if d not in (2, 3) or any(len(row) != d for row in rows):
        raise ValueError(
            "A metric is a square matrix of two or three rows: one expression"
            f" for each pair of coordinates, not {[len(row) for row in rows]}."
        )
    step = float(step)
    if not (math.isfinite(step) and step > 0):
        raise ValueError(f"A metric's step is a finite number above 0, not {step!r}.")
    entries = tuple(tuple(_term(entry) for entry in row) for row in rows)
    allowed = {"X", "Y", "Z"} if d == 3 else {"X", "Y"}
    for a, row in enumerate(entries):
        for b, entry in enumerate(row):
            if entry.rank != "scalar":
                raise ValueError(f"A metric's entries are scalars; ({a}, {b}) is not.")
            if _law_nodes(entry):
                raise ValueError(
                    f"A metric's entry ({a}, {b}) holds a velocity or a reading,"
                    " which only a law holds: a metric is of the position alone."
                )
            if _waves(entry):
                raise ValueError(
                    f"A metric's entry ({a}, {b}) holds a wave, which reads the"
                    " time: a metric is of the position alone."
                )
            extra = _symbols(entry) - allowed
            if extra:
                raise ValueError(
                    f"A metric of {d} coordinates is of {', '.join(sorted(allowed))}"
                    f" alone; its entry ({a}, {b}) reads {', '.join(sorted(extra))}."
                )
            if entries[b][a] != entry:
                raise ValueError(
                    f"A metric is symmetric: its entries ({a}, {b}) and ({b}, {a})"
                    " are one expression, written alike."
                )
    return Law(Straightest(entries, step))


@dataclass(frozen=True, slots=True, eq=False, init=False)
class Law:
    """A point's acceleration as a closed expression of its position, its
    velocity, the time and the values of sources (see the module's docs):
    a vector expression, or its two or three components. A law is a value:
    immutable, compared and hashed by :attr:`key`, a digest of its
    expression, and keyed by its fields as any frozen value is. Only this
    class is a law: a subclass is refused where a path is integrated.

    ``Law(vec(-2 * VY, 2 * VX))``: a turn to the left at 2 radians a second.
    """

    #: The acceleration, a vector expression.
    acceleration: Expr
    #: The digest of the expression: two laws with one key are one.
    key: bytes

    def __init__(self, acceleration: Any) -> None:
        if isinstance(acceleration, (list, tuple)) and len(acceleration) in (2, 3):
            acceleration = vec(*acceleration)
        node = _term(acceleration)
        if node.rank != "vector":
            raise ValueError(
                "A law gives an acceleration, a vector: vec(ax, ay) or vec(ax, ay, az)."
            )
        digest = hashlib.blake2b(digest_size=16)
        tree = _canonical(node)
        digest.update(b"law" + len(tree).to_bytes(8, "big") + tree)
        object.__setattr__(self, "acceleration", node)
        object.__setattr__(self, "key", digest.digest())

    def acceleration_at(self, position: Any, velocity: Any, time: Any) -> np.ndarray:
        """The acceleration at one ``position`` and ``velocity`` (two or
        three numbers each) and source ``time``: three numbers.
        """
        values, _ = self._accelerations(
            _vector(position, "A position")[np.newaxis],
            _vector(velocity, "A velocity")[np.newaxis],
            exact_time(time, "A time"),
        )
        return values[0]

    def _accelerations(
        self, positions: np.ndarray, velocities: np.ndarray, time: Fraction
    ) -> tuple[np.ndarray, set[str]]:
        """The accelerations at ``positions`` and ``velocities`` (``(n, 3)``)
        at ``time``, and where a source the law reads had no value
        (``"domain"``, ``"time"``).
        """
        outside: set[str] = set()
        env = {
            "X": positions[:, 0],
            "Y": positions[:, 1],
            "Z": positions[:, 2],
            "VX": velocities[:, 0],
            "VY": velocities[:, 1],
            "VZ": velocities[:, 2],
            "T": np.float64(time),
            "time": time,
            "outside": outside,
        }
        with np.errstate(all="ignore"):
            found = np.asarray(_value(self.acceleration, env), dtype=np.float64)
        return np.array(np.broadcast_to(found, (len(positions), 3))), outside

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Law):
            return NotImplemented
        return self.key == other.key

    def __hash__(self) -> int:
        return hash(self.key)

    def __copy__(self) -> Law:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> Law:
        return self

    def __reduce__(self) -> tuple[Any, ...]:
        return (Law, (self.acceleration,))

    def __repr__(self) -> str:
        return f"Law({self.acceleration!r})"


def checked_law(law: Any, what: str) -> Law:
    """``law``, exactly the engine's :class:`Law`: a subclass, whose methods
    a scene could write, is refused by name.
    """
    if type(law) is not Law:
        raise TypeError(
            f"{what} follows the engine's Law (arachne.fields.Law), not"
            f" {type(law).__qualname__}: a law gives the point's acceleration as"
            " an expression the engine evaluates."
        )
    return law


def _vector(value: Any, what: str) -> np.ndarray:
    """``value``, two or three finite numbers, as three."""
    found = np.asarray(value, dtype=np.float64).ravel()
    if found.shape not in ((2,), (3,)) or not np.isfinite(found).all():
        raise ValueError(f"{what} is two or three finite numbers, not {value!r}.")
    return np.concatenate([found, np.zeros(3 - len(found))])


@dataclass(frozen=True, eq=False)
class PathTable:
    """A point's path through a law, by tick of source time from 0:
    ``positions`` and ``velocities`` (``(k + 1, 3)``), the ``lengths``
    travelled (``(k + 1,)``), each read-only. ``ticks`` is the number of
    ticks declared, ``steps_per_tick`` the steps of each. ``ended`` is
    ``None`` when the path reached every tick declared, else why it stopped
    (``"domain"`` or ``"time"``: a source it reads had no value there;
    ``"not_finite"``: its state stopped being finite) and the source time of
    the last tick it reached, ``k / 60``.
    """

    positions: np.ndarray
    velocities: np.ndarray
    lengths: np.ndarray
    ticks: int
    steps_per_tick: int
    ended: tuple[str, Fraction] | None

    def __copy__(self) -> PathTable:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> PathTable:
        return self


def integrate(
    law: Law, position: Any, velocity: Any, *, ticks: int, steps_per_tick: int
) -> PathTable:
    """The path of a point under ``law`` from ``position`` and ``velocity``
    at source time 0, over ``ticks`` ticks of source time, ``steps_per_tick``
    fourth-order Runge-Kutta steps each (see the module's docs).
    """
    checked_law(law, "A path")
    ticks, steps = (
        _whole(ticks, "A path's ticks"),
        _whole(steps_per_tick, "A step count"),
    )
    if ticks < 1:
        raise ValueError(f"A path lasts one tick of source time or more, not {ticks}.")
    if steps < 1:
        raise ValueError(f"A path takes one step a tick or more, not {steps}.")
    x = _vector(position, "A position")
    v = _vector(velocity, "A velocity")
    s = 0.0
    h = Fraction(1, TICK_RATE * steps)
    hf = float(h)
    positions = [x]
    velocities = [v]
    lengths = [s]
    ended: tuple[str, Fraction] | None = None

    def pull(at: np.ndarray, moving: np.ndarray, time: Fraction) -> np.ndarray:
        found, why = law._accelerations(at[np.newaxis], moving[np.newaxis], time)
        outside.update(why)
        return found[0]

    for tick in range(ticks):
        outside: set[str] = set()
        start = (x, v, s)
        for index in range(steps):
            t = Fraction(tick * steps + index) * h
            a1 = pull(x, v, t)
            v2 = v + hf / 2 * a1
            a2 = pull(x + hf / 2 * v, v2, t + h / 2)
            v3 = v + hf / 2 * a2
            a3 = pull(x + hf / 2 * v2, v3, t + h / 2)
            v4 = v + hf * a3
            a4 = pull(x + hf * v3, v4, t + h)
            x = x + hf / 6 * (v + 2 * v2 + 2 * v3 + v4)
            s = s + hf / 6 * (_norm(v) + 2 * _norm(v2) + 2 * _norm(v3) + _norm(v4))
            v = v + hf / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
            # A read outside ends the path, whatever the law made of it.
            if outside or not (
                np.isfinite(x).all() and np.isfinite(v).all() and math.isfinite(s)
            ):
                break
        else:
            positions.append(x)
            velocities.append(v)
            lengths.append(s)
            continue
        why = "domain" if "domain" in outside else "time" if outside else "not_finite"
        ended = (why, Fraction(tick, TICK_RATE))
        x, v, s = start
        break
    return PathTable(
        frozen(positions),
        frozen(velocities),
        frozen(lengths),
        ticks,
        steps,
        ended,
    )


def _whole(value: Any, what: str) -> int:
    """``value``, a whole number."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{what} is a whole number, not {value!r}.")
    return int(value)


def _norm(vector: np.ndarray) -> float:
    return math.sqrt(float(vector @ vector))
