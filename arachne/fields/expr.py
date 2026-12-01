"""Closed sources: a field written as an expression the engine evaluates.

An expression is built with Python's operators (``+``, ``-``, ``*``, ``/``,
``**``, unary ``-``, ``abs`` and the comparisons ``<``, ``<=``, ``>``,
``>=``, which give 1 where they hold and 0 elsewhere) from the symbols
:data:`X`, :data:`Y`, :data:`Z` (the position, in the source's coordinates)
and :data:`T` (the source's time, in seconds), numbers, and a fixed table of
functions: :func:`sin`, :func:`cos`, :func:`exp`, :func:`sqrt`, :func:`log`,
:func:`tanh`, :func:`abs_`, :func:`atan2`, :func:`minimum`, :func:`maximum`,
:func:`where`, :func:`vec`, :func:`dot` and :func:`norm`; and the waves of
:mod:`.waves`, leaves that carry their declared numbers. Nothing of the
scene runs: the engine evaluates the tree with numpy in 64-bit floats, over
every position at once, so a :class:`Formula`'s value at any point and time
is exact, and the point query answers it ``"exact"``, naming no cell.

Each function, handed plain numbers or arrays and no expression, computes at
once (``math``'s for a number, numpy's for an array), so a name a scene
star-imports from here still does what ``math``'s or numpy's did.

A node of an expression is a value of a registered node class (this
module's, the waves' and a law's), checked when it is made; a vector has three components, built by :func:`vec`, and
an expression's rank (scalar or vector) is checked as it is built. A law's
nodes (a velocity, a reading of a source: :mod:`.law`) are refused in a
:class:`Formula`.
"""

from __future__ import annotations

__all__ = [
    "T",
    "X",
    "Y",
    "Z",
    "Formula",
    "abs_",
    "atan2",
    "cos",
    "dot",
    "exp",
    "log",
    "maximum",
    "minimum",
    "norm",
    "sin",
    "sqrt",
    "tanh",
    "vec",
    "where",
]

import hashlib
import math
import struct
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from fractions import Fraction
from numbers import Real
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from ..quantities import Quantity
from .source import (
    Box,
    ChannelSpec,
    Reading,
    Source,
    _engine_class,
    positions_of,
    source_class,
    units_of,
)

if TYPE_CHECKING:
    from ..timeline.bake import Bakes

#: The registered node classes: an expression holds nothing else.
_NODES: set[type] = set()


def _node(cls: type) -> type:
    _engine_class(cls, "node of an expression")
    _NODES.add(cls)
    return cls


class Expr:
    """A node of an expression (see the module's docs)."""

    __slots__ = ()
    #: numpy hands its operators back to the expression.
    __array_ufunc__ = None

    rank: str

    def __add__(self, other: Any) -> Expr:
        return _op("add", self, other)

    def __radd__(self, other: Any) -> Expr:
        return _op("add", other, self)

    def __sub__(self, other: Any) -> Expr:
        return _op("sub", self, other)

    def __rsub__(self, other: Any) -> Expr:
        return _op("sub", other, self)

    def __mul__(self, other: Any) -> Expr:
        return _op("mul", self, other)

    def __rmul__(self, other: Any) -> Expr:
        return _op("mul", other, self)

    def __truediv__(self, other: Any) -> Expr:
        return _op("div", self, other)

    def __rtruediv__(self, other: Any) -> Expr:
        return _op("div", other, self)

    def __pow__(self, other: Any) -> Expr:
        return _op("pow", self, other)

    def __rpow__(self, other: Any) -> Expr:
        return _op("pow", other, self)

    def __neg__(self) -> Expr:
        return _op("neg", self)

    def __pos__(self) -> Expr:
        return self

    def __abs__(self) -> Expr:
        return _op("abs", self)

    def __lt__(self, other: Any) -> Expr:
        return _op("lt", self, other)

    def __le__(self, other: Any) -> Expr:
        return _op("le", self, other)

    def __gt__(self, other: Any) -> Expr:
        return _op("gt", self, other)

    def __ge__(self, other: Any) -> Expr:
        return _op("ge", self, other)

    def __bool__(self) -> bool:
        raise TypeError(
            "An expression has no truth value of its own: choose between values"
            " with where(condition, if_true, if_false)."
        )

    def __copy__(self) -> Expr:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> Expr:
        return self


@_node
@dataclass(frozen=True, slots=True, eq=True)
class Symbol(Expr):
    """A coordinate (``X``, ``Y``, ``Z``) or the source's time (``T``)."""

    name: str
    rank: str = field(default="scalar", init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", str(self.name))
        if self.name not in ("X", "Y", "Z", "T"):
            raise ValueError(f"The symbols are X, Y, Z and T, not {self.name!r}.")

    def __repr__(self) -> str:
        return self.name


@_node
@dataclass(frozen=True, slots=True, eq=True)
class Const(Expr):
    """A number."""

    value: float
    rank: str = field(default="scalar", init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", float(self.value))
        if not math.isfinite(self.value):
            raise ValueError(
                f"A number in an expression is finite, not {self.value!r}."
            )

    def __repr__(self) -> str:
        return repr(self.value)


@_node
@dataclass(frozen=True, slots=True, eq=True)
class Op(Expr):
    """An operator or a function of the table, applied to its arguments."""

    name: str
    args: tuple[Expr, ...]
    rank: str = field(default="scalar", init=False)

    def __post_init__(self) -> None:
        # The engine's own values: a caller's list or str subclass would let
        # the tree change, or run code, after it is keyed.
        object.__setattr__(self, "name", str(self.name))
        object.__setattr__(self, "args", tuple(self.args))
        rule = _TABLE.get(self.name)
        if rule is None:
            raise ValueError(f"No function {self.name!r} is in the table.")
        if len(self.args) != rule.arity:
            raise ValueError(f"{self.name} takes {rule.arity} arguments.")
        for arg in self.args:
            _check_node(arg)
        object.__setattr__(self, "rank", rule.rank(self.name, self.args))

    def __repr__(self) -> str:
        return f"{self.name}({', '.join(map(repr, self.args))})"


class Wave(Expr):
    """A wave node: a leaf that carries its declared numbers (its wavelength,
    frequency and speed among them), evaluated from them, so its speeds are
    read from its declaration and its lengths bound a drawing's sampling.
    The kinds are in :mod:`.waves`.
    """

    __slots__ = ()

    #: The name the producer gave it, or ``None``.
    name: str | None
    wavelength: float
    frequency: float

    @property
    def phase_speed(self) -> float:
        """The speed of its crests, along its direction (``u/s``)."""
        raise NotImplementedError

    @property
    def group_speed(self) -> float:
        """The speed of its envelope, along its direction (``u/s``)."""
        raise NotImplementedError

    @property
    def peak_speed(self) -> float:
        """The speed of its largest displacement, along its direction."""
        raise NotImplementedError

    @property
    def shortest_length(self) -> float:
        """The shortest length it declares: a drawing that samples it more
        coarsely than half of it does not show it.
        """
        return self.wavelength

    def _values(self, env: Mapping[str, Any]) -> np.ndarray:
        """Its values at ``env``'s positions (``X``, ``Y``, ``Z``) and time
        (``T``): ``(n,)``, or ``(n, 3)`` for a vector.
        """
        raise NotImplementedError

    def _bytes(self) -> bytes:
        """Its declaration, the same bytes in every process."""
        raise NotImplementedError

    def _in_plane(self) -> bool:
        """Whether nothing it declares leaves the plane."""
        raise NotImplementedError


class LawNode(Expr):
    """A node only a law holds (:mod:`.law`): a velocity, a source's reading,
    a metric's straightest path. It evaluates itself, from the positions,
    velocities and time of the law's evaluation, and gives its own bytes. A
    formula, a field of the position and the time alone, holds none.
    """

    __slots__ = ()

    def _evaluate(self, env: Mapping[str, Any]) -> Any:
        """Its values at ``env``'s positions, velocities and time."""
        raise NotImplementedError

    def _bytes(self) -> bytes:
        """Its declaration, the same bytes in every process."""
        raise NotImplementedError


X = Symbol("X")
Y = Symbol("Y")
Z = Symbol("Z")
T = Symbol("T")


def _check_node(node: Any) -> Expr:
    """``node``, whose type is exactly a registered node class."""
    if type(node) not in _NODES:
        if isinstance(node, Expr):
            raise TypeError(
                f"An expression holds the engine's nodes only: {type(node).__qualname__},"
                f" defined in {type(node).__module__}, is a class of its own, whose"
                " code would run as the field is read."
            )
        raise TypeError(f"An expression holds expressions and numbers, not {node!r}.")
    return cast("Expr", node)


def _term(value: Any) -> Expr:
    """``value`` as a node: an expression, or a real number as a constant."""
    if isinstance(value, Expr):
        return _check_node(value)
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("An expression holds numbers, not a bool.")
    if isinstance(value, (Real, np.integer, np.floating)):
        return Const(float(value))
    if isinstance(value, (tuple, list, np.ndarray)) and np.shape(value) == (3,):
        # A constant vector (RIGHT, vec(1, 0, 0) computed at once).
        return Op("vec", tuple(_term(part) for part in np.asarray(value).tolist()))
    raise TypeError(
        f"An expression holds expressions and numbers, not {type(value).__name__}"
        f" {value!r}."
    )


def _op(name: str, *args: Any) -> Op:
    return Op(name, tuple(_term(arg) for arg in args))


# The table


@dataclass(frozen=True)
class _Rule:
    arity: int
    rank: Callable[[str, tuple[Expr, ...]], str]
    evaluate: Callable[..., Any]


def _scalars(name: str, args: tuple[Expr, ...]) -> str:
    if any(arg.rank != "scalar" for arg in args):
        raise ValueError(f"{name} takes scalars; build a vector's parts with vec.")
    return "scalar"


def _same(name: str, args: tuple[Expr, ...]) -> str:
    ranks = {arg.rank for arg in args}
    if len(ranks) != 1:
        raise ValueError(f"{name} takes two scalars or two vectors, not one of each.")
    return ranks.pop()


def _any(name: str, args: tuple[Expr, ...]) -> str:
    return args[0].rank


def _product(name: str, args: tuple[Expr, ...]) -> str:
    left, right = (arg.rank for arg in args)
    if left == right == "vector":
        raise ValueError(
            "Two vectors do not multiply: take dot(u, v) for their product."
        )
    return "vector" if "vector" in (left, right) else "scalar"


def _quotient(name: str, args: tuple[Expr, ...]) -> str:
    if args[1].rank != "scalar":
        raise ValueError("A divisor is a scalar.")
    return args[0].rank


def _where(name: str, args: tuple[Expr, ...]) -> str:
    if args[0].rank != "scalar":
        raise ValueError("where's condition is a scalar.")
    return _same(name, args[1:])


def _vec(name: str, args: tuple[Expr, ...]) -> str:
    _scalars(name, args)
    return "vector"


def _vectors(name: str, args: tuple[Expr, ...]) -> str:
    if any(arg.rank != "vector" for arg in args):
        raise ValueError(f"{name} takes vectors.")
    return "scalar"


def _col(value: Any) -> Any:
    """A scalar's values as a column, to scale a vector's rows."""
    return value[:, np.newaxis] if np.ndim(value) == 1 else value


def _mul(a: Any, b: Any) -> Any:
    if np.ndim(a) == 2 or np.ndim(b) == 2:
        return (_col(a) if np.ndim(a) < 2 else a) * (_col(b) if np.ndim(b) < 2 else b)
    return a * b


def _div(a: Any, b: Any) -> Any:
    return a / _col(b) if np.ndim(a) == 2 else a / b


def _compare(op: Callable[[Any, Any], Any]) -> Callable[[Any, Any], Any]:
    return lambda a, b: np.where(op(a, b), 1.0, 0.0)


def _where_values(condition: Any, a: Any, b: Any) -> Any:
    holds = np.asarray(condition) != 0
    if np.ndim(a) == 2 or np.ndim(b) == 2:
        holds = _col(holds)
    return np.where(holds, a, b)


def _vec_values(x: Any, y: Any, z: Any) -> Any:
    n = max(np.size(x), np.size(y), np.size(z))
    return np.column_stack([np.broadcast_to(v, (n,)) for v in (x, y, z)]).astype(
        np.float64
    )


_TABLE: dict[str, _Rule] = {
    "add": _Rule(2, _same, lambda a, b: a + b),
    "sub": _Rule(2, _same, lambda a, b: a - b),
    "mul": _Rule(2, _product, _mul),
    "div": _Rule(2, _quotient, _div),
    "pow": _Rule(2, _scalars, np.power),
    "neg": _Rule(1, _any, np.negative),
    "abs": _Rule(1, _scalars, np.abs),
    "sin": _Rule(1, _scalars, np.sin),
    "cos": _Rule(1, _scalars, np.cos),
    "exp": _Rule(1, _scalars, np.exp),
    "sqrt": _Rule(1, _scalars, np.sqrt),
    "log": _Rule(1, _scalars, np.log),
    "tanh": _Rule(1, _scalars, np.tanh),
    "atan2": _Rule(2, _scalars, np.arctan2),
    "minimum": _Rule(2, _scalars, np.minimum),
    "maximum": _Rule(2, _scalars, np.maximum),
    "lt": _Rule(2, _scalars, _compare(np.less)),
    "le": _Rule(2, _scalars, _compare(np.less_equal)),
    "gt": _Rule(2, _scalars, _compare(np.greater)),
    "ge": _Rule(2, _scalars, _compare(np.greater_equal)),
    "where": _Rule(3, _where, _where_values),
    "vec": _Rule(3, _vec, _vec_values),
    "dot": _Rule(2, _vectors, lambda u, v: np.sum(u * v, axis=-1)),
    "norm": _Rule(1, _vectors, lambda u: np.sqrt(np.sum(u * u, axis=-1))),
}


# The functions of the table, for a scene


def _expressions(*args: Any) -> bool:
    return any(isinstance(arg, Expr) for arg in args)


def _plain(args: tuple[Any, ...]) -> bool:
    """Whether every argument is a Python number, which ``math`` computes as
    the scene's own ``math`` import would.
    """
    return all(type(arg) in (int, float) for arg in args)


def _one(
    name: str, mathematical: Callable[[float], float], numeric: Any
) -> Callable[[Any], Any]:
    def function(x: Any) -> Any:
        if isinstance(x, Expr):
            return _op(name, x)
        if _plain((x,)):
            return mathematical(x)
        return numeric(x)

    function.__name__ = function.__qualname__ = name
    return function


sin = _one("sin", math.sin, np.sin)
sin.__doc__ = "The sine: of an expression, an expression; else computed at once."
cos = _one("cos", math.cos, np.cos)
cos.__doc__ = "The cosine: of an expression, an expression; else computed at once."
exp = _one("exp", math.exp, np.exp)
exp.__doc__ = "e to the power: of an expression, an expression; else computed at once."
sqrt = _one("sqrt", math.sqrt, np.sqrt)
sqrt.__doc__ = "The square root: of an expression, an expression; else computed."
log = _one("log", math.log, np.log)
log.__doc__ = "The natural logarithm: of an expression, an expression; else computed."
tanh = _one("tanh", math.tanh, np.tanh)
tanh.__doc__ = "The hyperbolic tangent: of an expression, an expression; else computed."


def abs_(x: Any) -> Any:
    """The absolute value: of an expression, an expression; else computed."""
    if isinstance(x, Expr):
        return _op("abs", x)
    return abs(x) if _plain((x,)) else np.abs(x)


def atan2(y: Any, x: Any) -> Any:
    """The angle of the point ``(x, y)``, as ``math.atan2(y, x)``."""
    if _expressions(y, x):
        return _op("atan2", y, x)
    return math.atan2(y, x) if _plain((y, x)) else np.arctan2(y, x)


def minimum(a: Any, b: Any) -> Any:
    """The lesser of ``a`` and ``b``, at each point."""
    return _op("minimum", a, b) if _expressions(a, b) else np.minimum(a, b)


def maximum(a: Any, b: Any) -> Any:
    """The greater of ``a`` and ``b``, at each point."""
    return _op("maximum", a, b) if _expressions(a, b) else np.maximum(a, b)


def where(condition: Any, if_true: Any, if_false: Any) -> Any:
    """``if_true`` where ``condition`` is not 0, else ``if_false``."""
    if _expressions(condition, if_true, if_false):
        return _op("where", condition, if_true, if_false)
    return np.where(condition, if_true, if_false)


def vec(x: Any, y: Any, z: Any = 0.0) -> Any:
    """The vector of three components; in the plane the third is left out."""
    if _expressions(x, y, z):
        return _op("vec", x, y, z)
    return np.array([x, y, z], dtype=float)


def dot(u: Any, v: Any) -> Any:
    """The dot product of two vectors."""
    return _op("dot", u, v) if _expressions(u, v) else np.dot(u, v)


def norm(u: Any) -> Any:
    """A vector's length."""
    return _op("norm", u) if _expressions(u) else np.linalg.norm(u)


# Evaluation


def evaluate(node: Expr, positions: np.ndarray, time: float | Fraction) -> np.ndarray:
    """``node`` at ``positions`` (``(n, 3)``) and ``time``: ``(n,)`` for a
    scalar, ``(n, 3)`` for a vector, in 64-bit floats.
    """
    n = len(positions)
    env = {
        "X": positions[:, 0],
        "Y": positions[:, 1],
        "Z": positions[:, 2],
        # NumPy numbers, never Python floats: a guarded branch, such as
        # where(T > 0, 1 / T, 0) at T 0, is computed (inf, unselected)
        # rather than raising.
        "T": np.float64(time),
    }
    found = np.asarray(_value(node, env), dtype=np.float64)
    shape = (n,) if node.rank == "scalar" else (n, 3)
    return np.array(np.broadcast_to(found, shape), dtype=np.float64)


def _value(node: Expr, env: Mapping[str, Any]) -> Any:
    if type(node) is Symbol:
        return env[node.name]
    if type(node) is Const:
        return np.float64(node.value)
    if isinstance(node, Wave):
        with np.errstate(all="ignore"):
            return node._values(env)
    if isinstance(node, LawNode):
        return node._evaluate(env)
    assert type(node) is Op
    values = [_value(arg, env) for arg in node.args]
    with np.errstate(all="ignore"):
        return _TABLE[node.name].evaluate(*values)


def _canonical(node: Expr) -> bytes:
    """``node``'s bytes, the same in every process."""
    if type(node) is Symbol:
        return b"S" + node.name.encode()
    if type(node) is Const:
        return b"C" + struct.pack("<d", node.value)
    if isinstance(node, Wave):
        return b"W" + _text(type(node).__name__) + node._bytes()
    if isinstance(node, LawNode):
        return b"L" + _text(type(node).__name__) + node._bytes()
    assert type(node) is Op
    parts = [_canonical(arg) for arg in node.args]
    return (
        b"O"
        + _text(node.name)
        + len(parts).to_bytes(4, "big")
        + b"".join(len(p).to_bytes(4, "big") + p for p in parts)
    )


def _text(text: str) -> bytes:
    data = text.encode()
    return len(data).to_bytes(4, "big") + data


def _symbols(node: Expr) -> set[str]:
    if type(node) is Symbol:
        return {node.name}
    if type(node) is Op:
        return set().union(*(_symbols(arg) for arg in node.args))
    return set()


def _law_nodes(node: Expr) -> bool:
    """Whether ``node`` holds a node only a law holds."""
    if isinstance(node, LawNode):
        return True
    return type(node) is Op and any(_law_nodes(arg) for arg in node.args)


def _in_plane(node: Expr) -> bool:
    """Whether every vector ``node`` builds has a third component of 0."""
    if type(node) is not Op:
        return True
    if node.name == "vec":
        third = node.args[2]
        if not (type(third) is Const and third.value == 0.0):
            return False
    return all(_in_plane(arg) for arg in node.args)


def _waves(node: Expr) -> list[Wave]:
    """The wave nodes of ``node``, in the order they are written (left to
    right), each once.
    """
    if isinstance(node, Wave):
        return [node]
    found: list[Wave] = []
    if type(node) is Op:
        for arg in node.args:
            for wave in _waves(arg):
                if wave not in found:
                    found.append(wave)
    return found


def _plain_waves(node: Expr) -> tuple[tuple[float, float], ...] | None:
    """The amplitude and wavelength of each plain wave ``node`` is a sum of
    (with constant terms and constant factors), or ``None``.
    """
    from .waves import PlaneWave, StandingWave

    if type(node) in (PlaneWave, StandingWave):
        wave = cast(Any, node)
        return ((abs(wave.amplitude), wave.wavelength),)
    if type(node) is Const:
        return ()
    if type(node) is not Op:
        return None
    if node.name in ("add", "sub"):
        left, right = (_plain_waves(arg) for arg in node.args)
        return None if left is None or right is None else left + right
    if node.name == "neg":
        return _plain_waves(node.args[0])
    if node.name == "mul":
        a, b = node.args
        factor, other = (a, b) if type(a) is Const else (b, a)
        if type(factor) is not Const:
            return None
        found = _plain_waves(other)
        scale = abs(cast(Const, factor).value)
        return (
            None if found is None else tuple((scale * amp, lam) for amp, lam in found)
        )
    return None


def _named(channel: str, node: Expr) -> tuple[tuple[str, Wave], ...]:
    """``node``'s waves with their names: the producer's, or ``w`` and the
    wave's place in the order they are written (``w0``, ``w1``, ...). Two
    waves of one name are refused.
    """
    named: dict[str, Wave] = {}
    for index, wave in enumerate(_waves(node)):
        name = wave.name if wave.name is not None else f"w{index}"
        if name in named:
            raise ValueError(
                f"The channel {channel!r} holds two waves named {name!r}: name"
                " each wave of a channel apart (a wave left unnamed is w and its"
                " place among the channel's waves)."
            )
        named[name] = wave
    return tuple(named.items())


def _overlap(one: Box | None, other: Box | None) -> Box | None:
    """Where both boxes are (``None`` is all of space): per axis the greater
    least coordinate, and the lesser greatest with its own face, open where
    either box's is open at the same coordinate.
    """
    if one is None or other is None:
        return other if one is None else one
    low = tuple(max(a, b) for a, b in zip(one.low, other.low, strict=True))
    high: list[float] = []
    shut: list[bool] = []
    for a, a_open, b, b_open in zip(
        one.high, one.open_faces, other.high, other.open_faces, strict=True
    ):
        high.append(min(a, b))
        shut.append(a_open if a < b else b_open if b < a else a_open or b_open)
    if any(
        lo > hi or (lo == hi and open_)
        for lo, hi, open_ in zip(low, high, shut, strict=True)
    ):
        raise ValueError(
            f"The two formulas' domains do not overlap ({one.low} to {one.high},"
            f" {other.low} to {other.high}): their sum has values nowhere."
        )
    return Box(low, tuple(high), tuple(shut))


# The source


@source_class
class Formula(Source):
    """A closed source: each channel an expression of the position and the
    source's time (see the module's docs), in the plane (``dimension`` 2)
    or in space (3).

    ``units`` gives a channel's unit (``"1"`` where it gives none);
    ``domain``, one ``(low, high)`` per axis, bounds where it has values
    (all of space by default). It has values at every time. Two formulas of
    one dimension and the same channels add (``+``, and ``sum``): their sum
    reads, at every point and time, the sum of what they read.

    ``Formula(dimension=2, height=sin(2 * X - 3 * T), units={"height": "u"})``
    """

    dimension: int
    key: bytes
    _exprs: tuple[tuple[str, Expr], ...]
    _specs: tuple[tuple[str, ChannelSpec], ...]
    _box: Box | None
    _waves: tuple[tuple[str, tuple[tuple[str, Wave], ...]], ...]

    def __init__(
        self,
        *,
        dimension: int,
        units: Mapping[str, str] | None = None,
        domain: Any = None,
        **channels: Any,
    ) -> None:
        if dimension not in (2, 3):
            raise ValueError(f"A formula's dimension is 2 or 3, not {dimension!r}.")
        if not channels:
            raise ValueError(
                "A formula declares at least one channel: name=expression."
            )
        exprs = tuple((name, _term(value)) for name, value in channels.items())
        named = units_of(channels, units)
        for name, expr in exprs:
            if _law_nodes(expr):
                raise ValueError(
                    f"The channel {name!r} holds a velocity or a reading of a"
                    " source, which only a law holds: a formula is a field of the"
                    " position and the time (arachne.fields.law)."
                )
            if dimension == 2 and "Z" in _symbols(expr):
                raise ValueError(
                    f"The channel {name!r} reads Z, which a formula in the plane has not."
                )
            if dimension == 2 and not _in_plane(expr):
                raise ValueError(
                    f"The channel {name!r} builds a vector with a third component,"
                    " which a formula in the plane has not: vec(x, y)."
                )
            if dimension == 2 and not all(w._in_plane() for w in _waves(expr)):
                raise ValueError(
                    f"The channel {name!r} holds a wave whose direction, centre or"
                    " polarization leaves the plane, which a formula in the plane"
                    " has not: give each a third component of 0."
                )
        waves = tuple((name, _named(name, expr)) for name, expr in exprs)
        box = None if domain is None else Box.of(domain)
        if box is not None and len(box.low) != dimension:
            raise ValueError(f"The domain has {len(box.low)} axes, not {dimension}.")
        specs = tuple(
            (name, ChannelSpec(expr.rank, named[name])) for name, expr in exprs
        )
        digest = hashlib.blake2b(digest_size=16)
        digest.update(b"formula" + bytes([dimension]))
        if box is not None:
            digest.update(struct.pack(f"<{2 * dimension}d", *box.low, *box.high))
            digest.update(bytes(box.open_faces))
        for (name, expr), (_, spec) in zip(exprs, specs, strict=True):
            for part in (_text(name), _text(spec.rank), _text(spec.unit)):
                digest.update(part)
            tree = _canonical(expr)
            digest.update(len(tree).to_bytes(8, "big") + tree)
        self._set(
            dimension=dimension,
            _exprs=exprs,
            _specs=specs,
            _box=box,
            _waves=waves,
            key=digest.digest(),
        )

    def expression(self, channel: str) -> Expr:
        """``channel``'s expression."""
        self._channel(channel)
        return dict(self._exprs)[channel]

    def waves(self, channel: str) -> tuple[tuple[str, Wave], ...]:
        """``channel``'s waves with their names, in the order they are
        written: the name the producer gave a wave, or ``w`` and its place
        (``w0``, ``w1``, ...).
        """
        self._channel(channel)
        return dict(self._waves)[channel]

    def shortest_length(self, channel: str) -> float | None:
        found = [wave.shortest_length for _, wave in self.waves(channel)]
        return min(found) if found else None

    def shortest_period(self, channel: str) -> float | None:
        found = [1 / wave.frequency for _, wave in self.waves(channel)]
        return min(found) if found else None

    def time_independent(self, channel: str) -> bool:
        """Whether ``channel``'s expression reads neither ``T`` nor a wave
        (a wave always moves).
        """
        expression = self.expression(channel)
        return "T" not in _symbols(expression) and not _waves(expression)

    def plain_waves(self, channel: str) -> tuple[tuple[float, float], ...] | None:
        return _plain_waves(self.expression(channel))

    def summaries(self, time: Fraction, channel: str) -> tuple[Quantity, ...]:
        """Each wave of ``channel``: its declared ``phase_speed``,
        ``group_speed`` and ``peak_speed`` (``u/s``), ``wavelength`` (``u``)
        and ``frequency`` (``1/s``), under ``field.``: as they stand for one
        wave, and as ``field.<wave>.phase_speed`` and so on for several, each
        wave by its name (:meth:`waves`). A sum has no speed of its own.
        """
        waves = self.waves(channel)
        found: list[Quantity] = []
        for name, wave in waves:
            prefix = "field." if len(waves) == 1 else f"field.{name}."
            found += [
                Quantity(prefix + "phase_speed", wave.phase_speed, "u/s"),
                Quantity(prefix + "group_speed", wave.group_speed, "u/s"),
                Quantity(prefix + "peak_speed", wave.peak_speed, "u/s"),
                Quantity(prefix + "wavelength", wave.wavelength, "u"),
                Quantity(prefix + "frequency", wave.frequency, "1/s"),
            ]
        return tuple(found)

    def channels(self) -> Mapping[str, ChannelSpec]:
        return MappingProxyType(dict(self._specs))

    def domain(self) -> Box | None:
        return self._box

    def __add__(self, other: Any) -> Formula:
        """The sum of two formulas of one dimension and the same channels,
        each of one unit and rank: channel by channel, the sum of their
        expressions, on the overlap of their domains.
        """
        if not isinstance(other, Source):
            return NotImplemented
        if type(other) is not Formula:
            raise TypeError(
                "A sum of sources is of two formulas: a grid's values are not an"
                f" expression, and {type(other).__name__} is not a formula."
            )
        if other.dimension != self.dimension:
            raise ValueError(
                f"Sources of one dimension add: {self.dimension} and {other.dimension}."
            )
        mine, theirs = self.channels(), other.channels()
        if set(mine) != set(theirs):
            raise ValueError(
                f"Sources with the same channels add: {list(mine)} and {list(theirs)}."
            )
        for name, spec in mine.items():
            if theirs[name].unit != spec.unit:
                raise ValueError(
                    f"The channel {name!r} has the unit {spec.unit!r} in one source"
                    f" and {theirs[name].unit!r} in the other: they do not add."
                )
        exprs, others = dict(self._exprs), dict(other._exprs)
        return Formula(
            dimension=self.dimension,
            units={name: spec.unit for name, spec in mine.items()},
            domain=_overlap(self._box, other._box),
            **{name: exprs[name] + others[name] for name in mine},
        )

    def __radd__(self, other: Any) -> Formula:
        # sum() starts from 0.
        if type(other) is int and other == 0:
            return self
        return NotImplemented

    def span(self, bakes: Bakes | None = None) -> tuple[Fraction, Fraction] | None:
        return None

    def read(
        self,
        channel: str,
        positions: np.ndarray,
        time: Fraction,
        *,
        bakes: Bakes | None = None,
        cells: bool = False,
    ) -> Reading:
        self._channel(channel)
        points = positions_of(positions)
        if self.dimension == 2:
            # A position's third coordinate is not the plane's.
            points = np.array(points)
            points[:, 2] = 0.0
        values = evaluate(dict(self._exprs)[channel], points, time)
        inside = (
            np.ones(len(points), dtype=bool)
            if self._box is None
            else self._box.contains(points)
        )
        if not inside.all():
            values[~inside] = np.nan
        values.flags.writeable = False
        found = ((),) * len(points) if cells else ()
        return Reading(values, inside, False, "exact", found)

    def __repr__(self) -> str:
        parts = ", ".join(f"{name}={expr!r}" for name, expr in self._exprs)
        return f"Formula(dimension={self.dimension}, {parts})"
