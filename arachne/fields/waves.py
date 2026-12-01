"""Waves: nodes of an expression that carry their declared numbers.

A wave is declared by two of its **wavelength** (``u``), **frequency**
(``1/s``) and **speed** (``u/s``), and the third follows (all three, when they
disagree, are refused); its numbers are what its speeds are read from, and
its lengths are what a drawing's sampling is checked against. Each wave is a
node of :mod:`.expr`: it adds, multiplies and enters a :class:`~.Formula`
like ``X`` or ``sin(X)``, and the engine evaluates it from its numbers.

- :class:`PlaneWave`: ``amplitude * cos(k s - w t + phase)``, ``s`` the
  position along ``direction``; a crest that is at ``s = 0`` at time 0 is at
  ``s = speed * t``. With a ``polarization`` it is a vector field along it.
- :class:`RadialWave`: ``amplitude * g(r) * cos(k r - w t + phase)``, ``r`` the
  distance from ``center`` (in the plane, a circle; in space, a sphere);
  ``g`` is 1 (``falloff="none"``), ``1 / sqrt(rho)`` (``"inverse_sqrt"``) or
  ``1 / rho`` (``"inverse"``), ``rho = sqrt(r**2 + core**2)``, so it is
  finite at its centre.
- :class:`StandingWave`: ``amplitude * cos(k s + phase) * cos(w t)``: the sum
  of two plane waves of half its amplitude going either way along
  ``direction``, of phases ``phase`` and ``-phase``. Its nodes do not move.
- :class:`Packet`: ``amplitude * exp(-(s - group_speed * t)**2 / (2 *
  width**2)) * cos(k s - w t)``, ``s`` the position along ``direction`` from
  ``center``: a carrier whose crests move at ``phase_speed`` under a
  Gaussian envelope of standard deviation ``width`` that moves at
  ``group_speed`` and does not spread. A packet that spreads is a formula of
  its own, with no declared speeds.

Here ``k = 2 pi / wavelength`` and ``w = 2 pi frequency``. Speeds are along
the wave's direction (outward, for a wave from a point). A wave's three
speeds are those of :attr:`~.Wave.phase_speed` (its crests),
:attr:`~.Wave.group_speed` (its envelope) and :attr:`~.Wave.peak_speed` (its
largest displacement); a standing wave's group and peak speeds are 0, its
phase speed that of the waves it is the sum of. A wave from a point's peak
speed is its phase fronts' speed by convention: with a falloff, its largest
displacement moves only about at it.

``name`` names a wave's speeds when a channel holds several
(``field.<name>.phase_speed``); a wave left unnamed is ``w`` and its place
among the channel's waves.
"""

from __future__ import annotations

__all__ = ["Packet", "PlaneWave", "RadialWave", "StandingWave"]

import math
import re
import struct
from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Real
from types import MappingProxyType
from typing import Any

import numpy as np

from ..constants import ORIGIN, RIGHT
from .expr import Wave, _node, _text

TAU = 2 * math.pi

#: A wave's name: one segment of a quantity's name.
_NAME = re.compile(r"[A-Za-z0-9_-]+")

#: How a wave from a point falls off with distance, as a power of it. A wave
#: holds the power it resolved, so nothing done to this table changes it.
FALLOFFS: Mapping[str, float] = MappingProxyType(
    {"none": 0.0, "inverse_sqrt": 0.5, "inverse": 1.0}
)


def _number(value: Any, what: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (Real, np.integer, np.floating)
    ):
        raise TypeError(f"{what} is a number, not {value!r}.")
    found = float(value)
    if not math.isfinite(found):
        raise ValueError(f"{what} is finite, not {value!r}.")
    return found + 0.0


def _positive(value: Any, what: str) -> float:
    found = _number(value, what)
    if found <= 0:
        raise ValueError(f"{what} is above 0, not {value!r}.")
    return found


def _derived(value: float, what: str) -> float:
    """``value``, a number computed from a wave's declared ones, which must
    be finite and above 0 (too large or too small a declaration is refused).
    """
    if not (math.isfinite(value) and value > 0):
        raise ValueError(
            f"{what} comes to {value!r} from the numbers declared: a number"
            " finite and above 0 is needed; declare numbers nearer each other's scale."
        )
    return value


def _length(value: Any, what: str) -> float:
    """``value``, a length above 0 whose square is too (it divides)."""
    found = _positive(value, what)
    if found * found == 0:
        raise ValueError(f"{what} is too small: its square is 0, not {value!r}.")
    return found


def _rates(wavelength: float, frequency: float, what: str) -> None:
    """Refuse a wavelength and frequency whose wavenumber or angular
    frequency would not be finite.
    """
    _derived(TAU / wavelength, f"{what}'s wavenumber")
    _derived(TAU * frequency, f"{what}'s angular frequency")


def _point(value: Any, what: str) -> tuple[float, float, float]:
    """``value``, two or three finite numbers, as three."""
    array = np.asarray(value, dtype=float).ravel()
    if array.shape not in ((2,), (3,)) or not np.isfinite(array).all():
        raise ValueError(f"{what} is two or three finite numbers, not {value!r}.")
    found = np.zeros(3)
    found[: len(array)] = array
    x, y, z = (float(v) + 0.0 for v in found)
    return (x, y, z)


def _unit(value: Any, what: str) -> tuple[float, float, float]:
    """``value``, a vector that is not 0, scaled to length 1."""
    vector = np.array(_point(value, what))
    largest = float(np.max(np.abs(vector)))
    if largest == 0:
        raise ValueError(f"A {what} is a vector that is not 0.")
    # Scaled by its largest component first, so neither a huge vector
    # overflows nor a tiny one underflows on the way to length 1.
    vector = vector / largest
    x, y, z = (float(v) + 0.0 for v in vector / np.linalg.norm(vector))
    return (x, y, z)


def _name(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not _NAME.fullmatch(value):
        raise ValueError(
            "A wave's name is letters, digits, '_' and '-', one segment of a"
            f" quantity's name, not {value!r}."
        )
    return str(value)


def _declared(
    wavelength: Any, frequency: Any, speed: Any
) -> tuple[float, float, float]:
    """The wavelength, frequency and speed from two of them, or all three
    when they agree.
    """
    given = {
        "wavelength": wavelength,
        "frequency": frequency,
        "speed": speed,
    }
    numbers = {
        name: _positive(value, f"A wave's {name}")
        for name, value in given.items()
        if value is not None
    }
    if len(numbers) < 2:
        raise ValueError(
            "A wave is declared by two of wavelength, frequency and speed;"
            f" given {', '.join(numbers) or 'none'}."
        )
    if len(numbers) == 3:
        lam, f, v = numbers["wavelength"], numbers["frequency"], numbers["speed"]
        if not math.isclose(lam * f, v, rel_tol=1e-9):
            raise ValueError(
                f"A wave of wavelength {lam:g} and frequency {f:g} has speed"
                f" {lam * f:g}, not speed {v:g}: declare two of the three."
            )
    elif "speed" not in numbers:
        lam, f = numbers["wavelength"], numbers["frequency"]
        v = _derived(lam * f, "A wave's speed")
    elif "frequency" not in numbers:
        lam, v = numbers["wavelength"], numbers["speed"]
        f = _derived(v / lam, "A wave's frequency")
    else:
        f, v = numbers["frequency"], numbers["speed"]
        lam = _derived(v / f, "A wave's wavelength")
    _rates(lam, f, "A wave")
    return lam, f, v


def _pack(*numbers: float) -> bytes:
    return struct.pack(f"<{len(numbers)}d", *numbers)


def _named(name: str | None) -> bytes:
    return b"-" if name is None else b"+" + _text(name)


def _along(env: Mapping[str, Any], direction: tuple[float, ...]) -> Any:
    """Each position's coordinate along ``direction``."""
    dx, dy, dz = direction
    return env["X"] * dx + env["Y"] * dy + env["Z"] * dz


def _set(wave: Wave, **fields: Any) -> None:
    for name, value in fields.items():
        object.__setattr__(wave, name, value)


def _repr(wave: Wave, **shown: Any) -> str:
    parts = ", ".join(f"{k}={v!r}" for k, v in shown.items() if v is not None)
    return f"{type(wave).__name__}({parts})"


@_node
@dataclass(frozen=True, slots=True, init=False)
class PlaneWave(Wave):
    """A plane wave travelling along ``direction`` (see the module's docs).

    ``PlaneWave(wavelength=2, speed=1.5)``: crests 2 apart moving right at
    1.5 a second.
    """

    wavelength: float
    frequency: float
    speed: float
    direction: tuple[float, float, float]
    amplitude: float
    phase: float
    polarization: tuple[float, float, float] | None
    name: str | None
    rank: str

    def __init__(
        self,
        *,
        wavelength: float | None = None,
        frequency: float | None = None,
        speed: float | None = None,
        direction: Any = RIGHT,
        amplitude: float = 1.0,
        phase: float = 0.0,
        polarization: Any = None,
        name: str | None = None,
    ) -> None:
        lam, f, v = _declared(wavelength, frequency, speed)
        _set(
            self,
            wavelength=lam,
            frequency=f,
            speed=v,
            direction=_unit(direction, "direction"),
            amplitude=_number(amplitude, "An amplitude"),
            phase=_number(phase, "A phase"),
            polarization=(
                None if polarization is None else _unit(polarization, "polarization")
            ),
            name=_name(name),
            rank="scalar" if polarization is None else "vector",
        )

    @property
    def phase_speed(self) -> float:
        return self.speed

    @property
    def group_speed(self) -> float:
        return self.speed

    @property
    def peak_speed(self) -> float:
        return self.speed

    def _values(self, env: Mapping[str, Any]) -> np.ndarray:
        s = _along(env, self.direction)
        found = self.amplitude * np.cos(
            TAU / self.wavelength * s - TAU * self.frequency * env["T"] + self.phase
        )
        if self.polarization is None:
            return found
        return np.multiply.outer(found, np.array(self.polarization))

    def _bytes(self) -> bytes:
        numbers = (
            self.wavelength,
            self.frequency,
            self.speed,
            *self.direction,
            self.amplitude,
            self.phase,
        )
        polarized = (
            b"-" if self.polarization is None else b"+" + _pack(*self.polarization)
        )
        return _pack(*numbers) + polarized + _named(self.name)

    def _in_plane(self) -> bool:
        return self.direction[2] == 0 and (
            self.polarization is None or self.polarization[2] == 0
        )

    def __repr__(self) -> str:
        return _repr(
            self,
            wavelength=self.wavelength,
            frequency=self.frequency,
            speed=self.speed,
            direction=self.direction,
            amplitude=self.amplitude,
            phase=self.phase,
            polarization=self.polarization,
            name=self.name,
        )


@_node
@dataclass(frozen=True, slots=True, init=False)
class RadialWave(Wave):
    """A wave spreading from ``center`` (see the module's docs).

    ``RadialWave(center=LEFT, wavelength=0.5, frequency=2,
    falloff="inverse_sqrt")``: ripples on a surface from a point at the left.
    """

    wavelength: float
    frequency: float
    speed: float
    center: tuple[float, float, float]
    amplitude: float
    phase: float
    falloff: str
    core: float
    name: str | None
    rank: str
    #: The power of ``rho`` its amplitude falls as: ``falloff``'s, resolved
    #: when it is made.
    power: float

    def __init__(
        self,
        *,
        center: Any = ORIGIN,
        wavelength: float | None = None,
        frequency: float | None = None,
        speed: float | None = None,
        amplitude: float = 1.0,
        phase: float = 0.0,
        falloff: str = "none",
        core: float = 0.1,
        name: str | None = None,
    ) -> None:
        lam, f, v = _declared(wavelength, frequency, speed)
        if falloff not in FALLOFFS:
            raise ValueError(
                f"A wave from a point falls off as {', '.join(map(repr, FALLOFFS))},"
                f" not as falloff {falloff!r}."
            )
        _set(
            self,
            wavelength=lam,
            frequency=f,
            speed=v,
            center=_point(center, "A centre"),
            amplitude=_number(amplitude, "An amplitude"),
            phase=_number(phase, "A phase"),
            falloff=str(falloff),
            core=_length(core, "A wave's core"),
            name=_name(name),
            rank="scalar",
            power=float(FALLOFFS[falloff]),
        )

    @property
    def phase_speed(self) -> float:
        return self.speed

    @property
    def group_speed(self) -> float:
        return self.speed

    @property
    def peak_speed(self) -> float:
        """The speed of its phase fronts outward, by convention: with no
        falloff its crests move at it exactly; with a falloff the largest
        displacement along a ray moves only about at it, since the amplitude
        falls as the crest moves out.
        """
        return self.speed

    def _values(self, env: Mapping[str, Any]) -> np.ndarray:
        cx, cy, cz = self.center
        square = (env["X"] - cx) ** 2 + (env["Y"] - cy) ** 2 + (env["Z"] - cz) ** 2
        found = self.amplitude * np.cos(
            TAU / self.wavelength * np.sqrt(square)
            - TAU * self.frequency * env["T"]
            + self.phase
        )
        if self.power:
            found = found / (square + self.core**2) ** (self.power / 2)
        return found

    def _bytes(self) -> bytes:
        numbers = (
            self.wavelength,
            self.frequency,
            self.speed,
            *self.center,
            self.amplitude,
            self.phase,
            self.core,
            self.power,
        )
        return _pack(*numbers) + _text(self.falloff) + _named(self.name)

    def _in_plane(self) -> bool:
        return self.center[2] == 0

    def __repr__(self) -> str:
        return _repr(
            self,
            center=self.center,
            wavelength=self.wavelength,
            frequency=self.frequency,
            speed=self.speed,
            amplitude=self.amplitude,
            phase=self.phase,
            falloff=self.falloff,
            core=self.core,
            name=self.name,
        )


@_node
@dataclass(frozen=True, slots=True, init=False)
class StandingWave(Wave):
    """A standing wave along ``direction`` (see the module's docs): its
    nodes, where ``k s + phase`` is an odd multiple of pi / 2, stay still.

    ``StandingWave(wavelength=2, frequency=0.5, phase=-PI / 2)`` is
    ``sin(pi x) cos(pi t)``: nodes at every whole x, as a string held at 0
    and 1 sounds its first harmonic.
    """

    wavelength: float
    frequency: float
    direction: tuple[float, float, float]
    amplitude: float
    phase: float
    name: str | None
    rank: str

    def __init__(
        self,
        *,
        wavelength: float,
        frequency: float,
        direction: Any = RIGHT,
        amplitude: float = 1.0,
        phase: float = 0.0,
        name: str | None = None,
    ) -> None:
        lam, f, _ = _declared(wavelength, frequency, None)
        _set(
            self,
            wavelength=lam,
            frequency=f,
            direction=_unit(direction, "direction"),
            amplitude=_number(amplitude, "An amplitude"),
            phase=_number(phase, "A phase"),
            name=_name(name),
            rank="scalar",
        )

    @property
    def phase_speed(self) -> float:
        return self.wavelength * self.frequency

    @property
    def group_speed(self) -> float:
        return 0.0

    @property
    def peak_speed(self) -> float:
        return 0.0

    def _values(self, env: Mapping[str, Any]) -> np.ndarray:
        s = _along(env, self.direction)
        return (
            self.amplitude
            * np.cos(TAU / self.wavelength * s + self.phase)
            * np.cos(TAU * self.frequency * env["T"])
        )

    def _bytes(self) -> bytes:
        numbers = (
            self.wavelength,
            self.frequency,
            *self.direction,
            self.amplitude,
            self.phase,
        )
        return _pack(*numbers) + _named(self.name)

    def _in_plane(self) -> bool:
        return self.direction[2] == 0

    def __repr__(self) -> str:
        return _repr(
            self,
            wavelength=self.wavelength,
            frequency=self.frequency,
            direction=self.direction,
            amplitude=self.amplitude,
            phase=self.phase,
            name=self.name,
        )


@_node
@dataclass(frozen=True, slots=True, init=False)
class Packet(Wave):
    """A wave packet along ``direction`` (see the module's docs): its crests
    move at ``phase_speed``, its envelope, centred on ``center`` at time 0,
    at ``group_speed``.

    ``Packet(wavelength=0.5, phase_speed=2, group_speed=1, width=0.4)``.
    """

    wavelength: float
    phase_speed: float
    group_speed: float
    width: float
    direction: tuple[float, float, float]
    amplitude: float
    center: tuple[float, float, float]
    name: str | None
    rank: str
    #: Its carrier's frequency: its phase speed over its wavelength.
    frequency: float

    def __init__(
        self,
        *,
        wavelength: float,
        phase_speed: float,
        group_speed: float,
        width: float,
        direction: Any = RIGHT,
        amplitude: float = 1.0,
        center: Any = ORIGIN,
        name: str | None = None,
    ) -> None:
        _set(
            self,
            wavelength=_positive(wavelength, "A wave's wavelength"),
            phase_speed=_positive(phase_speed, "A packet's phase speed"),
            group_speed=_number(group_speed, "A packet's group speed"),
            width=_length(width, "A packet's width"),
            direction=_unit(direction, "direction"),
            amplitude=_number(amplitude, "An amplitude"),
            center=_point(center, "A centre"),
            name=_name(name),
            rank="scalar",
        )
        frequency = _derived(self.phase_speed / self.wavelength, "A packet's frequency")
        _rates(self.wavelength, frequency, "A packet")
        _set(self, frequency=frequency)

    @property
    def peak_speed(self) -> float:
        return self.group_speed

    @property
    def shortest_length(self) -> float:
        return min(self.wavelength, self.width)

    def _values(self, env: Mapping[str, Any]) -> np.ndarray:
        cx, cy, cz = self.center
        dx, dy, dz = self.direction
        s = (env["X"] - cx) * dx + (env["Y"] - cy) * dy + (env["Z"] - cz) * dz
        t = env["T"]
        envelope = np.exp(-((s - self.group_speed * t) ** 2) / (2 * self.width**2))
        return (
            self.amplitude
            * envelope
            * np.cos(TAU / self.wavelength * s - TAU * self.frequency * t)
        )

    def _bytes(self) -> bytes:
        numbers = (
            self.wavelength,
            self.phase_speed,
            self.group_speed,
            self.width,
            *self.direction,
            self.amplitude,
            *self.center,
        )
        return _pack(*numbers) + _named(self.name)

    def _in_plane(self) -> bool:
        return self.direction[2] == 0

    def __repr__(self) -> str:
        return _repr(
            self,
            wavelength=self.wavelength,
            phase_speed=self.phase_speed,
            group_speed=self.group_speed,
            width=self.width,
            direction=self.direction,
            amplitude=self.amplitude,
            center=self.center,
            name=self.name,
        )
