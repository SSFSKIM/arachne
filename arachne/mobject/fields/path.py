"""Trajectories: the path a point follows through a law, drawn up to the
scene's time.

A :class:`Trajectory` integrates, when it is made, the path of a point under
a law (:mod:`arachne.fields.law`) from a position and a velocity at source
time 0, over ``duration`` seconds of source time, ``steps_per_tick``
fourth-order Runge-Kutta steps a 60 Hz tick, into a table by tick of its
positions, velocities and the length travelled. At source time ``tau`` it
shows the path from its start to the last tick at or before ``tau``: between
each two ticks' points, the cubic curve tangent to the velocity at both.
Before source time 0 it holds its start point; past its duration it stays
whole. Nothing is integrated while a frame is drawn or a query answered.

A path that leaves the domain or the time of a source its law reads, or
whose state stops being finite, ends at the last tick it reached and stays
whole from there; :attr:`Trajectory.ended` says why and when.

A trajectory draws a law, not a source (its :attr:`~.FieldDrawing.source`
is ``None``), so it answers no point query: it has no channel. It reports, under ``field.``, ``field.time`` (``s``), the
source time shown, and at its tick ``field.position`` (``u``), the point,
``field.velocity`` (``u/s``), its velocity, and ``field.arc_length``
(``u``), the length drawn so far: in the law's own coordinates and per
second of source time, whatever its placement and its clock's rate.

It is on the scene's clock and in its place as every field drawing is
(:mod:`.drawing`): ``axes`` places it in their coordinates, a move composes
its placement, ``start``, ``rate`` and ``running`` are its clock.
"""

from __future__ import annotations

__all__ = ["Trajectory"]

import hashlib
import math
from collections.abc import Iterable, Mapping
from fractions import Fraction
from typing import Any, ClassVar

import numpy as np

from ... import quantities
from ...fields.clock import tick_time
from ...fields.law import Law, PathTable, integrate
from ...fields.source import exact_time
from ...quantities import At, PointRead, Quantity
from ...timeline.clock import TICK_RATE
from ..types.vectorized_mobject import VMobject
from ..values import FrozenPoints, adopt
from .drawing import (
    IDENTITY,
    FieldDrawing,
    PlacedPoints,
    _exact,
    _notice,
    _present,
    axes_place,
)


def _curve(table: PathTable) -> FrozenPoints:
    """The path's pieces, tick to tick, as cubic curves: each from one
    tick's point to the next, its handles a third of a tick's velocity from
    each, ``(4 * k, 3)`` for a table of ``k + 1`` ticks.
    """
    points = np.asarray(table.positions)
    handles = np.asarray(table.velocities) / (3 * TICK_RATE)
    pieces = np.stack(
        [points[:-1], points[:-1] + handles[:-1], points[1:] - handles[1:], points[1:]],
        axis=1,
    )
    return adopt(pieces.reshape(-1, 3), FrozenPoints)


class Trajectory(PlacedPoints, FieldDrawing, VMobject):
    """The path a point follows through ``law`` from ``position`` with
    ``velocity`` (two or three numbers each, in the law's coordinates),
    drawn up to its source time (see the module's docs).

    ``duration`` is how many seconds of source time the path is integrated
    for, in whole ticks; ``steps_per_tick`` the integration's steps in each.
    ``axes``, a 2D coordinate system, places the path in its coordinates;
    ``start`` and ``rate`` are its clock (``start=-duration`` shows it whole
    from the first). It is stroked as a :class:`VMobject` is (``color``,
    ``stroke_width``).

    ``Trajectory(Law(vec(-2 * VY, 2 * VX)), (0, 0), (1, 0), duration=4)``
    """

    #: Not content beyond the base's: the law is keyed by its digest
    #: (``_field_source_key``), and the table, the curve and the start point
    #: are derived from it and the sampling.
    _content_key_omits: ClassVar[frozenset[str]] = (
        FieldDrawing._content_key_omits
        | frozenset({"_field_law", "_field_path", "_field_curve", "_field_anchor"})
    )
    _morph_rule: ClassVar[str] = (
        "a trajectory morphs only into a trajectory of its own law, start and sampling"
    )

    _field_law: Law
    _field_path: PathTable
    _field_curve: FrozenPoints
    _field_anchor: FrozenPoints

    def __init__(
        self,
        law: Law,
        position: Any,
        velocity: Any,
        *,
        duration: float | Fraction,
        steps_per_tick: int = 4,
        axes: Any = None,
        start: float | Fraction = 0,
        rate: float | Fraction = 1,
        **kwargs: Any,
    ) -> None:
        if not isinstance(law, Law):
            raise TypeError(
                "A Trajectory follows a Law (arachne.fields.Law), not"
                f" {type(law).__name__}: a law gives the point's acceleration."
            )
        place = None if axes is None else axes_place(axes)
        ticks = math.floor(exact_time(duration, "A duration") * TICK_RATE)
        if ticks < 1:
            raise ValueError(
                "A trajectory lasts one tick of source time (1/60 s) or more, not"
                f" {duration!r}."
            )
        table = integrate(
            law, position, velocity, ticks=ticks, steps_per_tick=steps_per_tick
        )
        start = _exact(start, "A start")
        rate = _exact(rate, "A rate")
        if rate == 0:
            raise ValueError(
                "A rate is not 0: hold a drawing still with running = False."
            )
        super().__init__(**kwargs)
        first = np.asarray(table.positions)[0]
        now = _present()
        tick = Fraction(0) if now is None else tick_time(now)
        own = self.__dict__
        own["_field_source"] = None
        own["_field_source_key"] = law.key
        own["_field_law"] = law
        own["_field_sampling"] = (
            "trajectory",
            tuple(first.tolist()),
            tuple(np.asarray(table.velocities)[0].tolist()),
            ticks,
            table.steps_per_tick,
        )
        own["_field_start"] = start
        own["_field_rate"] = rate
        own["_field_running"] = True
        own["_field_driven"] = False
        own["_field_place"] = IDENTITY if place is None else place
        own["_field_time"] = rate * (tick - start)
        own["_field_shown"] = None
        own["_field_shown_key"] = None
        own["_field_path"] = table
        own["_field_curve"] = _curve(table)
        own["_field_anchor"] = adopt(
            np.repeat(first[np.newaxis], 4, axis=0), FrozenPoints
        )
        own["_field_made"] = True
        _notice(self)

    @property
    def law(self) -> Law:
        """The law the path follows."""
        return self._field_law

    @property
    def ended(self) -> tuple[str, Fraction] | None:
        """``None`` when the path was integrated for its whole duration;
        else why it stopped (``"domain"`` or ``"time"``: a source its law
        reads had no value there; ``"not_finite"``) and the source time of
        the last tick it reached.
        """
        return self._field_path.ended

    def _field_follow(self, tick: Fraction) -> None:
        """Show the source time of the scene tick ``tick`` (the driver's
        call); the time is written only when it changes.
        """
        own = self.__dict__
        shown = (
            self._field_source_time(tick) if self._field_running else self._field_time
        )
        if shown != self._field_time:
            own["_field_time"] = shown
        if not self._field_driven:
            own["_field_driven"] = True

    def _field_shape(self) -> np.ndarray:
        """The path from its start to the shown tick, in the law's
        coordinates; its start point alone before its first tick.
        """
        curve = self._field_curve
        drawn = min(max(math.floor(self._field_time * TICK_RATE), 0), len(curve) // 4)
        return self._field_anchor if drawn == 0 else curve[: 4 * drawn]

    def _morph_key(self) -> str:
        """Its law, start and sampling: a trajectory aligns, and so is
        transformed, only with a trajectory of the same.
        """
        digest = hashlib.blake2b(digest_size=16)
        digest.update(self._field_source_key)
        digest.update(repr(self._field_sampling).encode())
        return f"field Trajectory {digest.hexdigest()}"


def _the_tick(held: Mapping[str, Any]) -> int:
    """The table's row a trajectory shows: the last tick at or before its
    source time, within the path.
    """
    table: PathTable = held["_field_path"]
    time: Fraction = held["_field_time"]
    return min(max(math.floor(time * TICK_RATE), 0), len(table.positions) - 1)


def _no_channels(held: Mapping[str, Any]) -> Mapping[str, str]:
    return {}


def _no_value(
    held: Mapping[str, Any],
    at: At,
    channel: str,
    position: tuple[float, ...],
    space: str,
) -> PointRead:
    return PointRead("unknown", why="not_point_readable")


# A trajectory has no channel: every point query answers unknown.
quantities.point_source(Trajectory, channels=_no_channels, value_at=_no_value)


@quantities.provider(Trajectory)
def _trajectory_quantities(held: Mapping[str, Any], at: At) -> Iterable[Quantity]:
    table: PathTable = held["_field_path"]
    tick = _the_tick(held)
    return [
        Quantity("field.time", held["_field_time"], "s"),
        Quantity("field.position", tuple(map(float, table.positions[tick])), "u"),
        Quantity("field.velocity", tuple(map(float, table.velocities[tick])), "u/s"),
        Quantity("field.arc_length", float(table.lengths[tick]), "u"),
    ]
