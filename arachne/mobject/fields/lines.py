"""Field lines: a vector channel shown as the curves that follow it from
declared seeds.

A :class:`FieldLines` integrates, from each seed, the curve whose direction
is the source's vector there, at the shown source time, both ways (along
the vector and against it), by the classical fourth-order Runge-Kutta
method in steps of a fixed arc length ``step``. A line always ends; each
way stops

- at the edge of the source's domain (at the last point inside);
- where the vector's length falls under ``smallest``, or is not finite;
- where the direction turns back on itself within a step, as it does on
  reaching a point source or sink, which the line ends within a step of;
- after ``length`` of arc, in at most :data:`MAX_STEPS` steps;

and a line that returns to within a step of its seed is closed there, and
not traced the other way. The lines are integrated again whenever the shown
source time changes, for a channel that changes with time; nothing is
integrated while a frame is drawn but what the shown time asks for, once.

The lines are one derived path: a line a subpath of straight pieces between
the points of its integration, drawn in the drawing's stroke. A seed whose
line has no length holds a path of no extent there.
"""

from __future__ import annotations

__all__ = ["FieldLines"]

import functools
import math
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import numpy as np

from ...fields.source import Source
from ..types.vectorized_mobject import VMobject
from ..values import FrozenPoints, adopt
from .drawing import (
    FieldDrawing,
    PlacedPoints,
    axes_place,
    positive_number,
    straight_curves,
)

#: The most steps a line is traced each way: ``length / step`` is refused
#: above it, so a line's work, done again whenever its shown time changes,
#: stays bounded.
MAX_STEPS = 10_000


def steps_of(length: float, step: float) -> int:
    """How many steps trace ``length`` of arc in steps of ``step``, the
    last one shorter where it does not divide; a ``ValueError`` above
    :data:`MAX_STEPS`.
    """
    count = math.ceil(length / step * (1 - 1e-12))
    if count > MAX_STEPS:
        raise ValueError(
            f"A field line is traced in at most {MAX_STEPS} steps each way: a"
            f" length of {length:g} in steps of {step:g} takes {count}. Take a"
            f" step of {length / MAX_STEPS:g} or more, or a length of"
            f" {step * MAX_STEPS:g} or less."
        )
    return max(count, 1)


def _seeds(sampling: tuple[Any, ...]) -> np.ndarray:
    """The seeds of ``sampling``, ``(n, 3)``."""
    return np.array(sampling[1], dtype=np.float64).reshape(-1, 3)


def trace(
    source: Source,
    channel: str,
    seeds: np.ndarray,
    time: Fraction,
    *,
    length: float,
    step: float,
    smallest: float,
) -> list[np.ndarray]:
    """The field line through each of ``seeds`` (``(n, 3)``) of the vector
    ``channel`` of ``source`` at ``time``, as ``(m, 3)`` arrays of the points
    of its integration, from its end against the vector to its end along it
    (see the module's docs); a closed line ends on its first point.
    """
    count = len(seeds)
    # Each seed's line along the vector, then against it, integrated at once.
    signs = np.concatenate([np.ones(count), -np.ones(count)])[:, np.newaxis]
    positions = np.concatenate([seeds, seeds])
    alive = np.ones(2 * count, dtype=bool)
    closed = np.zeros(count, dtype=bool)
    traced: list[list[np.ndarray]] = [[np.array(point)] for point in positions]
    budget = steps_of(length, step)

    def direction(
        points: np.ndarray, sign: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        reading = source.read(channel, points, time)
        values = np.asarray(reading.values, dtype=np.float64)
        lengths = np.linalg.norm(values, axis=1)
        # A vector of no length has no direction, whatever ``smallest``.
        good = (
            reading.inside
            & np.isfinite(lengths)
            & (lengths >= smallest)
            & (lengths > 0)
        )
        safe = np.where(good, lengths, 1.0)[:, np.newaxis]
        return np.where(good[:, np.newaxis], values / safe * sign, 0.0), good

    for taken in range(1, budget + 1):
        if not alive.any():
            break
        h = step if taken < budget else length - (budget - 1) * step
        travelled = (taken - 1) * step + h
        which = np.flatnonzero(alive)
        p, sign = positions[which], signs[which]
        k1, g1 = direction(p, sign)
        k2, g2 = direction(p + h / 2 * k1, sign)
        k3, g3 = direction(p + h / 2 * k2, sign)
        k4, g4 = direction(p + h * k3, sign)
        moved = p + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        # Turning back within the step: a point source or sink.
        onward = np.einsum("ij,ij->i", k1, k4) > 0
        going = g1 & g2 & g3 & g4 & onward
        going &= source.contains(moved)
        for index, line, point in zip(which, going, moved, strict=True):
            if not line:
                alive[index] = False
                continue
            positions[index] = point
            traced[index].append(np.array(point))
            seed = index % count
            if (
                index < count
                and travelled > 2 * step
                and np.linalg.norm(point - seeds[seed]) < step
            ):
                traced[index].append(seeds[seed])
                closed[seed] = True
                alive[index] = False
                alive[index + count] = False
    found = []
    for seed in range(count):
        along = np.array(traced[seed])
        if closed[seed]:
            found.append(along)
            continue
        against = np.array(traced[seed + count])[::-1]
        found.append(np.concatenate([against, along[1:]]))
    return found


@functools.lru_cache(maxsize=4)
def _field_lines(
    source: Source,
    channel: str,
    sampling: tuple[Any, ...],
    time: Fraction,
) -> FrozenPoints:
    """The points of the lines of ``sampling`` through ``channel`` of
    ``source`` at ``time``, in the source's coordinates: each line a subpath
    of straight cubic pieces; a line of no length, a path of no extent at its
    seed.
    """
    _, _, length, step, smallest = sampling
    pieces = []
    for line in trace(
        source,
        channel,
        _seeds(sampling),
        time,
        length=length,
        step=step,
        smallest=smallest,
    ):
        if len(line) < 2:
            pieces.append(np.repeat(line[:1], 4, axis=0))
            continue
        pieces.append(straight_curves(line))
    return adopt(np.concatenate(pieces), FrozenPoints)


class FieldLines(PlacedPoints, FieldDrawing, VMobject):
    """A vector channel of a source in the plane, as the field lines through
    ``seeds`` (points in the source's coordinates; see the module's docs).

    ``length`` is the most arc a line is traced each way from its seed;
    ``step`` the arc of one step of its integration; ``smallest`` the
    vector length under which a line ends; ``axes``, a 2D coordinate system,
    places the seeds in its coordinates; ``start`` and ``rate`` are its clock
    from the first sample on. The lines are stroked as a :class:`VMobject`
    is (``color``, ``stroke_width``).

    ``FieldLines(Formula(dimension=2, e=vec(-Y, X)), "e", [(1, 0), (2, 0)])``
    """

    shows_ranks = ("vector",)

    def __init__(
        self,
        source: Source,
        channel: str,
        seeds: Sequence[Sequence[float]],
        *,
        length: float = 8.0,
        step: float = 0.02,
        smallest: float = 1e-6,
        axes: Any = None,
        start: float | Fraction = 0,
        rate: float | Fraction = 1,
        **kwargs: Any,
    ) -> None:
        place = None if axes is None else axes_place(axes)
        given = [tuple(float(c) for c in seed) for seed in seeds]
        if not given:
            raise ValueError("Field lines are traced from one seed or more.")
        held = []
        for seed in given:
            if len(seed) not in (2, 3) or not all(map(math.isfinite, seed)):
                raise ValueError(
                    f"A seed is two or three finite coordinates, not {seed!r}."
                )
            held.append((seed[0], seed[1], 0.0))
        length = positive_number(length, "A length")
        step = positive_number(step, "A step")
        steps_of(length, step)
        smallest = float(smallest)
        if not (math.isfinite(smallest) and smallest >= 0):
            raise ValueError(
                f"The smallest length is finite and 0 or more: {smallest!r}."
            )
        sampling = ("lines", tuple(held), length, step, smallest)
        super().__init__(**kwargs)
        self._init_field(
            source,
            channel,
            sampling=sampling,
            samples=(len(held),),
            spacing=(step,),
            place=place,
            start=start,
            rate=rate,
        )
        self._field_admit(_seeds(sampling))

    def _field_shape(self) -> np.ndarray:
        return _field_lines(
            self._field_shows(),
            self._field_channel,
            self._field_sampling,
            self._field_derived_at(),
        )
