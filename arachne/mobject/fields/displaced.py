"""A base object moved by a source: a line displaced, or a row of marks.

A :class:`Displaced` takes a base object in the plane and shows it moved,
at each shown time, by its source's value: a scalar channel's along
``direction`` (a unit vector), a vector channel's by the vector itself,
each times ``scale``. It keeps the base object's style and structure; the
base object itself is left as it is.

- **A line** (a base with points of its own and no submobjects, as a
  :class:`~.Line` with curves inserted, a :class:`~.ParametricFunction` or
  a polyline) moves each of its anchors by the value there, and joins them
  by straight lines in the value: a handle moves by the anchors'
  displacements, mixed as its place on its curve. Its samples are its
  anchors.
- **A row of marks** (a base whose submobjects are separate marks, as a
  :class:`~.VGroup` of :class:`~.Dot`) moves each mark rigidly by the value
  at its own centre, so no mark changes its shape. Its samples are the
  marks' centres.

At a sample the displacement is the source's value there exactly. Between
the samples of a line, the value shown departs from the source's by at most
:attr:`Displaced.bound`, which is stated only where it is true: for a line
whose curves are straight, each handle within a millionth of its curve's
length of its third, showing a sum of one or more plain travelling or
standing waves (amplitudes ``A_i``, wavelengths ``L_i``),
``sum(A_i * (1 - cos(pi * h / L_i))) + 3/4 * e * sum(2 * pi * A_i / L_i)``
for samples at most ``h`` apart and handles at most ``e`` from their
thirds: the first term the error of a mix of the two anchors' values along
the straight curve, the second what a point's distance from its even place
adds, at the waves' steepest. For anything else (a packet, a wave from a
point, a product, a formula with no wave, a constant, a curved base, a row
of marks) it is ``None``.

**Its base**: a line is a vectorized object with points and no
submobjects; a row is a group whose every mark is a leaf with points or a
group of such marks. A member with both points and submobjects, or a group
with neither, is refused by name: what moving it whole would mean is not
settled. A value that is not finite where a sample is read is refused
before it moves anything.

A displaced line is one derived path, the drawing itself; a row's members
mirror the base's family, each member with points a derived path, fixed
when the drawing is made. The record keeps their shown time, not their
points.
"""

from __future__ import annotations

__all__ = ["Displaced"]

import functools
import hashlib
import math
from fractions import Fraction
from typing import Any, cast

import numpy as np

from ...constants import UP
from ...fields.source import Source
from ..mobject import Mobject
from ..types.vectorized_mobject import VGroup, VMobject
from .drawing import FieldDrawing, PlacedPoints, derived, finite_values

#: Where a curve's four points sit along it: each the share of the curve's
#: end anchor's displacement it takes.
_SHARES = np.array([0.0, 1 / 3, 2 / 3, 1.0])


def _rows(data: bytes) -> np.ndarray:
    """The ``(n, 3)`` points ``data`` holds, read-only."""
    return np.frombuffer(data, dtype=np.float64).reshape(-1, 3)


@functools.lru_cache(maxsize=8)
def _displacements(
    source: Source,
    channel: str,
    positions: bytes,
    time: Fraction,
    along: tuple[float, float, float] | None,
    scale: float,
) -> np.ndarray:
    """The displacement ``channel`` of ``source`` gives at each of
    ``positions`` at ``time``: its value times ``scale``, along ``along`` for
    a scalar, ``(n, 3)``, read-only.
    """
    rows = _rows(positions)
    values = finite_values(
        source.read(channel, rows, time).values,
        rows,
        drawing="A Displaced",
        channel=channel,
    )
    if along is None:
        found = scale * values
    else:
        found = scale * np.multiply.outer(values, np.array(along))
    found = np.array(found, dtype=np.float64)
    found.flags.writeable = False
    return found


def _anchors(points: np.ndarray) -> np.ndarray:
    """Each cubic curve's two anchors, in turn, ``(2 * curves, 3)``."""
    return points.reshape(-1, 4, 3)[:, [0, 3]].reshape(-1, 3)


#: How far, as a share of its curve's length, a handle may be from its
#: third for the curve to count as evenly parametrised.
_EVEN = 1e-6


def _uneven(points: np.ndarray) -> float | None:
    """The most a handle of ``points``' cubic curves is from its curve's
    third, where every handle is within :data:`_EVEN` of its curve's length
    of it (so the curves are straight and evenly parametrised, up to that);
    else ``None``. Measured on each curve against its own length, so a
    curve far from the origin is held to what it is, not to its distance.
    """
    curves = points.reshape(-1, 4, 3)
    start, end = curves[:, 0], curves[:, 3]
    thirds = (
        start[:, np.newaxis]
        + _SHARES[np.newaxis, :, np.newaxis] * (end - start)[:, np.newaxis]
    )
    off = np.linalg.norm(curves - thirds, axis=2).max(axis=1)
    lengths = np.linalg.norm(end - start, axis=1)
    if not (off <= _EVEN * lengths).all():
        return None
    return float(off.max())


def _gap(positions: np.ndarray) -> float:
    """The most two neighbouring samples are apart."""
    if len(positions) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(positions, axis=0), axis=1).max())


def _moved_shape(drawing: Any) -> np.ndarray:
    """The points of ``drawing`` (a :class:`Displaced` line, or a member of
    a row's mark) at its shown time, in the source's coordinates.
    """
    positions, along, scale, mark = drawing._field_moved_by
    moves = derived(
        drawing,
        _displacements,
        drawing._field_shows(),
        drawing._field_channel,
        positions,
        drawing._field_derived_at(),
        along,
        scale,
    )
    rest = _rows(drawing._field_rest)
    if mark is not None:
        return rest + moves[mark]
    ends = moves.reshape(-1, 2, 3)
    shares = _SHARES[np.newaxis, :, np.newaxis]
    curves = ends[:, :1] * (1 - shares) + ends[:, 1:] * shares
    return rest + curves.reshape(-1, 3)


class Displaced(PlacedPoints, FieldDrawing, VGroup):
    """``base``, a line or a row of marks in the plane, moved by ``channel``
    of ``source`` (see the module's docs): along ``direction`` for a scalar
    channel, by the vector for a vector channel, each times ``scale``;
    ``start`` and ``rate`` are its clock from the first sample on.

    ``Displaced(Line(4 * LEFT, 4 * RIGHT).insert_n_curves(199), Formula(dimension=2, h=PlaneWave(wavelength=2, speed=1)), "h", scale=0.5)``
    """

    _field_bound: float | None
    #: A line's own points at rest, and what moves them; a row has none.
    _field_rest: bytes | None
    _field_moved_by: tuple[Any, ...] | None

    def __init__(
        self,
        base: Mobject,
        source: Source,
        channel: str,
        *,
        direction: Any = UP,
        scale: float = 1.0,
        start: float | Fraction = 0,
        rate: float | Fraction = 1,
        **kwargs: Any,
    ) -> None:
        scale = float(scale)
        if not math.isfinite(scale) or scale == 0:
            raise ValueError(f"A scale is a finite number other than 0, not {scale!r}.")
        given = np.asarray(direction, dtype=np.float64).reshape(-1)
        unit = np.zeros(3)
        unit[: min(3, len(given))] = given[:3]
        size = float(np.linalg.norm(unit))
        if not math.isfinite(size) or size == 0 or unit[2] != 0:
            raise ValueError(
                f"A direction is a vector in the plane other than 0, not {direction!r}."
            )
        unit = unit / size
        if isinstance(base, FieldDrawing):
            raise TypeError("A Displaced moves a base object, not a field drawing.")
        if not isinstance(base, VMobject):
            raise TypeError(
                f"A Displaced moves a vectorized object; a {type(base).__name__} is"
                " not one."
            )
        own_points = len(base.points) > 0
        if own_points and not base.submobjects:
            kind = "line"
            line = np.array(base.points, dtype=np.float64)
            positions = _anchors(line)
        elif not own_points and base.submobjects:
            kind = "marks"
            for mark in base.submobjects:
                _check_mark(mark)
            positions = np.array(
                [mark.get_center() for mark in base.submobjects], dtype=np.float64
            )
        else:
            raise ValueError(
                "A Displaced moves a line (an object with points and no"
                " submobjects) or a row of marks (a group of them, each moved"
                f" whole); this {type(base).__name__} is neither: it has"
                f" {'points and submobjects' if own_points else 'neither'}."
            )
        positions = np.array(positions)
        positions[:, 2] = 0.0
        data = positions.tobytes()
        super().__init__(**kwargs)
        own = self.__dict__
        own["_field_rest"] = None
        own["_field_moved_by"] = None
        self._init_field(
            source,
            channel,
            sampling=("displaced", kind, data, tuple(unit), scale),
            samples=(len(np.unique(positions, axis=0)),),
            spacing=(_gap(positions),),
            start=start,
            rate=rate,
        )
        self._field_admit(positions)
        spec = self._field_source.channels()[channel]
        along = tuple(float(c) for c in unit) if spec.rank == "scalar" else None
        if kind == "line":
            # One member: the drawing's own points are the line's.
            self.match_style(base, family=False)
            self.z_index = base.z_index
            own["_field_rest"] = line.tobytes()
            own["_field_moved_by"] = (data, along, scale, None)
            bound = None
            waves = self._field_source.plain_waves(channel)
            off = _uneven(line)
            if waves and off is not None:
                h = _gap(positions)
                bound = float(
                    sum(a * (1 - math.cos(math.pi * h / lam)) for a, lam in waves)
                    + 0.75 * off * sum(2 * math.pi * a / lam for a, lam in waves)
                )
        else:
            self.add(
                *(
                    _mirror(self, mark, data, along, scale, index)
                    for index, mark in enumerate(base.submobjects)
                )
            )
            bound = None
        self.__dict__["_field_bound"] = bound

    @property
    def bound(self) -> float | None:
        """The most the value a line shows between two samples departs from
        its source's, in the channel's unit, where a bound is true; else
        ``None`` (see the module's docs).
        """
        return self._field_bound

    def _field_shape(self) -> np.ndarray:
        if self._field_rest is None:
            return np.zeros((0, 3))
        return _moved_shape(self)

    def _field_settle(self) -> None:
        """A row, with no points of its own, takes its placement from its
        first member that has points.
        """
        if self._field_rest is not None:
            return
        for member in self.get_family()[1:]:
            if isinstance(member, _Moved):
                place = member._field_place
                if place is not self._field_place:
                    self.__dict__["_field_place"] = place
                return


def _check_mark(mobject: Mobject) -> None:
    """Refuse, by name, a mark of a row that is not a vectorized leaf with
    points or a group of such marks.
    """
    name = type(mobject).__name__
    if not isinstance(mobject, VMobject):
        raise TypeError(f"A Displaced row is of vectorized marks; a {name} is not one.")
    has_points = len(mobject.points) > 0
    if has_points and mobject.submobjects:
        raise ValueError(
            f"A Displaced row's mark is a leaf with points or a group of marks;"
            f" this {name} has points and submobjects both. Put its points and"
            " its submobjects side by side in a VGroup."
        )
    if not has_points and not mobject.submobjects:
        raise ValueError(
            f"A Displaced row's mark is a leaf with points or a group of marks;"
            f" this {name} is an empty group, with neither. Leave it out of the row."
        )
    for child in mobject.submobjects:
        _check_mark(child)


def _mirror(
    of: Displaced,
    mobject: Mobject,
    positions: bytes,
    along: tuple[float, ...] | None,
    scale: float,
    index: int,
) -> VMobject:
    """``mobject``, a mark of the row or a member of one (checked by
    :func:`_check_mark`), as the drawing's members: a leaf's points moved
    whole by the mark ``index``'s displacement, a group's members likewise,
    in a group.
    """
    if not mobject.submobjects:
        return _Moved(
            of,
            cast(VMobject, mobject),
            np.array(mobject.points).tobytes(),
            positions,
            along,
            scale,
            index,
        )
    return VGroup(
        *(
            _mirror(of, child, positions, along, scale, index)
            for child in mobject.submobjects
        )
    )


class _Moved(PlacedPoints, FieldDrawing, VMobject):
    """One member with points of a row's mark, moved whole by its mark's
    value.
    """

    _field_part = True
    _field_rest: bytes
    _field_moved_by: tuple[Any, ...]

    def __init__(
        self,
        of: Displaced,
        base: VMobject,
        rest: bytes,
        positions: bytes,
        along: tuple[float, ...] | None,
        scale: float,
        mark: int,
    ) -> None:
        super().__init__()
        self.match_style(base, family=False)
        self.z_index = base.z_index
        own = self.__dict__
        own["_field_rest"] = rest
        own["_field_moved_by"] = (positions, along, scale, mark)
        self._init_field(
            of._field_source,
            of._field_channel,
            sampling=of._field_sampling,
            samples=of._field_samples,
            spacing=of._field_spacing,
            place=of._field_place,
            start=of._field_start,
            rate=of._field_rate,
        )

    def _field_shape(self) -> np.ndarray:
        return _moved_shape(self)

    def _morph_key(self) -> str:
        digest = hashlib.blake2b(self._field_rest, digest_size=8).hexdigest()
        return f"{super()._morph_key()} member {digest} {self._field_moved_by[3]}"
