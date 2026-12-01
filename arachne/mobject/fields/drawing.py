"""The base of every field drawing: a source shown on the scene's clock, in
its place, answering the point query and its quantities.

A **field drawing** (:class:`FieldDrawing`) holds a source of
:mod:`arachne.fields`, the channel it shows, its sampling, and its clock:
``start``, ``rate`` and ``running``, from which its source time at scene
time ``t`` is ``rate * (tick(t) - start)`` (:mod:`arachne.fields.clock`).
What it records at every capture is small: the source by reference, the
source time it shows (``field.time``), whether its driver has run on it, its
placement, and, for a source that reads a bake, the shown tick's rows, which
its driver puts on it because a frame is drawn with no record in reach. Its
geometry is derived from those when it is read, never stored.

**Its place.** A drawing shows its source over a region of the source's own
coordinates and puts that picture into the scene through its
**placement**, an affine map kept as the images of the origin and the three
unit points. ``shift``, ``scale``, ``rotate``, ``stretch``,
``apply_matrix`` and ``move_to`` compose it, on the drawing or on any group
holding it, and a transform interpolates it with the animation's own path
function, so a move is never undone when the geometry is derived again. A
change that is not affine (``apply_function``, ``Create``, a transform into
another object) is refused by name. Axes, when given, are the first
placement.

**Its clock.** A drawing outside any scene shows its source at the scene
time it was made at (its declared start, when no scene runs). In a scene its
driver gives it the source time of each instant it runs at; stopping it
(``running = False``) records the source time it stopped at, and starting it
again continues from there, by moving ``start``. A change to ``running``,
``start`` or ``rate`` takes effect at the tick it is made. A drawing of a
bake runs on scene time: ``start`` 0 and ``rate`` 1, any other refused.

**The point query** (:func:`arachne.quantities.point_source`) is registered
here once, for every drawing: a position in ``scene`` space is taken back
through the placement the capture holds, one in ``grid`` space is a
position in the source's own grid (a source with no grid answers
``unknown``), and the source is read at the source time of the request's
tick, or, for a drawing held still or one its driver has not yet run on, at
the time its capture shows. Its quantities, under the prefix ``field.``,
are ``field.time`` (``s``), the source time the picture is of, and
``field.samples`` (``1``) and ``field.spacing`` (``u``), its sampling; for
a formula whose channel holds waves (:mod:`arachne.fields.waves`), each
wave's declared ``phase_speed``, ``group_speed`` and ``peak_speed``
(``u/s``), ``wavelength`` (``u``) and ``frequency`` (``1/s``): as they
stand for one wave, and as ``field.<wave>.phase_speed`` and so on for
several, a wave named as it was given or ``w`` and its place among the
channel's waves. A sum has no speed of its own.

A drawing of a cache (:class:`~arachne.fields.cache.CacheSource`) also
reports the cache's own ``cache.`` quantities, and one that would show the
cache at a time its steps do not cover is refused as ``cache.too_short``.
"""

from __future__ import annotations

__all__ = ["FieldDrawing", "PlacedPoints"]

import hashlib
import math
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from ... import quantities
from ...fields.cache import CacheSource
from ...fields.clock import hold_field, tick_time
from ...fields.expr import Formula
from ...fields.gridded import BakeSource
from ...fields.source import GriddedSource, Source, checked_source, plain_value
from ...quantities import At, PointRead, Quantity
from ...timeline.clock import TICK_RATE, exact
from ..mobject import Mobject, morph_refusal
from ..values import FrozenPoints, adopt

if TYPE_CHECKING:
    from typing import Self

    from ...scene.scene import Scene
    from ...timeline.bake import Bakes

#: The prefix of the drawings' quantities.
PREFIX = "field."
quantities.register(
    PREFIX, owner="arachne.mobject.fields", units=("s", "u", "1", "u/s", "1/s")
)

#: The placement that leaves a source's coordinates as the scene's.
IDENTITY = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
)
IDENTITY.flags.writeable = False

_NO_POINTS = adopt(np.zeros((0, 3)), FrozenPoints)


def _read_only(array: Any) -> np.ndarray:
    found = np.array(array, dtype=np.float64)
    found.flags.writeable = False
    return found


def place_points(
    place: tuple[float, ...] | np.ndarray, points: np.ndarray
) -> np.ndarray:
    """``points`` in a source's coordinates, put in the scene by ``place``
    (the images of the origin and the unit points, ``(4, 3)``).
    """
    refs = np.asarray(place, dtype=np.float64).reshape(4, 3)
    return refs[0] + np.asarray(points) @ (refs[1:] - refs[0])


def unplace_point(place: np.ndarray, point: np.ndarray) -> np.ndarray | None:
    """The source position ``place`` puts at the scene point ``point``, or
    ``None`` where the placement is flat (a scale by 0).
    """
    refs = np.asarray(place, dtype=np.float64).reshape(4, 3)
    linear = refs[1:] - refs[0]
    if abs(np.linalg.det(linear)) < 1e-12:
        return None
    return np.linalg.solve(linear.T, np.asarray(point, dtype=np.float64) - refs[0])


def axes_place(axes: Any) -> np.ndarray:
    """The placement a 2D coordinate system gives: its coordinates are the
    source's. Axes that do not place linearly (a logarithmic scale) are
    refused, and so is a :class:`~.ThreeDAxes`.
    """
    from ..graphing.coordinate_systems import ThreeDAxes

    if isinstance(axes, ThreeDAxes):
        raise TypeError(
            "A field drawing in the plane is not placed on ThreeDAxes: place it on"
            " 2D axes, or leave out axes."
        )
    origin = np.asarray(axes.coords_to_point(0, 0), dtype=float)
    across = np.asarray(axes.coords_to_point(1, 0), dtype=float)
    upward = np.asarray(axes.coords_to_point(0, 1), dtype=float)
    refs = np.array([origin, across, upward, origin + np.array([0.0, 0.0, 1.0])])
    for probe in ((3.0, -2.0), (-1.5, 2.5)):
        given = np.asarray(axes.coords_to_point(*probe), dtype=float)
        if not np.allclose(place_points(refs, [[*probe, 0.0]])[0], given, atol=1e-9):
            raise ValueError(
                "These axes do not place coordinates linearly (a logarithmic"
                " scale): a field drawing is placed by an affine map."
            )
    return _read_only(refs)


# The checks every drawing makes of what it is given


def field_range(values: Sequence[float], name: str) -> tuple[float, float]:
    """``values``, a ``(low, high)`` pair of finite numbers, low below high."""
    pair = list(values)
    if len(pair) != 2:
        raise ValueError(f"{name} is a (low, high) pair: {pair}.")
    low, high = float(pair[0]), float(pair[1])
    if not (math.isfinite(low) and math.isfinite(high) and low < high):
        raise ValueError(f"{name} runs from low to high: {pair}.")
    return low, high


def positive_number(value: Any, name: str) -> float:
    """``value``, a finite number above 0."""
    found = float(value)
    if not (math.isfinite(found) and found > 0):
        raise ValueError(f"{name} is a finite number above 0, not {value!r}.")
    return found


#: Per record's bakes, the rows resolved for a drawing, by the source's key
#: and the tick: every drawing of one bake at one tick (an arrows' bands, a
#: copy) holds the one value, resolved once. A sealed stay's rows never
#: change, so an entry is never stale; the oldest go past ``_RESOLVED_KEPT``.
_RESOLVED: weakref.WeakKeyDictionary[Any, dict[tuple[bytes, int], Source]] = (
    weakref.WeakKeyDictionary()
)
_RESOLVED_KEPT = 64


def _resolved(source: Source, time: Fraction, bakes: Bakes) -> Source:
    """``source.resolved(time, bakes)``, shared by every drawing that asks."""
    held = _RESOLVED.setdefault(bakes, {})
    key = (source.key, math.floor(time * TICK_RATE))
    found = held.get(key)
    if found is None:
        found = source.resolved(time, bakes)
        if len(held) >= _RESOLVED_KEPT:
            del held[next(iter(held))]
        held[key] = found
    return found


def fixed_coloring(coloring: Any, values: Callable[[], np.ndarray | None]) -> Any:
    """``coloring``, a :class:`~.ScaleColoring`, with its range fixed: one
    whose colours carry their values, or that has a range, as it is; else
    over the least and greatest finite values ``values()`` gives (a range of
    one value widened by a half either way). With no value to fix it from,
    a ``ValueError`` asks for a range.
    """
    from ..three_d.coloring import ScaleColoring

    if not isinstance(coloring, ScaleColoring):
        raise TypeError(
            f"A field drawing is coloured by a ScaleColoring, not {coloring!r}."
        )
    if coloring.scale[0][1] is not None or coloring.range is not None:
        return coloring
    found = values()
    finite = None if found is None else found[np.isfinite(found)]
    if finite is None or not len(finite):
        raise ValueError(
            "The colouring has no range, and the source has no value to fix one"
            " from where the drawing is made: give the ScaleColoring a range."
        )
    low, high = float(finite.min()), float(finite.max())
    if low == high:
        low, high = low - 0.5, high + 0.5
    return ScaleColoring(
        tuple(color for color, _ in coloring.scale),
        range=(low, high),
        jumps=coloring.jumps,
    )


def coloring_span(coloring: Any) -> tuple[float, float]:
    """The least and greatest value a fixed colouring spreads its scale over."""
    given = [value for _, value in coloring.scale]
    if given[0] is not None:
        return (float(given[0]), float(given[-1]))
    low, high = coloring.range
    return (float(low), float(high))


def _present() -> Fraction | None:
    """The running scene's present instant, or ``None`` when none runs."""
    from ...timeline.recorder import running

    recorder = running()
    return None if recorder is None else recorder.scene.time


def _running_bakes() -> Bakes | None:
    from ...timeline.recorder import running

    recorder = running()
    return None if recorder is None else recorder.ensure_record().bakes


def _exact(value: Any, what: str) -> Fraction:
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        raise TypeError(f"{what} is a number, not {value!r}.")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{what} is finite, not {value!r}.")
    return exact(value)


class FieldDrawing:
    """The base every field drawing mixes in, before its mobject class (see
    the module's docs). Its attributes are recorded state; the public ones
    read them: :attr:`source`, :attr:`channel`, :attr:`start`, :attr:`rate`,
    :attr:`running`, :attr:`time` (the source time shown) and
    :attr:`placement`.
    """

    #: Not content: the source and the bake's rows are keyed by their digests
    #: (``_field_source_key``, ``_field_shown_key``), and whether the driver
    #: has run on the drawing changes what a query reads, not the picture.
    _content_key_omits: ClassVar[frozenset[str]] = frozenset(
        {"_field_source", "_field_shown", "_field_driven"}
    )
    #: The words a refused morph uses of the kind of object this is.
    _morph_rule: ClassVar[str] = (
        "a field drawing morphs only into a drawing of its own source, channel"
        " and sampling"
    )
    #: The ranks a drawing of this class shows, and the dimension of source.
    shows_ranks: ClassVar[tuple[str, ...]] = ("scalar", "vector")
    shows_dimension: ClassVar[int] = 2

    # The recorded state, set in each instance's own attributes.
    _field_source: Source
    _field_source_key: bytes
    _field_channel: str
    _field_sampling: tuple[Any, ...]
    _field_samples: tuple[int, ...]
    _field_spacing: tuple[float, ...]
    _field_start: Fraction
    _field_rate: Fraction
    _field_running: bool
    _field_driven: bool
    _field_place: np.ndarray
    _field_time: Fraction
    _field_shown: Any
    _field_shown_key: bytes | None

    def _init_field(
        self,
        source: Any,
        channel: str,
        *,
        sampling: tuple[Any, ...],
        samples: tuple[int, ...],
        spacing: tuple[float, ...],
        place: np.ndarray | None = None,
        start: Any = 0,
        rate: Any = 1,
    ) -> None:
        """Hold ``source`` and ``channel``, checked, with the drawing's
        sampling, on a clock (``start``, ``rate``) read at the scene's
        present instant, before anything is sampled.
        """
        source = checked_source(source, f"A {type(self).__name__}")
        start = _exact(start, "A start")
        rate = _exact(rate, "A rate")
        if rate == 0:
            raise ValueError(
                "A rate is not 0: hold a drawing still with running = False."
            )
        if isinstance(source, BakeSource) and (start != 0 or rate != 1):
            raise ValueError(
                "A drawing of a bake runs on scene time: its start is 0 and its rate 1."
            )
        spec = source.channels().get(channel)
        if spec is None:
            raise ValueError(
                f"The source has no channel {channel!r}; its channels are"
                f" {', '.join(map(repr, source.channels()))}."
            )
        if spec.rank not in self.shows_ranks:
            raise ValueError(
                f"A {type(self).__name__} shows a {' or '.join(self.shows_ranks)}"
                f" channel; {channel!r} is a {spec.rank}."
            )
        if source.dimension != self.shows_dimension:
            raise ValueError(
                f"A {type(self).__name__} shows a source in the plane; this one is"
                f" in space (dimension {source.dimension})."
            )
        now = _present()
        own = self.__dict__
        own["_field_source"] = source
        own["_field_source_key"] = source.key
        own["_field_channel"] = str(channel)
        own["_field_sampling"] = sampling
        own["_field_samples"] = tuple(int(n) for n in samples)
        own["_field_spacing"] = tuple(float(s) for s in spacing)
        own["_field_start"] = start
        own["_field_rate"] = rate
        own["_field_running"] = True
        own["_field_driven"] = False
        own["_field_place"] = IDENTITY if place is None else place
        tick = Fraction(0) if now is None else tick_time(now)
        own["_field_time"] = rate * (tick - start)
        own["_field_shown"] = None
        own["_field_shown_key"] = None
        bakes = _running_bakes() if source.needs_bakes() else None
        self._field_within_span(own["_field_time"], bakes)
        self._field_resolve(bakes)
        own["_field_made"] = True
        _notice(self)

    # What it holds

    @property
    def source(self) -> Source:
        """The source the drawing shows."""
        return self._field_source

    @property
    def channel(self) -> str:
        """The channel of the source the drawing shows."""
        return self._field_channel

    @property
    def time(self) -> Fraction:
        """The source time the drawing shows (``field.time``)."""
        return self._field_time

    @property
    def placement(self) -> np.ndarray:
        """The affine map from the source's coordinates to the scene's, as a
        read-only ``(3, 4)`` matrix ``[L | o]``: a source position ``p`` is
        put at ``L @ p + o``.
        """
        refs = np.asarray(self._field_place)
        found = np.column_stack([(refs[1:] - refs[0]).T, refs[0]])
        found.flags.writeable = False
        return found

    # The clock

    @property
    def start(self) -> Fraction:
        """The scene time at which source time is 0, while the drawing runs."""
        return self._field_start

    @start.setter
    def start(self, value: float | Fraction) -> None:
        start = _exact(value, "A start")
        self._field_set_clock(start=start)

    @property
    def rate(self) -> Fraction:
        """Source seconds a scene second."""
        return self._field_rate

    @rate.setter
    def rate(self, value: float | Fraction) -> None:
        rate = _exact(value, "A rate")
        if rate == 0:
            raise ValueError(
                "A rate is not 0: hold a drawing still with running = False."
            )
        self._field_set_clock(rate=rate)

    @property
    def running(self) -> bool:
        """Whether the drawing's source time moves with the scene's."""
        return self._field_running

    @running.setter
    def running(self, value: bool) -> None:
        self._field_set_clock(running=bool(value))

    def _field_set_clock(self, **changes: Any) -> None:
        """Change the clock of every field drawing of the family, at the
        tick the change is made.
        """
        now = _present()
        tick = None if now is None else tick_time(now)
        for member in _drawings(self):
            member._field_change(tick, **changes)

    def _field_change(
        self,
        tick: Fraction | None,
        *,
        start: Fraction | None = None,
        rate: Fraction | None = None,
        running: bool | None = None,
    ) -> None:
        baked = isinstance(self._field_source, BakeSource)
        if baked and (
            (start is not None and start != 0) or (rate is not None and rate != 1)
        ):
            raise ValueError(
                "A drawing of a bake runs on scene time: its start is 0 and its rate 1."
            )
        own = self.__dict__
        if running is not None and running != self._field_running:
            if not running:
                if tick is not None and self._field_driven:
                    own["_field_time"] = self._field_source_time(tick)
                own["_field_running"] = False
            else:
                if not baked and tick is not None:
                    # Continue from the time it stopped at.
                    own["_field_start"] = tick - self._field_time / self._field_rate
                own["_field_running"] = True
        if start is not None:
            own["_field_start"] = start
        if rate is not None:
            own["_field_rate"] = rate
        if tick is not None and self._field_driven:
            self._field_follow(tick)

    def _field_source_time(self, tick: Fraction) -> Fraction:
        """The source time at the scene tick ``tick`` while running."""
        return self._field_rate * (tick - self._field_start)

    def _field_follow(self, tick: Fraction) -> None:
        """Show the source time of the scene tick ``tick`` (the driver's
        call): the time is written only when it changes, and a bake's rows
        when the shown tick changes, or the first time.
        """
        own = self.__dict__
        source = self._field_source
        running = self._field_running
        shown = self._field_source_time(tick) if running else self._field_time
        bakes = _running_bakes() if source.needs_bakes() else None
        self._field_within_span(shown, bakes)
        if shown != self._field_time:
            own["_field_time"] = shown
        if not self._field_driven:
            own["_field_driven"] = True
        self._field_resolve(bakes)
        self._field_settle()

    def _field_within_span(self, shown: Fraction, bakes: Bakes | None) -> None:
        """Refuse to show the source at a source time outside its range."""
        source = self._field_source
        if source.needs_bakes() and bakes is None:
            return
        span = source.span(bakes)
        if span is not None and not span[0] <= shown <= span[1]:
            if isinstance(source, CacheSource):
                raise source.too_short(shown, _present(), self)
            raise ValueError(
                f"A {type(self).__name__} shows its source at source time"
                f" {float(shown):g} s, outside the source's range"
                f" {float(span[0]):g} s to {float(span[1]):g} s: a source"
                " brought in later takes start=, the scene time at which its"
                " source time is 0."
            )

    def _field_resolve(self, bakes: Bakes | None) -> None:
        """Put the shown tick's rows on the drawing, for a source that reads
        a bake, when they are not those it holds.
        """
        source = self._field_source
        if not source.needs_bakes() or bakes is None:
            return
        tick = math.floor(self._field_time * TICK_RATE)
        held = self._field_shown
        if held is not None and held.tick == tick:
            return
        rows = _resolved(source, self._field_time, bakes)
        own = self.__dict__
        own["_field_shown"] = rows
        own["_field_shown_key"] = rows.key

    def _field_settle(self) -> None:
        """What a drawing does after its time is set: nothing, unless it has
        no points of its own (:class:`~.vectors.FieldVectors`).
        """

    def _field_shows(self) -> Source:
        """The source the picture reads: the bake's rows on the drawing, or
        the source itself.
        """
        shown = self._field_shown
        return self._field_source if shown is None else shown

    # In the scene

    def _scene_membership(
        self, scene: Scene, present: bool, at: Fraction | None
    ) -> None:
        """The scene's notice that the drawing entered or left its family:
        entering, it is held by the scene's field driver and shown at once
        at the scene's tick; leaving, let go, and read as held until it runs
        again.
        """
        if present:
            hold_field(scene, self)
            self._field_follow(tick_time(scene.time))
            return
        from ...fields.clock import field_driver

        driver = field_driver(scene)
        if driver is not None:
            driver.let_go(self)
        self.__dict__["_field_driven"] = False

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        copied: Self = super().__deepcopy__(memo)  # type: ignore[misc]
        copied.__dict__["_field_driven"] = False
        _notice(copied)
        return copied

    # Morphing

    def _morph_key(self) -> str:
        """Its source, channel and sampling: a field drawing aligns, and so
        is transformed, only with a drawing of the same.
        """
        digest = hashlib.blake2b(digest_size=16)
        digest.update(self._field_source_key)
        digest.update(self._field_channel.encode())
        digest.update(repr(self._field_sampling).encode())
        return f"field {type(self).__name__} {digest.hexdigest()}"

    def _field_same(self, other: Mobject) -> FieldDrawing:
        if isinstance(other, FieldDrawing) and other._morph_key() == self._morph_key():
            return other
        raise morph_refusal(self, other)  # type: ignore[arg-type]


def _notice(drawing: Any) -> None:
    from ...scene.scene import _take_membership_notice

    _take_membership_notice(drawing)


def _drawings(mobject: Any) -> list[FieldDrawing]:
    """The field drawings of ``mobject``'s family, ``mobject`` first."""
    found: list[FieldDrawing] = []
    seen: set[int] = set()
    stack = [mobject]
    while stack:
        member = stack.pop()
        if id(member) in seen:
            continue
        seen.add(id(member))
        if isinstance(member, FieldDrawing):
            found.append(member)
        stack.extend(reversed(member.__dict__.get("submobjects", ())))
    return found


class PlacedPoints:
    """What a field drawing with points of its own mixes in, before its
    mobject class: its points derived from its recorded state (by
    :meth:`_field_shape`, in the source's coordinates) and put in the scene
    by its placement, which every affine move composes.
    """

    _field_place: np.ndarray

    def _field_shape(self) -> np.ndarray:
        """The drawing's points in the source's coordinates, at its shown
        time (read-only).
        """
        raise NotImplementedError

    # Mobject's points setter and its in-house writers assign _points, which
    # lands here: a field drawing's points are derived, never assigned.
    @property
    def _points(self) -> FrozenPoints:
        try:
            place = self._field_place
        except AttributeError:
            return _NO_POINTS
        return _placed(self._field_shape(), place)

    @_points.setter
    def _points(self, value: Any) -> None:
        if not self.__dict__.get("_field_made"):
            return
        raise ValueError(
            f"A {type(self).__name__}'s points are its source's, drawn in its place:"
            " it moves by shift, scale, rotate, stretch, apply_matrix and move_to,"
            " and a change that is not affine (apply_function, Create, a"
            " transform into another object) is refused. Fade it in or out, or"
            " move it."
        )

    def reset_points(self) -> Self:
        return self

    def generate_points(self) -> Self:
        return self

    def _placeable(self) -> bool:
        return bool(self.__dict__.get("_field_made"))

    def _place(self, linear: np.ndarray | None, offset: np.ndarray) -> None:
        """Compose the placement with ``points @ linear + offset``."""
        place = np.asarray(self._field_place)
        if linear is not None:
            place = place * linear if linear.ndim == 1 else place @ linear
        self.__dict__["_field_place"] = _read_only(place + offset)

    def stretch(
        self,
        factor: float,
        dim: int,
        *,
        about_point: Any = None,
        about_edge: Any = None,
    ) -> Self:
        """As :meth:`Mobject.stretch`, composing the placement."""
        linear = np.ones(3)
        linear[dim] = factor
        linear.flags.writeable = False

        def stretched(points: np.ndarray) -> np.ndarray:
            points = np.array(points)
            points[:, dim] *= factor
            return points

        self._map_about_point(stretched, linear, about_point, about_edge)  # type: ignore[attr-defined]
        return self

    def apply_matrix(
        self, matrix: Any, *, about_point: Any = None, about_edge: Any = None
    ) -> Self:
        """As :meth:`Mobject.apply_matrix`, composing the placement."""
        if about_point is None and about_edge is None:
            about_point = np.zeros(3)
        full = np.identity(3)
        given = np.array(matrix, dtype=np.float64)
        full[: given.shape[0], : given.shape[1]] = given
        linear = np.array(full.T)
        linear.flags.writeable = False
        self._map_about_point(  # type: ignore[attr-defined]
            lambda points: np.dot(points, full.T), linear, about_point, about_edge
        )
        return self

    def interpolate(
        self, mobject1: Mobject, mobject2: Mobject, alpha: float, path_func: Any = None
    ) -> Self:
        """The placement between ``mobject1``'s and ``mobject2``'s along
        ``path_func``, and the style between theirs; the source time is the
        driver's.
        """
        from ...utils.paths import straight_path

        start = self._field_same(mobject1)  # type: ignore[attr-defined]
        end = self._field_same(mobject2)  # type: ignore[attr-defined]
        path = path_func if path_func is not None else straight_path()
        moved = path(
            np.asarray(start._field_place), np.asarray(end._field_place), alpha
        )
        self.__dict__["_field_place"] = _read_only(moved)
        self.interpolate_color(mobject1, mobject2, alpha)  # type: ignore[attr-defined]
        return self

    def _take_points(self, mobject: Mobject) -> None:
        self.__dict__["_field_place"] = self._field_same(mobject)._field_place  # type: ignore[attr-defined]

    def align_points(self, mobject: Mobject) -> Self:
        # Points are derived; a transform interpolates the placement.
        return self

    def align_points_with_larger(self, larger_mobject: Mobject) -> Self:
        return self


def _placed(shape: np.ndarray, place: np.ndarray) -> FrozenPoints:
    return adopt(place_points(place, shape), FrozenPoints)


# The point query and the quantities


def _point_channels(held: Mapping[str, Any]) -> Mapping[str, str]:
    source: Source = held["_field_source"]
    return {name: spec.unit for name, spec in source.channels().items()}


def _point_value(
    held: Mapping[str, Any],
    at: At,
    channel: str,
    position: tuple[float, ...],
    space: str,
) -> PointRead:
    source: Source = held["_field_source"]
    if held["_field_running"] and held["_field_driven"]:
        time = held["_field_rate"] * (
            Fraction(at.tick, TICK_RATE) - held["_field_start"]
        )
    else:
        time = held["_field_time"]
    point = np.zeros(3)
    given = np.asarray(position, dtype=np.float64)[:3]
    point[: len(given)] = given
    if space == "grid":
        if not isinstance(source, GriddedSource):
            return PointRead("unknown", why="not_point_readable")
        found: np.ndarray | None = np.array(
            source.grid.from_grid(point[: source.grid.dimension])
        )
    else:
        found = unplace_point(held["_field_place"], point)
    if found is None:
        return PointRead("outside", why="domain")
    reading = source.read(channel, found[np.newaxis], time, bakes=at.bakes, cells=True)
    if reading.time_outside:
        return PointRead("outside", why="time")
    if not reading.inside[0]:
        return PointRead("outside", why="domain")
    return PointRead(
        "value",
        plain_value(reading.values[0]),
        interpolation=reading.how,
        cells=reading.cells[0],
    )


quantities.point_source(FieldDrawing, channels=_point_channels, value_at=_point_value)


@quantities.provider(FieldDrawing)
def _field_quantities(held: Mapping[str, Any], at: At) -> Iterable[Quantity]:
    found = [
        Quantity("field.time", held["_field_time"], "s"),
        Quantity("field.samples", held["_field_samples"], "1"),
        Quantity("field.spacing", held["_field_spacing"], "u"),
    ]
    source: Source = held["_field_source"]
    if isinstance(source, CacheSource):
        found += source.summaries(held["_field_time"])
    if isinstance(source, Formula):
        waves = source.waves(held["_field_channel"])
        for name, wave in waves:
            # One wave's names stand as they are; several are each named.
            prefix = PREFIX if len(waves) == 1 else f"{PREFIX}{name}."
            found += [
                Quantity(prefix + "phase_speed", wave.phase_speed, "u/s"),
                Quantity(prefix + "group_speed", wave.group_speed, "u/s"),
                Quantity(prefix + "peak_speed", wave.peak_speed, "u/s"),
                Quantity(prefix + "wavelength", wave.wavelength, "u"),
                Quantity(prefix + "frequency", wave.frequency, "1/s"),
            ]
    return found
