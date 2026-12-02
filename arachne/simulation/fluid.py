"""A small incompressible flow in the plane, computed ahead and kept in the
record as a bake (:mod:`arachne.timeline.bake`).

A :class:`Fluid` declares a rectangular region of square cells, its four
sides (:class:`Wall`, :class:`Slip`, :class:`Inflow`, :class:`Outflow`), its
obstacles and its dye (C5.4.4's shape values, :mod:`.declaration`, or a
mobject's outline), a viscosity, a reference speed and length (the claim its
Reynolds number is read from), a start in motion, a lead and how long it
runs. The simulation crate's fluid (:class:`arachne_sim.Fluid`) computes it on
the 60 Hz tick; nothing of it is computed by scene code.

**A stay is computed whole as the fluid enters the scene, and sealed then.**
Where the scene tells the fluid it entered (``_scene_membership``), it bakes
every row of its declared duration in one call into the crate (its lead
first, which has no row) and seals the occurrence at once: from the tick of
the entry, ``duration * 60 + 1`` rows, closed, about no object (no binding).
A drawing reads the bake by scene time, so the occurrence covers ticks that
have not happened yet. Leaving the scene does not shorten a stay: an entry
at or before its last tick is the same stay, and one after it begins a new
stay of the same declared flow from its declared start, an occurrence of the
same content, which the run computes once (the record's
:attr:`~arachne.timeline.bake.Bakes.held` keeps it by the declaration's
digest with its reference length set aside, and the row count; fluids alike
but for that length share one set of rows, each occurrence with its own
declaration's digest). A fluid has no updater and makes no play ticked.
Outside a running recorder an entry does nothing; an entry whose instant is
not known (a change of the scene's mobjects during a play by another path
than the scene's methods) is refused.

**A bake is whole before the record sees it.** A flow whose state goes
non-finite, in its lead or its stay, is refused as it enters
(``sim.unstable``, signal ``flow_non_finite``, raised) and leaves the record
as it was, so no row of a record holds a NaN. A speed above the declared
``speed_limit`` at a cell's centre, or a cell whose outflows together cross
more than the whole cell in a solver step, at their summed speed
(``flow_speed``), and a divergence above the solver's
tolerance (``flow_divergence``) are kept in the occurrence at the row of the
tick they rose above it, and the lint reports them (:mod:`arachne.lint.bakes`);
one found in the lead, which has no row, is kept at row 0, once a signal,
with the largest value the lead saw, its ``tick`` the scene tick the lead's
moment stands for (``lead`` ticks before row 0's). Every ``tick`` of a
fluid's finding is a scene tick.

**What is refused where it is declared**, as raised findings: more cells
than the crate's ``CELL_LIMIT``, or a stay whose bake would take the
record's fluid contents past :data:`CONTENT_BOUND` (``sim.grid_limit``,
``which`` ``cells`` or ``bytes``; the second also where it enters, counted
over the fluid contents the record already holds, each once); a third
dimension, a free surface or a second fluid (``sim.flow_unsupported``). A
malformed argument is a :class:`ValueError`, the crate's refusals among
them, which are checked as each part is declared. A fluid's declaration is
closed once it first enters the scene.

**Its summaries**, under ``fluid.``, on the fluid's own mobject in
``state_at`` while it is in the scene, exact, read from the declaration:
``fluid.cell`` (``u``), ``fluid.viscosity`` (``u^2/s``), ``fluid.speed`` and
``fluid.length`` (the declared reference speed, ``u/s``, and length, ``u``)
and ``fluid.reynolds`` (``1``), their speed times length over viscosity.

**Its bake.** Channels ``velocity`` (``f32``, rows ``[nx, ny, 2]``, ``u/s``)
and ``dye`` (``f32``, rows ``[nx, ny]``, ``1``), each cell's value at its
centre (sample ``[i, j]`` at the first cell's centre plus ``(i, j)`` cells,
``i`` along x); the bytes the crate filled are kept as they are
(:meth:`~arachne.timeline.bake.Channel.adopt`), so a row is a view of them.

**Its source.** Once it has entered the scene, :attr:`Fluid.source` reads
its stay's bake as a gridded source (:class:`~arachne.fields.BakeSource`:
linear between cells' centres in space, and at a scene time the row of the
last tick at or before it), which the field drawings show and the point
query reads; the fluid draws nothing itself. Two pairs of ranges serve the
two ways a drawing samples: a picture samples at the centres of its own
cells, so over :attr:`~Fluid.x_range` and :attr:`~Fluid.y_range` (the
region's edges) with :attr:`~Fluid.cells` for its resolution it reads each
fluid cell at its centre; a drawing that samples at the ends of its box
(arrows from its corner) takes :attr:`~Fluid.inner_x_range` and
:attr:`~Fluid.inner_y_range`, the span between the outermost centres, where
a linear read has its values. A drawing shown past the stay's last tick is
refused: declare the duration the fluid is shown for.
"""

from __future__ import annotations

__all__ = [
    "CONTENT_BOUND",
    "Fluid",
    "FluidDeclaration",
    "Inflow",
    "Outflow",
    "Slip",
    "Wall",
    "build",
]

import dataclasses
import hashlib
import math
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from arachne import quantities
from arachne.fields import BakeSource, Grid
from arachne.lint.raised import RaisedFinding
from arachne.mobject.mobject import Mobject
from arachne.quantities import At, Quantity
from arachne.timeline import recorder as _recorder
from arachne.timeline.bake import (
    BakeContent,
    BakeFinding,
    BakeIdentity,
    BakeRef,
    Channel,
    bakes_of,
)
from arachne.timeline.clock import TICK_RATE

from . import stay
from .declaration import (
    BallShape,
    BoxShape,
    CapsuleShape,
    HullShape,
    _canonical,
    given_number,
    stored,
    stored_vector,
)

if TYPE_CHECKING:
    from fractions import Fraction

    from arachne.scene.scene import Scene

#: The bytes of fluid content a record holds at most, every distinct content
#: once: 1 GiB.
CONTENT_BOUND = 2**30
#: Bytes a cell a row: two velocity components and the dye, each ``f32``.
CELL_BYTES = 12
#: How near a whole number a count of cells or ticks is taken as one.
WHOLE = 1e-9

#: What an imported simulation is, for a refusal's fix.
IMPORTED = (
    "a simulation computed by another program and loaded as a cache"
    " (arachne.fields.CacheSource)"
)


# The sides


@dataclass(frozen=True)
class Wall:
    """A side nothing flows through and fluid does not slip along: at rest,
    or, with ``speed`` (u/s), moving along itself (a lid): along +y on the
    left and right sides, along +x on the bottom and top.
    """

    speed: float = 0.0


@dataclass(frozen=True)
class Slip:
    """A side nothing flows through and fluid slides along freely."""


@dataclass(frozen=True)
class Inflow:
    """A side fluid enters by at ``speed`` (u/s) across its whole length,
    carrying ``dye``: one value along the whole side, or bands
    ``(low, high, value)``, ``low`` and ``high`` along the side in scene
    units (y on the left and right sides, x on the bottom and top), a later
    band over an earlier one. Dye is a concentration, 0 or more.
    """

    speed: float
    dye: float | Sequence[tuple[float, float, float]] = 0.0


@dataclass(frozen=True)
class Outflow:
    """A side fluid leaves by, carrying out what the flow brings to it, as
    much as the inflows bring in; a face that draws fluid back brings no dye.
    """


#: Each side's name, in the crate's order.
SIDES = ("left", "right", "bottom", "top")

#: A fluid's source's channels: each the bake's channel of its name, its
#: rank and its unit.
CHANNELS = {"velocity": ("vector", "u/s"), "dye": ("scalar", "1")}


# What a fluid holds


@dataclass(frozen=True)
class FluidDeclaration:
    """Everything a fluid was given, every number stored once
    (:func:`~.declaration.stored`): the region (``cells``, ``cell``, its
    lower left corner ``origin`` and its edges), the viscosity, the
    reference speed and length, the speed limit, the four sides, the
    obstacles and dye regions (``(kind, size, position, angle)`` as the crate
    takes them, a dye region with its value), a start in motion (the x and
    y face velocities as little-endian ``f32`` bytes) and the lead and
    duration in ticks.
    """

    cells: tuple[int, int]
    cell: float
    origin: tuple[float, float]
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    viscosity: float
    speed: float
    length: float
    speed_limit: float
    sides: tuple[tuple[Any, ...], ...]
    obstacles: tuple[tuple[Any, ...], ...] = ()
    dye: tuple[tuple[Any, ...], ...] = ()
    velocity: tuple[bytes, bytes] | None = None
    lead: int = 0
    duration: int = 1

    @property
    def rows(self) -> int:
        """The rows of a stay: every tick of its duration, both ends."""
        return self.duration + 1

    @property
    def content_bytes(self) -> int:
        """The bytes of a stay's bake."""
        nx, ny = self.cells
        return self.rows * nx * ny * CELL_BYTES

    def digest(self) -> str:
        """A digest of everything the fluid was given, each number by its
        exact bits: the content a fluid's mobject keys as.
        """
        digest = hashlib.blake2b(digest_size=16)
        parts = list(_canonical(dataclasses.replace(self, velocity=None)))
        parts.append(b"velocity:" + (b"none" if self.velocity is None else b"faces"))
        parts.extend(self.velocity or ())
        for part in parts:
            digest.update(len(part).to_bytes(8, "big"))
            digest.update(part)
        return digest.hexdigest()


def build(declaration: FluidDeclaration) -> Any:
    """The crate's fluid for ``declaration``: every number in the stored
    type, as it was stored.
    """
    import arachne_sim

    f32 = np.float32

    def array(values: Sequence[float]) -> np.ndarray:
        return np.array(values, dtype=np.float32)

    def side(given: tuple[Any, ...]) -> tuple[Any, ...]:
        kind, *rest = given
        if kind == "wall":
            return ("wall", f32(rest[0]))
        if kind == "inflow":
            speed, bands = rest
            if not bands:
                return ("inflow", f32(speed))
            return ("inflow", f32(speed), array([x for band in bands for x in band]))
        return (kind,)

    def region(given: tuple[Any, ...]) -> tuple[Any, ...]:
        kind, size, position, angle = given[:4]
        return (kind, array(size), array(position), f32(angle))

    velocity = None
    if declaration.velocity is not None:
        us, vs = declaration.velocity
        velocity = (np.frombuffer(us, dtype="<f4"), np.frombuffer(vs, dtype="<f4"))
    return arachne_sim.Fluid(
        cells=declaration.cells,
        cell=f32(declaration.cell),
        origin=array(declaration.origin),
        viscosity=f32(declaration.viscosity),
        speed=f32(declaration.speed),
        length=f32(declaration.length),
        speed_limit=f32(declaration.speed_limit),
        sides=[side(given) for given in declaration.sides],
        obstacles=[region(given) for given in declaration.obstacles],
        dye=[(*region(given), f32(given[4])) for given in declaration.dye],
        velocity=velocity,
        lead=declaration.lead,
    )


def _require_extension() -> Any:
    try:
        import arachne_sim
    except ImportError as error:
        raise ImportError(
            "A Fluid needs the simulation crate, arachne_sim: install the"
            " engine's 'sim' extra (pip install 'arachne-engine[sim]')."
        ) from error
    return arachne_sim


class Fluid(Mobject):
    """An incompressible flow in the plane, of one fluid with one carried
    dye, computed by the simulation crate on the scene's 60 Hz tick and kept
    in the record as a bake for the ``duration`` it declares, from the tick
    it enters the scene.

    The region spans ``x_range`` and ``y_range`` (its edges, scene units) in
    square cells of side ``cell``: each span a whole number of cells, at most
    the crate's ``CELL_LIMIT`` cells in all. ``viscosity`` is the kinematic
    viscosity (u^2/s); ``speed`` and ``length`` are the reference speed and
    length the flow's Reynolds number ``speed * length / viscosity`` is
    declared by (they move no number of the flow). ``left``, ``right``,
    ``bottom`` and ``top`` are its sides, walls at rest by default.
    ``speed_limit`` (u/s, by default twice ``speed``) is the speed above
    which the flow is found unstable (``sim.unstable``): a tick's substeps
    are chosen for flows up to it. ``velocity`` starts the flow in motion:
    a function of ``(x, y)`` arrays returning the two components, called
    once here on the cells' faces, or the two face arrays (``(nx + 1) * ny``
    x velocities, ``nx * (ny + 1)`` y velocities, ``i`` along x first); by
    default the flow starts at rest. ``lead`` is seconds of flow computed
    before the stay's first row and not kept; a flow from rest brings its
    sides up to their speeds over the lead's first ticks (the crate's start
    ramp, cut to a shorter lead), so that it does not start all at once.
    ``duration`` is the stay's length in seconds; each a whole number of
    ticks.

    Declare its obstacles (:meth:`obstacle`) and dye (:meth:`dye`), then add
    it to the scene: it is computed there, whole. Its declaration is closed
    from then on. It draws nothing: what shows it is a field drawing of its
    :attr:`source`, made after it is added, and the mobjects a scene adds
    for its obstacles::

        flow = Fluid(
            (-6, 6),
            (-1.5, 1.5),
            cell=0.0625,
            viscosity=0.00390625,
            speed=1.0,
            length=0.5,
            duration=4,
            left=Inflow(1.0, dye=0.5),
            right=Outflow(),
        )
        self.add(flow)
        self.add(
            FieldPicture(
                flow.source, "dye", flow.x_range, flow.y_range, resolution=flow.cells
            ),
            FieldVectors(
                flow.source, "velocity", flow.inner_x_range, flow.inner_y_range
            ),
        )

    ``dimension``, ``free_surface`` and ``fluids`` exist to be refused by
    name (``sim.flow_unsupported``): the solver computes one fluid in two
    dimensions with no free surface. A flow it does not compute is made by
    another program and imported as a simulation (a cache).
    """

    #: Not content: the declaration (its digest, ``_declared``, is), the
    #: reference to its occurrence (the record's bakes key the stay) and the
    #: line of its first entry.
    _content_key_omits: ClassVar[frozenset[str]] = frozenset(
        {"_declaration", "_bake", "_entered"}
    )

    def __init__(
        self,
        x_range: Sequence[float],
        y_range: Sequence[float],
        *,
        cell: float,
        viscosity: float,
        speed: float,
        length: float,
        duration: float,
        lead: float = 0.0,
        left: Any = Wall(),
        right: Any = Wall(),
        bottom: Any = Wall(),
        top: Any = Wall(),
        speed_limit: float | None = None,
        velocity: Any = None,
        dimension: int = 2,
        free_surface: bool = False,
        fluids: int = 1,
        **kwargs: Any,
    ) -> None:
        _unsupported(dimension, free_surface, fluids, kwargs)
        crate = _require_extension()
        x = _range(x_range, "x_range")
        y = _range(y_range, "y_range")
        size = given_number(cell, "A fluid's cell")
        if size <= 0:
            raise ValueError(f"A fluid's cell is a positive length, not {cell!r}.")
        nx = _whole((x[1] - x[0]) / size, f"x_range's width over the cell {size!r}")
        ny = _whole((y[1] - y[0]) / size, f"y_range's height over the cell {size!r}")
        duration_ticks = _ticks(duration, "A fluid's duration")
        if duration_ticks < 1:
            raise ValueError(f"A fluid's duration is a tick or more, not {duration!r}.")
        rows = duration_ticks + 1
        if nx * ny > crate.CELL_LIMIT:
            _grid_limit("cells", nx * ny, rows, crate.CELL_LIMIT)
        if rows * nx * ny * CELL_BYTES > CONTENT_BOUND:
            _grid_limit("bytes", nx * ny, rows, CONTENT_BOUND)
        reference = stored(speed, "A fluid's speed")
        limit = (
            stored(2 * given_number(speed, "A fluid's speed"), "A fluid's speed_limit")
            if speed_limit is None
            else stored(speed_limit, "A fluid's speed_limit")
        )
        declared = FluidDeclaration(
            cells=(nx, ny),
            cell=stored(size, "A fluid's cell"),
            origin=(
                stored(x[0], "A fluid's x_range"),
                stored(y[0], "A fluid's y_range"),
            ),
            x_range=tuple(stored(v, "A fluid's x_range") for v in x),  # type: ignore[arg-type]
            y_range=tuple(stored(v, "A fluid's y_range") for v in y),  # type: ignore[arg-type]
            viscosity=stored(viscosity, "A fluid's viscosity"),
            speed=reference,
            length=stored(length, "A fluid's length"),
            speed_limit=limit,
            sides=tuple(
                _side(given, name, x, y)
                for given, name in zip((left, right, bottom, top), SIDES, strict=True)
            ),
            lead=_ticks(lead, "A fluid's lead"),
            duration=duration_ticks,
        )
        if velocity is not None:
            # The region and its sides are the crate's before a scene's
            # function is called on its faces.
            build(declared)
            declared = dataclasses.replace(
                declared, velocity=_start(velocity, x, y, size, nx, ny)
            )
        super().__init__(**kwargs)
        self._bake: BakeRef | None = None
        #: The scene line of the fluid's first entry; ``None`` before it.
        self._entered: str | None = None
        self._declare(declared)
        _take_membership_notice(self)

    def __deepcopy__(self, clone_from_id: dict[int, Any]) -> Fluid:
        """A copy is a fluid declared alike that never entered the scene."""
        copied = super().__deepcopy__(clone_from_id)
        copied._bake = None
        copied._entered = None
        _take_membership_notice(copied)
        return copied

    def _declare(self, declaration: FluidDeclaration) -> None:
        """Hold ``declaration``, once the crate takes it, and its digest as
        the fluid's content.
        """
        build(declaration)
        self._declaration = declaration
        #: The digest of the declaration: what a content key reads of it.
        self._declared = declaration.digest()

    def _scene_membership(
        self, scene: Scene, present: bool, at: Fraction | None
    ) -> None:
        """The scene's notice that the fluid entered or left its mobjects'
        family at ``at`` (``Scene._membership_changed``).
        """
        if present:
            _enter(self, scene, at)

    # What it was given

    @property
    def cells(self) -> tuple[int, int]:
        """The cell counts, ``(nx, ny)``."""
        return self._declaration.cells

    @property
    def cell(self) -> float:
        """The cell's side, as stored."""
        return self._declaration.cell

    @property
    def x_range(self) -> tuple[float, float]:
        """The region's edges along x: its lower edge and that edge plus its
        cells, as the solver computes them. A picture over these, one
        picture cell a fluid cell, samples each cell at its centre.
        """
        return self._edges(0)

    @property
    def y_range(self) -> tuple[float, float]:
        """The region's edges along y, as :attr:`x_range`'s along x."""
        return self._edges(1)

    @property
    def inner_x_range(self) -> tuple[float, float]:
        """The span along x between the outermost cells' centres: where the
        source has values (it reads linearly between centres), for a
        drawing that samples at the ends of its box.
        """
        domain = self._grid().domain("linear")
        return (domain.low[0], domain.high[0])

    @property
    def inner_y_range(self) -> tuple[float, float]:
        """The span along y between the outermost cells' centres, as
        :attr:`inner_x_range`'s along x.
        """
        domain = self._grid().domain("linear")
        return (domain.low[1], domain.high[1])

    @property
    def source(self) -> BakeSource:
        """The bake of the fluid's latest stay as a gridded source: its
        channels ``velocity`` (a vector, ``u/s``) and ``dye`` (``1``), a
        sample at each cell's centre, read linearly between centres in
        space and, at a scene time, from the row of the last tick at or
        before it. A fluid has one once it has entered the scene.
        """
        if self._bake is None:
            raise ValueError(
                "A fluid's source is the bake made as it enters the scene, and"
                " this one has not entered: add the fluid to the scene, then make"
                " its drawings."
            )
        return BakeSource(
            self._bake,
            self._grid(),
            {name: name for name in CHANNELS},
            units={name: unit for name, (_, unit) in CHANNELS.items()},
            interpolation="linear",
            ranks={name: rank for name, (rank, _) in CHANNELS.items()},
        )

    def _edges(self, axis: int) -> tuple[float, float]:
        declaration = self._declaration
        low = declaration.origin[axis]
        return (low, low + declaration.cells[axis] * declaration.cell)

    def _grid(self) -> Grid:
        """The cells' centres, a sample each: the first at the region's
        lower left corner plus half a cell.
        """
        declaration = self._declaration
        half = declaration.cell / 2
        return Grid(
            shape=declaration.cells,
            origin=tuple(low + half for low in declaration.origin),
            spacing=(declaration.cell, declaration.cell),
        )

    @property
    def reynolds(self) -> float:
        """The declared Reynolds number: speed times length over viscosity,
        from the stored numbers.
        """
        return _reynolds(self._declaration)

    def obstacle(self, shape: Any, *, at: Any = None) -> Fluid:
        """Declare an obstacle: a shape (:class:`BallShape`,
        :class:`BoxShape`, :class:`CapsuleShape`, :class:`HullShape`) centred
        at its ``at`` in scene units, or a mobject's outline (a ball for a
        circle, else the convex hull of its points) about its centre; ``at``,
        when given, places either there. A cell whose centre is inside it is
        solid; fluid does not slip along it. It touches no inflow or outflow
        side and covers at least one cell's centre. The fluid draws nothing
        of it.
        """
        self._closed("an obstacle")
        region = _region(shape, at, "An obstacle")
        self._declare(
            dataclasses.replace(
                self._declaration, obstacles=(*self._declaration.obstacles, region)
            )
        )
        return self

    def dye(self, shape: Any, *, value: float = 1.0, at: Any = None) -> Fluid:
        """Paint dye of ``value`` (a concentration, 0 or more) over a shape
        or a mobject's outline, as :meth:`obstacle` takes them, at the start;
        a later region over an earlier one.
        """
        self._closed("dye")
        region = _region(shape, at, "A dye region")
        what = "A dye region's value"
        painted = (*region, _concentration(stored(value, what), value, what))
        self._declare(
            dataclasses.replace(
                self._declaration, dye=(*self._declaration.dye, painted)
            )
        )
        return self

    def _closed(self, what: str) -> None:
        if self._entered is not None:
            raise ValueError(
                f"A fluid's declaration is closed once it enters the scene, as this"
                f" one did at {self._entered}: declare {what} before adding the"
                " fluid, or declare another fluid."
            )


def _take_membership_notice(fluid: Fluid) -> None:
    from arachne.scene.scene import _take_membership_notice as take

    take(fluid)


# The entry


@dataclass(frozen=True)
class _Baked:
    """What a run computed of one flow over a row count: its content, the
    one set of rows the record keeps of it, and the crate's findings as rows
    ``(row, kind, lead, value)``.
    """

    content: BakeContent
    findings: tuple[tuple[int, int, int, float], ...]


@dataclass(frozen=True)
class _FlowKey:
    """The key :class:`_Baked` is held by in the record's bakes: a flow's
    declaration digest with its reference length set aside (it moves no
    number of the flow and nothing the crate finds, only the Reynolds number
    the fluid declares), and its row count.
    """

    flow: str
    rows: int


@dataclass(frozen=True)
class _DeclaredKey:
    """The key a declaration's occurrence digest is held by: the fluid's
    declaration digest and its row count.
    """

    declared: str
    rows: int


class _Stay:
    """A fluid's last stay in a run: its occurrence and its last tick."""

    __slots__ = ("last_tick", "ordinal")

    def __init__(self, ordinal: int, last_tick: int) -> None:
        self.ordinal = ordinal
        self.last_tick = last_tick


def _enter(fluid: Fluid, scene: Scene, at: Fraction | None) -> None:
    """``fluid`` entered the family of ``scene``'s mobjects at ``at``: a
    new stay begins there unless one is still running, computed and sealed
    at once.
    """
    recorder = scene._arachne_timeline
    if recorder is not _recorder.running():
        return
    if at is None:
        raise ValueError(
            "A fluid entered the scene during a play other than through the"
            " scene's methods (a group's add, or an assignment to the scene's"
            " mobjects): the instant it did is not known, so neither is its stay."
            " Add it with Scene.add, or between plays."
        )
    record = recorder.ensure_record()
    bakes = bakes_of(record)
    tick = math.floor(at * TICK_RATE)
    found = bakes.held.get(fluid)
    if isinstance(found, _Stay) and tick <= found.last_tick:
        return
    if fluid._entered is None:
        fluid._entered = str(recorder.scene_line(sys._getframe(1)))
    declaration = fluid._declaration
    held = bakes.held
    key = _FlowKey(_flow_digest(declaration), declaration.rows)
    named = _DeclaredKey(fluid._declared, declaration.rows)
    baked = held.get(key)
    if not isinstance(baked, _Baked):
        _admit(held, declaration)
        baked, held[named] = _bake(declaration, tick, held)
        held[key] = baked
    digest = held.get(named)
    if not isinstance(digest, bytes):
        digest = held[named] = _occurrence_digest(
            build(declaration).declaration_bytes(), declaration.rows
        )
    ordinal = bakes.begin()
    occurrence = bakes.seal(
        ordinal,
        baked.content,
        first_tick=tick,
        closed=True,
        declaration=digest,
        findings=_findings(baked, tick, record.origin(fluid).id, declaration),
    )
    fluid._bake = BakeRef(ordinal)
    bakes.held[fluid] = _Stay(ordinal, occurrence.last_tick)


def _admit(held: Mapping[Any, Any], declaration: FluidDeclaration) -> None:
    """Refuse a new bake that would take the record's fluid contents, each
    distinct content once, past :data:`CONTENT_BOUND`.
    """
    contents = {
        baked.content.key: baked.content
        for baked in held.values()
        if isinstance(baked, _Baked)
    }
    holding = sum(
        sum(len(channel._data) for channel in content.channels.values())
        for content in contents.values()
    )
    total = holding + declaration.content_bytes
    if total > CONTENT_BOUND:
        nx, ny = declaration.cells
        _grid_limit(
            "bytes",
            nx * ny,
            declaration.rows,
            CONTENT_BOUND,
            total=total,
            holding=holding,
        )


def _flow_digest(declaration: FluidDeclaration) -> str:
    """The digest of what ``declaration`` computes: all of it but its
    reference length.
    """
    return dataclasses.replace(declaration, length=0.0).digest()


def _occurrence_digest(declared: bytes, rows: int) -> bytes:
    """The digest an occurrence holds of the crate's declaration bytes over
    ``rows`` rows from row 0, framed as a world's stay's is.
    """
    digest = hashlib.blake2b(digest_size=16)
    for part in (declared, f"window:0:{rows}".encode()):
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    return digest.digest()


def _bake(
    declaration: FluidDeclaration, tick: int, held: Mapping[Any, Any]
) -> tuple[_Baked, bytes]:
    """Compute a stay of ``declaration`` entering at the scene's ``tick``:
    what it computed, its content the one ``held`` already has when they are
    equal, and its occurrence digest; or a refusal when its state went
    non-finite.
    """
    import arachne_sim

    crate = build(declaration)
    rows = declaration.rows
    velocity, dye = crate.bake(rows)
    found = tuple(
        (int(row), int(kind), int(lead), float(value))
        for (row, kind, lead, _), value in zip(
            crate.findings().tolist(), crate.finding_values().tolist(), strict=True
        )
    )
    for row, kind, lead, _ in found:
        if kind == arachne_sim.FLOW_NON_FINITE:
            _refuse_non_finite(tick, row, lead, _ramping(declaration, row))
    nx, ny = declaration.cells
    producer, version, solver, solver_version, integrator, built, features = (
        crate.identity()
    )
    velocity_unit, dye_unit = crate.units()
    content = BakeContent(
        BakeIdentity(
            producer,
            version,
            solver,
            solver_version,
            integrator,
            built,
            tuple(features),
        ),
        rows,
        {
            "dye": Channel.adopt("f32", dye_unit, dye, (rows, nx, ny)),
            "velocity": Channel.adopt(
                "f32", velocity_unit, velocity, (rows, nx, ny, 2)
            ),
        },
    )
    for kept in held.values():
        if isinstance(kept, _Baked) and kept.content.key == content.key:
            content = kept.content
            break
    digest = _occurrence_digest(crate.declaration_bytes(), rows)
    return _Baked(content, found), digest


def _refuse_non_finite(
    tick: int, row: int, lead: int, start: tuple[int, int] | None
) -> None:
    """Refuse a stay entering at ``tick`` whose flow went non-finite at its
    ``row``, or ``lead`` ticks before its first row; ``start`` as
    :func:`_ramping` gives it.
    """
    at = tick + row - lead
    when = (
        f"in its lead, {lead} ticks before its first row (tick {tick})"
        if lead
        else f"at tick {at}, {row} ticks into its stay"
    )
    from arachne.lint.bakes import fix_line

    detail = {"tick": at, "signal": "flow_non_finite", "value": None, "limit": None}
    raise RaisedFinding(
        "sim.unstable",
        f"the fluid's flow went non-finite {when}: it left what the solver"
        " computes, and nothing of it is put in the record",
        detail=detail,
        fix=fix_line(detail, start),
    )


def start_from_rest(fluid: Mobject, row: int) -> tuple[int, int] | None:
    """For a finding of ``fluid`` at ``row`` of its stay: its lead and the
    crate's start ramp, in ticks, when the finding came in its start from
    rest (``_ramping``); ``None`` otherwise, or for a mobject that is no
    fluid.
    """
    return _ramping(fluid._declaration, row) if isinstance(fluid, Fluid) else None


def _ramping(declaration: FluidDeclaration, row: int) -> tuple[int, int] | None:
    """``(lead, ramp)`` when a finding at ``row`` of a stay of
    ``declaration`` came in its start from rest: the flow started at rest,
    its lead shorter than the crate's start ramp of ``ramp`` ticks (so the
    ramp was cut to the lead, or there was none), and the finding within the
    ramp's length of the flow's first tick (one of the lead's, kept at row
    0, or a stay's row less than the ramp less the lead). A longer lead held
    the whole ramp, which a still longer one would not lengthen.
    """
    import arachne_sim

    ramp = int(arachne_sim.START_RAMP)
    lead = declaration.lead
    if declaration.velocity is not None or lead + row >= ramp:
        return None
    return lead, ramp


def _findings(
    baked: _Baked, tick: int, ident: str, declaration: FluidDeclaration
) -> tuple[BakeFinding, ...]:
    """What the crate found, as a stay entering at ``tick`` holds it: at
    its rows, about the fluid ``ident``, each ``tick`` a scene tick.
    """
    import arachne_sim

    limits = {
        arachne_sim.FLOW_SPEED: ("flow_speed", declaration.speed_limit),
        arachne_sim.FLOW_DIVERGENCE: ("flow_divergence", float(arachne_sim.DIV_TOL)),
    }
    out = []
    for row, kind, lead, value in baked.findings:
        signal, limit = limits[kind]
        detail = {
            "tick": tick + row - lead,
            "signal": signal,
            "value": value if math.isfinite(value) else None,
            "limit": limit,
        }
        out.append(BakeFinding("sim.unstable", row, (ident,), detail))
    return tuple(out)


# Refusals and conversions


def _grid_limit(
    which: str,
    cells: int,
    rows: int,
    limit: int,
    *,
    total: int | None = None,
    holding: int = 0,
) -> None:
    size = rows * cells * CELL_BYTES
    if which == "cells":
        what = f"the fluid has {cells} cells, more than the solver's limit of {limit}"
    elif total is None:
        what = (
            f"the fluid's stay of {rows} rows of {cells} cells is {size} bytes of"
            f" bake, more than a record's fluids hold together ({limit} bytes)"
        )
    else:
        what = (
            f"the fluid's stay of {rows} rows of {cells} cells is {size} bytes of"
            f" bake, which with the {holding} bytes of the record's other fluids"
            f" takes them to {total}, more than they hold together ({limit} bytes)"
        )
    raise RaisedFinding(
        "sim.grid_limit",
        what,
        detail={
            "which": which,
            "cells": cells,
            "ticks": rows,
            "bytes": size if total is None else total,
            "limit": limit,
        },
    )


def _unsupported(
    dimension: Any, free_surface: Any, fluids: Any, kwargs: dict[str, Any]
) -> None:
    """Refuse, by name, what the solver does not compute."""
    feature = None
    third_range = kwargs.pop("z_range", None) is not None
    if dimension == 3 or third_range:
        feature = "three_dimensions"
    elif dimension != 2:
        raise ValueError(f"A fluid has 2 dimensions, not {dimension!r}.")
    elif free_surface:
        feature = "free_surface"
    elif isinstance(fluids, bool) or not isinstance(fluids, int) or fluids < 1:
        raise ValueError(f"A fluid's fluids is a count, 1, not {fluids!r}.")
    elif fluids > 1:
        feature = "second_fluid"
    if feature is None:
        return
    what = {
        "three_dimensions": "a flow in three dimensions",
        "free_surface": "a flow with a free surface",
        "second_fluid": "a flow of two fluids",
    }[feature]
    raise RaisedFinding(
        "sim.flow_unsupported",
        f"the solver computes one fluid in the plane with no free surface, not {what}",
        detail={"feature": feature},
    )


def _range(given: Any, what: str) -> tuple[float, float]:
    """A span the scene gives, two numbers, low then high, as Python floats."""
    try:
        values = [given_number(value, f"A fluid's {what}") for value in given]
    except TypeError:
        raise TypeError(f"A fluid's {what} is two numbers, not {given!r}.") from None
    if len(values) != 2 or not values[0] < values[1]:
        raise ValueError(
            f"A fluid's {what} is two numbers, the lower first, not {given!r}."
        )
    return values[0], values[1]


def _whole(count: float, what: str) -> int:
    """``count``, a number of cells, as the whole number it is."""
    near = round(count)
    if abs(count - near) > WHOLE or near < 1:
        raise ValueError(
            f"A fluid's region is a whole number of cells, one or more: {what} is"
            f" {count!r}."
        )
    return int(near)


def _ticks(seconds: Any, what: str) -> int:
    """``seconds``, a whole number of 60 Hz ticks, as that number."""
    given = given_number(seconds, what)
    count = given * TICK_RATE
    near = round(count)
    if abs(count - near) > WHOLE or near < 0:
        raise ValueError(
            f"{what} is a whole number of ticks (1/60 s), 0 or more, not {seconds!r}."
        )
    return int(near)


def _concentration(value: float, given: Any, what: str) -> float:
    """A stored dye ``value``, refused below 0: dye is a concentration."""
    if value < 0.0:
        raise ValueError(f"{what} is a concentration, 0 or more, not {given!r}.")
    return value


def _side(
    given: Any, name: str, x: tuple[float, float], y: tuple[float, float]
) -> tuple[Any, ...]:
    """The side ``name`` as the declaration holds it."""
    what = f"The fluid's {name} side"
    if isinstance(given, Wall):
        return ("wall", stored(given.speed, f"{what}'s speed"))
    if isinstance(given, Slip):
        return ("slip",)
    if isinstance(given, Outflow):
        return ("outflow",)
    if isinstance(given, Inflow):
        speed = stored(given.speed, f"{what}'s speed")
        along = y if name in ("left", "right") else x
        if isinstance(given.dye, (Sequence, np.ndarray)) and not isinstance(
            given.dye, str
        ):
            bands = []
            for band in given.dye:
                numbers = list(np.asarray(band, dtype=object).ravel())
                if len(numbers) != 3:
                    raise ValueError(
                        f"{what}'s dye bands are (low, high, value) each, not {band!r}."
                    )
                low, high, band_value = (
                    stored(n, f"{what}'s dye band") for n in numbers
                )
                band_value = _concentration(band_value, numbers[2], f"{what}'s dye")
                bands.append((low, high, band_value))
            return ("inflow", speed, tuple(bands))
        value = _concentration(
            stored(given.dye, f"{what}'s dye"), given.dye, f"{what}'s dye"
        )
        if value == 0.0:
            return ("inflow", speed, ())
        edges = tuple(stored(edge, f"{what}'s extent") for edge in along)
        return ("inflow", speed, ((*edges, value),))
    raise ValueError(
        f"{what} is a Wall, a Slip, an Inflow or an Outflow, not {given!r}."
    )


def _region(shape: Any, at: Any, what: str) -> tuple[Any, ...]:
    """A shape or a mobject's outline, where it is, as the crate takes it:
    ``(kind, size, position, angle)``.
    """
    if isinstance(shape, Mobject):
        shape, centre = _outline(shape, what)
        if at is None:
            at = centre
    if at is None:
        at = getattr(shape, "at", (0.0, 0.0))
    position = stored_vector(at, 2, f"{what}'s position")
    if isinstance(shape, BallShape):
        return ("ball", (stored(shape.radius, f"{what}'s radius"),), position, 0.0)
    if isinstance(shape, BoxShape):
        if shape.depth is not None:
            raise ValueError(f"{what} in a fluid is flat: a box with no depth.")
        size = tuple(
            stored(given_number(extent, f"{what}'s size") / 2, f"{what}'s size")
            for extent in (shape.width, shape.height)
        )
        return ("cuboid", size, position, stored(shape.angle, f"{what}'s angle"))
    if isinstance(shape, CapsuleShape):
        size = (
            stored(
                given_number(shape.length, f"{what}'s length") / 2, f"{what}'s length"
            ),
            stored(shape.radius, f"{what}'s radius"),
        )
        return ("capsule", size, position, stored(shape.angle, f"{what}'s angle"))
    if isinstance(shape, HullShape):
        points = np.asarray(shape.points, dtype=object)
        points = points.reshape(-1, points.shape[-1] if points.ndim > 1 else 2)
        flat = tuple(
            number
            for point in points
            for number in stored_vector(point, 2, f"{what}'s point")
        )
        if len(flat) < 6:
            raise ValueError(f"{what}'s convex hull takes at least 3 points.")
        return ("convex_hull", flat, position, 0.0)
    raise TypeError(
        f"{what} is a BallShape, BoxShape, CapsuleShape or HullShape, or a"
        f" mobject, not {shape!r}."
    )


def _outline(mobject: Mobject, what: str) -> tuple[Any, np.ndarray]:
    """The shape a mobject outlines, about its centre, and its centre: a
    ball for a circle that is round, else the convex hull of its points.

    A :class:`Circle` is round when the ends of all its curves lie at one
    distance from its centre, within a relative ``1e-6``, and that distance
    is its radius: an :class:`Ellipse`, or a circle stretched, is a
    :class:`Circle` too, and one turned by 45 degrees is as wide as it is
    high. Its curves' handles lie off the circle (a turned circle's reach
    past it), so only their ends are read.
    """
    from arachne.mobject.geometry.arc import Circle

    centre = np.asarray(mobject.get_center(), dtype=float)
    members = stay.drawn_members(mobject)
    if not members:
        raise ValueError(
            f"{what}'s mobject has no points to take an outline from: declare a"
            " shape instead."
        )
    own = [stay.own_points(member) for member in members]
    if isinstance(mobject, Circle):
        ends = np.concatenate([points[k::4] for points in own for k in (0, 3)])
        offsets = ends[:, :2] - centre[:2]
        distances = np.hypot(offsets[:, 0], offsets[:, 1])
        radius = float(distances.max())
        if radius > 0 and distances.min() >= (1 - 1e-6) * radius:
            return BallShape(radius), centre[:2]
    points = np.concatenate(own)
    return HullShape(points[:, :2] - centre[:2]), centre[:2]


def _start(
    velocity: Any,
    x: tuple[float, float],
    y: tuple[float, float],
    cell: float,
    nx: int,
    ny: int,
) -> tuple[bytes, bytes] | None:
    """A start in motion on the faces, as stored bytes: from a function of
    ``(x, y)`` arrays, called once, or from the two face arrays.
    """
    if velocity is None:
        return None
    sizes = ((nx + 1) * ny, nx * (ny + 1))
    if callable(velocity):
        ui, uj = np.meshgrid(np.arange(nx + 1), np.arange(ny), indexing="ij")
        vi, vj = np.meshgrid(np.arange(nx), np.arange(ny + 1), indexing="ij")
        xs = np.concatenate(
            [x[0] + ui.ravel() * cell, x[0] + (vi.ravel() + 0.5) * cell]
        )
        ys = np.concatenate(
            [y[0] + (uj.ravel() + 0.5) * cell, y[0] + vj.ravel() * cell]
        )
        found = velocity(xs, ys)
        try:
            us, vs = (
                np.broadcast_to(np.asarray(c, dtype=object), xs.shape) for c in found
            )
        except (TypeError, ValueError):
            raise ValueError(
                "A fluid's velocity function returns the two components at the"
                " points it is handed."
            ) from None
        faces = (us[: sizes[0]], vs[sizes[0] :])
    else:
        try:
            given_us, given_vs = velocity
        except (TypeError, ValueError):
            raise ValueError(
                "A fluid's velocity is a function of (x, y) or the two face arrays."
            ) from None
        faces = (
            np.asarray(given_us, dtype=object),
            np.asarray(given_vs, dtype=object),
        )
    out = []
    for values, size, axis in zip(faces, sizes, "xy", strict=True):
        if values.size != size:
            raise ValueError(
                f"A fluid of {nx} by {ny} cells has {size} {axis} face velocities,"
                f" not {values.size}."
            )
        numbers = [
            stored(v, f"A start in motion's {axis} velocity")
            for v in values.ravel().tolist()
        ]
        out.append(np.array(numbers, dtype="<f4").tobytes())
    return out[0], out[1]


# The summaries


def _reynolds(declaration: FluidDeclaration) -> float:
    return declaration.speed * declaration.length / declaration.viscosity


#: The units of the quantities a fluid declares beyond the simulation's.
UNITS = ("u", "u/s", "u^2/s")

quantities.register("fluid.", owner="arachne.simulation.fluid", units=UNITS)


@quantities.provider(Fluid)
def _fluid_quantities(held: Mapping[str, Any], at: At) -> tuple[Quantity, ...]:
    declaration: FluidDeclaration = held["_declaration"]
    return (
        Quantity("fluid.cell", declaration.cell, "u"),
        Quantity("fluid.viscosity", declaration.viscosity, "u^2/s"),
        Quantity("fluid.speed", declaration.speed, "u/s"),
        Quantity("fluid.length", declaration.length, "u"),
        Quantity("fluid.reynolds", _reynolds(declaration), "1"),
    )
