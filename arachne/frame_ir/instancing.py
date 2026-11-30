"""Instancing: runs of like leaves sent to a core drawer as ``instances``
records.

A run is a stretch of the draw order, nothing else drawn inside it, whose
leaves repeat a group of ``k`` leaves (``k`` from 1 to :data:`MOST_PARTS`;
an arrow is a shaft and a tip) and agree, place by place in the group, on
everything but where they are and their fill and stroke colours: one
prototype shape, one paint block. It becomes one ``instances`` record at the
run's place in the order. Member ``i`` draws prototype ``i % k`` (XF 1.7's
``parts`` beyond the first), at its own placement, in its own colours, and
ties as the run's ``i``-th leaf did, so the core draws the bytes the run's
leaves draw as records of the same shapes and placements
(``core/tests/instances.rs``).

Leaves of one shape (one content key) batch as they are: the prototype is
their shape, their placements their own (the identity, or a record's
``place``). Others are **factored** (:mod:`.affine`): CE builds each arrow of
a field from scratch, so arrows of different lengths and directions share no
key. A small path's points are written as its canonical shape, emitted on its
own fine grid, placed by an affine of its own; leaves whose canonical shapes
are one shape batch with it for prototype, each at its affine. A leaf is
factored only when that shape, placed as the core places it, stands within
:data:`.affine.RECONSTRUCTION` scene units of its points; the snap then moves
each placement as it moves any (:mod:`.canonical`), so a factored run draws
within the parity tolerance of its leaves, not byte for byte, and a run is
factored only in a family of at least :data:`FEWEST_FACTORED_GROUPS` groups:
two squares of different sizes stay records of their own.

What an instances record cannot carry keeps its leaves as records: a path
whose miter joins are decided on its points as made (XF 1.4's ``joins``,
:func:`.canonical.path_joins`), a record a display's sub-frame names, and,
in a frame that draws a camera-facing label, a leaf of another source than
its run's (the core reads each surface's sheet from its record's source).

Only a core drawer reads ``instances`` records: :class:`Instancing` turns
the deltas a :class:`~.extract.FrameStream` made into the batched deltas the
core is handed, and a stream for Cairo (``ir_cairo``, the overlay over the
core's frame) keeps the leaves' own records, so Cairo's frames are untouched.

Nothing here imports the core.
"""

from __future__ import annotations

__all__ = [
    "FEWEST_FACTORED_GROUPS",
    "MOST_PARTS",
    "Instancing",
    "expand",
    "gating",
]

import contextlib
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .affine import Factored, _apply, factor
from .xf import Delta, PaintTable, Record, Shape, StreamState

#: The longest group of leaves a run repeats.
MOST_PARTS = 4

#: The fewest groups a run batches in when its shapes were factored: its
#: members then draw within the parity tolerance of their own records, not
#: byte for byte, which only a family of leaves large enough to be drawn
#: faster batched is worth.
FEWEST_FACTORED_GROUPS = 8
#: Where the slots of instances records start: above every slot a stream
#: gives a leaf.
SLOT_BASE = 1 << 31

#: The tallies :func:`gating` holds open, innermost last.
_GATING: list[dict[str, int]] = []


@contextlib.contextmanager
def gating() -> Iterator[dict[str, int]]:
    """Within: how the batchings of this process met the gate
    (:meth:`Instancing._may_batch`), in the dictionary yielded.

    ``open`` and ``closed`` count batchings by the gate, a view-only frame's
    batching done again among them; ``view_only`` the input frames that moved
    the view alone (a moving camera's, a batching unchanged),
    ``view_only_open`` those of them held or not by every leaf's joins (the
    gate open), and ``view_only_rebuilt`` those of these whose view moved a
    leaf's joins, batched again. ``open_frames`` counts the input frames that
    read the gate open, once each (a batching's or a view-only frame's), and
    ``open_leaves`` and ``open_leaves_most`` their leaves, summed and at
    most. ``path_joins_calls`` counts the leaves asked alone for their joins
    through a new view (:func:`.canonical.path_joins`), ``projections`` those
    of them a 3D camera placed to decide (:func:`.canonical.places_joins`),
    and ``decided_together`` the leaves whose joins were decided without
    being asked alone, each time the batching decided them: by their fields,
    or with every path of one cubic at once (:func:`.canonical.joinless`).

    Scopes nest as :func:`.extract.batching`'s do. Nothing it counts changes
    what is batched, and with no scope open nothing is counted.
    """
    found = {
        "open": 0,
        "closed": 0,
        "view_only": 0,
        "view_only_open": 0,
        "view_only_rebuilt": 0,
        "open_frames": 0,
        "open_leaves": 0,
        "open_leaves_most": 0,
        "path_joins_calls": 0,
        "projections": 0,
        "decided_together": 0,
    }
    _GATING.append(found)
    try:
        yield found
    finally:
        del _GATING[next(i for i, t in enumerate(_GATING) if t is found)]


def _count_gating(name: str, by: int = 1) -> None:
    for tally in _GATING:
        tally[name] += by


def _count_open_frame(leaves: int) -> None:
    """Counts an input frame that read the gate open, of ``leaves`` leaves
    (:meth:`Instancing._may_batch`'s).
    """
    for tally in _GATING:
        tally["open_frames"] += 1
        tally["open_leaves"] += leaves
        tally["open_leaves_most"] = max(tally["open_leaves_most"], leaves)


#: The record fields a leaf may carry and still batch: a plain path's (CE's
#: own), unshaded, not facing the camera, without a term.
_BATCHABLE = frozenset(
    {
        "shape",
        "fill",
        "stroke",
        "background_stroke",
        "stroke_width",
        "background_stroke_width",
        "joint",
        "cap",
        "space",
        "z_index",
        "shade_in_3d",
        "source",
        "place",
    }
)
#: The paint block a prototype shares with its instances, by field name,
#: beyond its paints: each instance strokes at a width of its own (CE thins
#: a short arrow's stroke by its length).
_BLOCK = ("background_stroke_width", "joint", "cap")


def _one(value: Any) -> np.ndarray | None:
    """A paint's one stop, or ``None`` for no paint; a paint of more stops is
    not batched (``ValueError``).
    """
    if value is None:
        return None
    if isinstance(value, bytes):
        raise ValueError("a paint table")
    rows = np.asarray(value, dtype=float).reshape(-1, 4)
    if len(rows) != 1:
        raise ValueError("a gradient")
    return rows[0]


@dataclass(frozen=True)
class _Leaf:
    """What a batchable leaf record shares with its run (``block``) and what
    is its own (its colours and its stroke width), and its shape's key.
    """

    shape: bytes
    block: tuple[Any, ...]
    fill: np.ndarray | None
    stroke: np.ndarray | None
    width: float
    #: Its own placement, where it has one: it then batches only with
    #: leaves of its own shape, at their placements.
    place: np.ndarray | None
    #: What it was drawn from, as one value (XF 1.5's source).
    source: Any


def _leaf(record: Record) -> _Leaf | None:
    """``record`` as a run's member, or ``None`` where it cannot be one."""
    fields = record.fields
    if record.kind != "path" or not _BATCHABLE.issuperset(fields):
        return None
    if fields.get("shade_in_3d") or fields.get("space", "screen") == "overlay":
        return None
    shape = fields.get("shape")
    if not isinstance(shape, bytes):
        return None
    try:
        fill = _one(fields.get("fill"))
        stroke = _one(fields.get("stroke"))
        background = _one(fields.get("background_stroke"))
    except ValueError:
        return None
    block = (
        *(fields.get(name) for name in _BLOCK),
        fields.get("space", "screen"),
        float(fields.get("z_index", 0.0)),
        fill is None,
        stroke is None,
        None if background is None else background.tobytes(),
    )
    place = fields.get("place")
    if place is not None:
        place = np.asarray(place, dtype=float).reshape(3, 4)
        if np.array_equal(place, _IDENTITY):
            place = None
    return _Leaf(
        shape,
        block,
        fill,
        stroke,
        float(fields.get("stroke_width", 0.0)),
        place,
        _frozen(fields.get("source")),
    )


def _frozen(value: Any) -> Any:
    """``value`` (nested lists and tuples) as nested tuples."""
    if isinstance(value, (list, tuple)):
        return tuple(_frozen(v) for v in value)
    return value


@dataclass(frozen=True)
class _Part:
    """One place of a run's group, as drawn: its prototype's key and shape
    (a factored one, made here), and each member's placement.
    """

    key: bytes
    shape: Shape | None
    placements: list[np.ndarray]
    factored: bool


_IDENTITY = np.hstack([np.eye(3), np.zeros((3, 1))])


@dataclass(frozen=True)
class _JoinPlan:
    """How the joins of the stream's leaves are decided through views of one
    camera kind, read once for every view until the stream changes: those
    of one cubic together, by their ends (:func:`.canonical.joinless`), the
    others alone; leaves whose fields decide none are counted.
    """

    three_d: bool
    slots: list[int]
    records: list[Record]
    ends: np.ndarray
    alone: list[tuple[int, Record]]
    unjoined: int


class Instancing:
    """Turns the deltas a :class:`~.extract.FrameStream` made into the deltas
    a core drawer is handed, its runs batched (module docstring), keeping
    what it sent. Make one per core drawer, with its stream.

    While nothing batches, the core is handed each delta as it was made, byte
    for byte: the stream it holds is then the stream as made. ``enabled``
    false hands every delta on as it is.
    """

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled
        #: The stream as made.
        self._in = StreamState()
        #: What was sent: records by slot, keys held, the order.
        self._out: dict[int, Record] = {}
        self._out_keys: set[bytes] = set()
        #: Of those, the prototypes made here (:mod:`.affine`), which the snap
        #: hands on as they are.
        self._out_emitted: set[bytes] = set()
        self._out_order: list[tuple[str, int, int]] | None = None
        #: Whether what was sent is the stream as made: every delta handed on
        #: as it is since the stream began, or since a delta brought the core
        #: back to it.
        self._mirrors = True
        #: The grid the held runs were found at.
        self._grid: float | None = None
        #: Each leaf record's reading, by its id (the record held beside).
        self._leaves: dict[int, tuple[Record, _Leaf | None]] = {}
        #: Each shape's factoring, by its key.
        self._factored: dict[bytes, tuple[Factored, bytes, Shape] | None] = {}
        #: Whether each leaf record carries join decisions, by its id (the
        #: record and the view it was decided through held beside).
        self._joins: dict[int, tuple[Record, Any, bool]] = {}
        #: The slots of the leaves the last batching left as they are for
        #: their joins.
        self._joined: set[int] = set()
        #: Whether a run may form in the stream the last batching read
        #: (:meth:`_may_batch`).
        self._gate = False
        #: Where it found the gate open, how many leaves it read.
        self._gate_leaves = 0
        #: How the leaves' joins are decided while the stream is unchanged
        #: (:meth:`_joins_through`), and the last view's decision.
        self._plan: _JoinPlan | None = None
        self._through: tuple[Any, frozenset[int]] | None = None
        #: Each run's record, by its members' records, period and grid.
        self._runs: dict[
            tuple[tuple[int, ...], int, float], tuple[tuple[Record, ...], Record]
        ] = {}
        #: Shapes and paint tables made here, by key.
        self._made: dict[bytes, Shape | PaintTable] = {}
        #: Instances records sent and leaves factored, over the stream's life.
        self.instances_sent = 0
        self.factored_leaves = 0

    def __call__(self, delta: Delta, grid: float | None = None) -> Delta:
        """The delta the core is handed for ``delta``; ``grid`` the frame's
        input grid (:func:`~.canonical.input_grid` of the views held, where
        not given), which factored prototypes are snapped to as the snap
        will snap them.
        """
        if not self.enabled:
            return delta
        from .canonical import input_grid

        before = dict(self._in.records)
        self._in.apply(delta)
        if (
            delta.set
            or delta.remove
            or delta.source
            or delta.order is not None
            or delta.upload
            or delta.release
        ):
            # Another stream: its leaves' joins are read again.
            self._plan = None
            self._through = None
        if grid is None:
            views = [] if self._in.view is None else [self._in.view]
            views += [
                r.fields["sub_frame"][1]
                for r in self._in.records.values()
                if r.fields.get("sub_frame") is not None
            ]
            grid = input_grid(views)
        found = Delta(t=delta.t, seq=delta.seq, objects=list(delta.objects))
        found.view = delta.view
        held = (
            not delta.set
            and not delta.remove
            and delta.order is None
            and not delta.source
            and not delta.upload
            and not delta.upload_paints
            and not delta.release
            and grid == self._grid
        )
        view_only_open = held and delta.view is not None and self._gate
        if held and delta.view is not None:
            _count_gating("view_only")
        if view_only_open:
            # A view moves the join decisions of the leaves it strokes. With
            # the gate closed no run forms whatever they are, and the batching
            # done again is the one held (:meth:`_may_batch`).
            _count_gating("view_only_open")
            _count_open_frame(self._gate_leaves)
            held = self._joined == self._joins_through()
        if held:
            return delta if self._mirrors else found
        self._grid = grid
        # A held frame changes no record, shape or order: the gate it reads
        # is the last batching's.
        self._gate = self._may_batch()
        if not self._gate:
            # No leaf's joins are decided: nothing is kept to decide them.
            self._joins = {}
            self._plan = None
            self._through = None
        if view_only_open:
            _count_gating("view_only_rebuilt")
        elif self._gate:
            _count_open_frame(self._gate_leaves)
        records, order = self._batched(grid, self._gate)
        batched = any(record.kind == "instances" for record in records.values())
        if not batched and self._mirrors:
            # Nothing batches, and the core holds the stream as made: it is
            # handed the delta as made.
            self._out = records
            self._out_keys = set(self._in.shapes) | set(self._in.paints)
            self._out_emitted = set()
            self._out_order = list(self._in.order)
            self._made = {}
            return delta
        used: set[bytes] = set()
        view = self._in.view
        if view is not None and isinstance(view.get("background"), bytes):
            used.add(view["background"])
        for record in records.values():
            used.update(record.keys)
        if not batched:
            # Nothing batches any longer: the core is brought back to the
            # stream as made, every shape and table it holds.
            used = set(self._in.shapes) | set(self._in.paints)
        # A key the stream holds is its shape's, never a prototype made here
        # (:meth:`_batched` factors to none): a key sent as a prototype that
        # the stream's own shape now takes is uploaded again as that shape,
        # which the snap then holds as one of the stream's.
        emitted: set[bytes] = set()
        for key in used:
            made = self._made.get(key)
            if key not in self._in.shapes and isinstance(made, Shape) and made.emitted:
                emitted.add(key)
        taken = (self._out_emitted & used) - emitted
        for key in sorted((used - self._out_keys) | taken):
            item: Shape | PaintTable | None = self._in.shapes.get(key)
            if item is None:
                item = self._made.get(key)
            if item is None:
                item = self._in.paints[key]
            if isinstance(item, Shape):
                found.upload.append(item)
            else:
                found.upload_paints.append(item)
        moved = {slot for slot, _, _ in delta.source}
        for slot, record in records.items():
            if self._out.get(slot) is record:
                continue
            if (
                slot in moved
                and slot in self._out
                and self._out[slot] is before.get(slot)
                and record is self._in.records.get(slot)
            ):
                # Its drawing is the one held: its new source alone.
                found.source.append(
                    (
                        slot,
                        record.fields["source"],
                        record.fields.get("facing_group", 0),
                    )
                )
                continue
            found.set.append((slot, record))
            if record.kind == "instances":
                self.instances_sent += 1
        found.remove = [slot for slot in self._out if slot not in records]
        found.release = sorted(self._out_keys - used)
        if order != self._out_order:
            found.order = order
        self._out = records
        self._out_keys = used
        self._out_emitted = emitted
        self._out_order = order
        self._made = {k: v for k, v in self._made.items() if k in used}
        self._mirrors = not batched
        return found

    # Runs

    def _reading(self, record: Record) -> _Leaf | None:
        held = self._leaves.get(id(record))
        if held is not None and held[0] is record:
            return held[1]
        leaf = _leaf(record)
        self._leaves[id(record)] = (record, leaf)
        return leaf

    def _factoring(self, key: bytes) -> tuple[Factored, bytes, Shape] | None:
        """The factoring of shape ``key`` (:func:`.affine.factor`), with its
        canonical shape as emitted and that shape's key.
        """
        if key not in self._factored:
            found = factor(self._in.shapes[key].data)
            if found is None:
                self._factored[key] = None
            else:
                shape = Shape("path", found.shape, emitted=True)
                self._factored[key] = (found, shape.key, shape)
        return self._factored[key]

    def _needs_joins(self, record: Record) -> bool:
        """Whether ``record`` carries Cairo's join decisions on its points as
        made (:func:`.canonical.path_joins`, through the view held), which an
        instances record cannot carry: it is then sent as it is.
        """
        from .canonical import path_joins, places_joins

        view = self._in.view
        held = self._joins.get(id(record))
        if held is not None and held[0] is record and held[1] is view:
            return held[2]
        points = self._in.shapes[record.fields["shape"]].data
        if _GATING and view is not None:
            _count_gating("path_joins_calls")
            if places_joins(record.fields, view):
                _count_gating("projections")
        needs = view is not None and path_joins(record.fields, points, view) is not None
        self._joins[id(record)] = (record, view, needs)
        return needs

    def _joins_through(self) -> frozenset[int]:
        """The slots of the leaves (each slot's first part, read as a leaf)
        whose joins are decided through the view held (:meth:`_needs_joins`):
        the leaves of one cubic decided together (:func:`.canonical.joinless`),
        those whose ends may meet and the rest each alone.
        """
        from .canonical import joinless

        view = self._in.view
        if view is None:
            return frozenset()
        if self._through is not None and self._through[0] is view:
            return self._through[1]
        three_d = view.get("camera") == "three_d"
        plan = self._plan
        if plan is None or plan.three_d != three_d:
            plan = self._plan = self._join_plan(view)
        joined = {slot for slot, record in plan.alone if self._needs_joins(record)}
        together = plan.unjoined
        if plan.slots:
            apart = joinless(plan.ends, view)
            together += int(apart.sum())
            for i in np.flatnonzero(~apart):
                if self._needs_joins(plan.records[i]):
                    joined.add(plan.slots[i])
        _count_gating("decided_together", together)
        found = frozenset(joined)
        self._through = (view, found)
        return found

    def _join_plan(self, view: Mapping[str, Any]) -> _JoinPlan:
        """How each leaf's joins are decided through views of ``view``'s
        camera kind: none where its fields decide none
        (:func:`.canonical.projects_joins`, which reads of the view its
        camera's kind alone), together where it is of one cubic, alone
        elsewhere.
        """
        from .canonical import projects_joins

        state = self._in
        slots: list[int] = []
        records: list[Record] = []
        ends: list[np.ndarray] = []
        alone: list[tuple[int, Record]] = []
        unjoined = 0
        for _, slot, part in state.order:
            record = state.records[slot]
            if part != 0 or self._reading(record) is None:
                continue
            if not projects_joins(record.fields, view):
                unjoined += 1
                continue
            points = state.shapes[record.fields["shape"]].data
            if len(points) == 4:
                slots.append(slot)
                records.append(record)
                ends.append(np.asarray(points, dtype=np.float64)[[0, 3]])
            else:
                alone.append((slot, record))
        return _JoinPlan(
            view.get("camera") == "three_d",
            slots,
            records,
            np.stack(ends) if ends else np.zeros((0, 2, 3)),
            alone,
            unjoined,
        )

    def _batched(
        self, grid: float, gate: bool
    ) -> tuple[dict[int, Record], list[tuple[str, int, int]]]:
        """The records and order the core is sent for the stream as made;
        ``gate`` whether a run may form in it (:meth:`_may_batch`).
        """
        state = self._in
        entries = state.order
        leaves: list[_Leaf | None] = []
        signatures: list[int] = []
        names: dict[Any, int] = {}
        # A record a display's sub-frame draws is named by its slot there:
        # it is sent as it is.
        named = {
            entry[1]
            for record in state.records.values()
            if record.fields.get("sub_frame") is not None
            for entry in record.fields["sub_frame"][2]
        }
        # In a frame that draws a camera-facing label, the core reads each
        # record's source for the surfaces' sheets (``label_plan.rs``): there
        # a run's members share their source, which the run carries.
        labelled = any(
            state.records[slot].fields.get("facing_group") for _, slot, _ in entries
        )
        _count_gating("open" if gate else "closed")
        joined = self._joins_through() if gate else frozenset()
        for _, slot, part in entries:
            record = state.records[slot]
            leaf = self._reading(record) if part == 0 else None
            if leaf is not None and slot in joined:
                leaf = None
            if slot in named:
                leaf = None
            leaves.append(leaf)
        self._joined = set(joined)
        # A shape some leaf places batches as its own key at every leaf of it,
        # the identity's among them: an exact repeat is not factored.
        placed = {
            leaf.shape for leaf in leaves if leaf is not None and leaf.place is not None
        }
        # What a run's record carries once, for all its members: their space
        # and depth, and in a labelled frame their source.
        once: list[Any] = []
        for (layer, _, _), leaf in zip(entries, leaves, strict=True):
            if leaf is None:
                signatures.append(-1 - len(signatures))
                once.append(None)
                continue
            factoring = None if leaf.shape in placed else self._factoring(leaf.shape)
            if factoring is not None and (
                factoring[1] in state.shapes
                or (
                    factoring[1] in self._out_keys
                    and factoring[1] not in self._out_emitted
                )
            ):
                # Its canonical shape is the stream's own shape too, or was
                # sent as that: the snap holds one key one way, and an ordinary
                # record of it is snapped to the frame's grid, which a prototype
                # is not. The leaf is not factored.
                factoring = None
            # A leaf that factors batches with those whose canonical shapes are
            # its own; one that does not (or one placed), with those of its own
            # shape.
            prototype = (
                ("own", leaf.shape)
                if factoring is None
                else ("canonical", factoring[1])
            )
            name = (layer, prototype, leaf.block, leaf.source if labelled else None)
            signatures.append(names.setdefault(name, len(names)))
            once.append(
                (leaf.block[3], leaf.block[4], leaf.source if labelled else None)
            )
        records: dict[int, Record] = {}
        batched: set[int] = set()
        order: list[tuple[str, int, int]] = []
        runs: dict[
            tuple[tuple[int, ...], int, float], tuple[tuple[Record, ...], Record]
        ] = {}
        at = 0
        while at < len(entries):
            period, groups = _run_at(signatures, once, at)
            run = leaves[at : at + period * groups]
            factored = any(
                len({leaf.shape for leaf in run[j::period] if leaf is not None}) > 1
                for j in range(period)
            )
            if groups < 2 or (factored and groups < FEWEST_FACTORED_GROUPS):
                layer, slot, part = entries[at]
                records[slot] = state.records[slot]
                order.append((layer, slot, part))
                at += 1
                continue
            end = at + period * groups
            members = [state.records[slot] for _, slot, _ in entries[at:end]]
            # The run's record, made at this grid.
            ident = (tuple(id(r) for r in members), period, grid)
            cached = self._runs.get(ident)
            if cached is not None and all(
                a is b for a, b in zip(cached[0], members, strict=True)
            ):
                record = cached[1]
            else:
                record = self._run_record(
                    [slot for _, slot, _ in entries[at:end]],
                    members,
                    leaves[at:end],
                    period,
                    grid,
                )
            runs[ident] = (tuple(members), record)
            batched.update(slot for _, slot, _ in entries[at:end])
            slot = SLOT_BASE + entries[at][1]
            records[slot] = record
            order.append((entries[at][0], slot, 0))
            at = end
        # Records outside the order (a sub-frame's) are held as they are.
        for slot, record in state.records.items():
            if slot not in batched:
                records.setdefault(slot, record)
        self._runs = runs
        live = {id(r) for r in state.records.values()}
        self._leaves = {k: v for k, v in self._leaves.items() if k in live}
        keys = {r.fields.get("shape") for r in state.records.values()}
        self._factored = {k: v for k, v in self._factored.items() if k in keys}
        self._joins = {k: v for k, v in self._joins.items() if k in live}
        return records, order

    def _may_batch(self) -> bool:
        """Whether a run may form in the stream held, whatever its leaves'
        joins and whichever canonical keys may prototype: the gate. Closed,
        a batching decides no leaf's joins.

        Each leaf is read at its most permissive signature: its canonical
        shape's key wherever its shape factors, its own elsewhere (two leaves
        of one signature as the batching finds it, with any leaf left out for
        its joins and any key barred from prototyping, are of one here). The
        gate opens where, for some period up to :data:`MOST_PARTS`, a whole
        group repeats with each place's leaf of one shape (a run of two
        groups or more that is not factored), or a stretch repeats over
        :data:`FEWEST_FACTORED_GROUPS` whole groups (a factored run's
        fewest).

        Closed, no run forms, whatever the joins: every record is sent as it
        is, in the order held, so the batching is the one deciding every
        leaf's joins makes. And a frame held is held alike: the gate reads
        the stream alone, so it stays closed until a delta changes the stream,
        which is batched again; a batching done again over the stream held
        while closed sends its records as they are, which the core holds.
        """
        state = self._in
        named = {
            entry[1]
            for record in state.records.values()
            if record.fields.get("sub_frame") is not None
            for entry in record.fields["sub_frame"][2]
        }
        labelled = any(
            state.records[slot].fields.get("facing_group") for _, slot, _ in state.order
        )
        names: list[Any] = []
        shapes: list[bytes | None] = []
        leaves = 0
        for layer, slot, part in state.order:
            leaf = (
                self._reading(state.records[slot])
                if part == 0 and slot not in named
                else None
            )
            if leaf is None:
                names.append(None)
                shapes.append(None)
                continue
            factoring = self._factoring(leaf.shape)
            prototype = leaf.shape if factoring is None else factoring[1]
            names.append(
                (layer, prototype, leaf.block, leaf.source if labelled else None)
            )
            shapes.append(leaf.shape)
            leaves += 1
        n = len(names)
        for period in range(1, MOST_PARTS + 1):
            repeats = exact = 0
            for k in range(n - period):
                if names[k] is not None and names[k] == names[k + period]:
                    repeats += 1
                    exact = exact + 1 if shapes[k] == shapes[k + period] else 0
                else:
                    repeats = exact = 0
                if exact >= period or repeats >= (FEWEST_FACTORED_GROUPS - 1) * period:
                    self._gate_leaves = leaves
                    return True
        return False

    def _run_record(
        self,
        slots: Sequence[int],
        members: Sequence[Record],
        leaves: Sequence[_Leaf | None],
        period: int,
        grid: float,
    ) -> Record:
        """The instances record of one run: ``members`` (in ``slots``) repeat
        a group of ``period``.
        """
        parts: list[_Part] = []
        for j in range(period):
            own = [leaf for leaf in leaves[j::period] if leaf is not None]
            if len({leaf.shape for leaf in own}) == 1:
                # One shape throughout: its own key, each at its own placement.
                places = [
                    _IDENTITY if leaf.place is None else leaf.place for leaf in own
                ]
                parts.append(_Part(own[0].shape, None, places, False))
                continue
            factorings = [self._factoring(leaf.shape) for leaf in own]
            assert all(f is not None for f in factorings)
            first = factorings[0]
            assert first is not None
            parts.append(
                _Part(
                    first[1],
                    first[2],
                    [f[0].place for f in factorings if f is not None],
                    True,
                )
            )
        placements = np.empty((len(members), 3, 4))
        fills = np.zeros((len(members), 4))
        strokes = np.zeros((len(members), 4))
        for i, leaf in enumerate(leaves):
            assert leaf is not None
            placements[i] = parts[i % period].placements[i // period]
            if leaf.fill is not None:
                fills[i] = leaf.fill
            if leaf.stroke is not None:
                strokes[i] = leaf.stroke
        for part in parts:
            if part.shape is not None:
                self._made[part.key] = part.shape
            if part.factored:
                self.factored_leaves += len(part.placements)
                from .extract import _count_batching

                _count_batching(factored=len(part.placements))
        fill_table = PaintTable(fills)
        stroke_table = PaintTable(strokes)
        self._made[fill_table.key] = fill_table
        self._made[stroke_table.key] = stroke_table
        head = members[0].fields
        fields: dict[str, Any] = _prototype(head, parts[0].key)
        fields.update(
            space=head.get("space", "screen"),
            z_index=head.get("z_index", 0.0),
            shade_in_3d=False,
            placements=placements,
            instance_fill=fill_table.key,
            instance_stroke=stroke_table.key,
            objects=np.asarray(slots, dtype=np.uint32),
        )
        if period > 1:
            fields["parts"] = tuple(
                _prototype(members[j].fields, parts[j].key) for j in range(1, period)
            )
        # Each member's stroke width, where one is not its prototype's.
        widths = np.array([leaf.width for leaf in leaves if leaf is not None])
        if any(
            widths[j::period].min() != widths[j::period].max() for j in range(period)
        ):
            fields["instance_widths"] = widths
        if head.get("source") is not None:
            fields["source"] = head["source"]
        from .extract import _count_batching

        _count_batching(instances=1)
        return Record("instances", fields)


def _prototype(fields: Mapping[str, Any], shape: bytes) -> dict[str, Any]:
    """A prototype's shape and paint block, from a member's fields: its
    colours stand only for whether it fills and strokes (each instance's own
    are its rows of the record's tables).
    """
    found: dict[str, Any] = {"shape": shape}
    for name in ("fill", "stroke", "background_stroke"):
        value = fields.get(name)
        if value is not None:
            found[name] = value
    for name in ("stroke_width", *_BLOCK):
        if name in fields:
            found[name] = fields[name]
    return found


def _run_at(signatures: Sequence[int], once: Sequence[Any], at: int) -> tuple[int, int]:
    """The run starting at ``at``: its period and how many whole groups of
    it repeat there, the most leaves covered, the shortest period among
    those; a period of 1 and one group where no run starts. A group's leaves
    share what the run's record carries once (``once``, by leaf): a
    signature stands for it, so the run's do.
    """
    best = (1, 1)
    covered = 1
    if signatures[at] < 0:
        return best
    for period in range(1, MOST_PARTS + 1):
        group = signatures[at : at + period]
        if len(group) < period or any(s < 0 for s in group):
            break
        if len(set(once[at : at + period])) > 1:
            break
        groups = 1
        while signatures[at + groups * period : at + (groups + 1) * period] == group:
            groups += 1
        if groups >= 2 and groups * period > covered:
            best, covered = (period, groups), groups * period
    return best


def expand(state: StreamState) -> StreamState:
    """``state`` with each instances record drawn as its members: each a
    path record under its own slot (its object), its prototype's points
    placed by its placement, painted by its prototype's block in its own
    colours, at the run's place in the order. What Cairo reads of a frame the
    core drew from instances (:meth:`~.core_painter.CorePainter.outlines`);
    ``state`` itself where it holds none.
    """
    if all(record.kind != "instances" for record in state.records.values()):
        return state
    found = StreamState()
    found.view = state.view
    found.shapes = dict(state.shapes)
    found.paints = dict(state.paints)
    found.objects = dict(state.objects)
    for layer, slot, part in state.order:
        record = state.records[slot]
        if record.kind != "instances":
            found.records[slot] = record
            found.order.append((layer, slot, part))
            continue
        fields = record.fields
        prototypes = [_prototype(fields, fields["shape"])]
        prototypes += [dict(p) for p in fields.get("parts", ())]
        fills = state.paints[fields["instance_fill"]].rows
        strokes = state.paints[fields["instance_stroke"]].rows
        place = np.asarray(fields.get("place", _IDENTITY), dtype=float).reshape(3, 4)
        for i, (member, placement) in enumerate(
            zip(fields["objects"], fields["placements"], strict=True)
        ):
            prototype = prototypes[i % len(prototypes)]
            points = state.shapes[prototype["shape"]].data
            m = np.asarray(placement, dtype=float).reshape(3, 4)
            composed = np.zeros((3, 4))
            composed[:, :3] = _apply(m[:, :3], place[:, :3].T).T
            composed[:, 3] = _apply(m[:, :3], place[:, 3][np.newaxis])[0] + m[:, 3]
            shape = Shape("path", _apply(composed[:, :3], points) + composed[:, 3])
            found.shapes[shape.key] = shape
            member_fields = {k: v for k, v in prototype.items() if k not in ("shape",)}
            member_fields["shape"] = shape.key
            if prototype.get("fill") is not None:
                member_fields["fill"] = fills[i : i + 1]
            if prototype.get("stroke") is not None:
                member_fields["stroke"] = strokes[i : i + 1]
            for name in ("space", "z_index", "shade_in_3d"):
                if name in fields:
                    member_fields[name] = fields[name]
            if fields.get("instance_widths") is not None:
                member_fields["stroke_width"] = float(fields["instance_widths"][i])
            found.records[int(member)] = Record("path", member_fields)
            found.order.append((layer, int(member), 0))
    return found
