"""Where each object of a recorded frame draws: found by drawing it again
on Cairo, or read from the core's own report of the frame it drew.

A comparison of two renders asks, on sampled frames, which pixels each object
covers and which objects changed between two frames (:mod:`arachne_compare`).
Cairo reports neither, so a frame is drawn again from the record with named
objects left out of every capture (:class:`.Drawing`'s capture filter): an
object's footprint is where the frame without it differs from the frame with
it. Nothing recorded moves and no callback runs differently; only what is
painted changes.

The objects are **drawables**, what the Frame IR gives a slot
(:class:`~arachne.frame_ir.extract.FrameStream`): each leaf a capture paints,
or the surface whose faces it paints as one group. A leaf that holds
submobjects of its own is one drawable, for its own painting. A grouping
node's id is accepted wherever ids are asked and stands for the drawables
under it; it is never an entry of a map or of a changed set.

Drawing again is Cairo's: on another draw path, under a camera that draws
into displays (a ``MultiCamera``), or for a scene or an instant the record
cannot draw, every call raises :class:`ReplayUnsupported`, and so does
making a :class:`SessionFrames` or :class:`ReplayMaps` of such a session. A
frame on the ``gpu`` route is drawn again as the session draws it, its runs
by Cairo. The changed set (:func:`changed_between`) and the moved set
(:func:`moved_between`, how far each drawable's own box moved) answer on
every draw path of the ``cpu`` route, the same for one scene on each: they
are read from the record, never from pixels.

The core reports which leaves it composited at each pixel
(:meth:`~arachne.frame_ir.core_painter.CorePainter.contributors`), with the
stable ids of the Frame IR's object table. :func:`reported_frame` draws a
frame on the core and reads that report of the same draw, so a frame's
pixels and its map never come from two draws; :class:`ReportedMaps` is the
comparator's map source built on it. What cannot be answered so is refused
by name (:class:`ReportUnavailable`).

An object drawn only through another, as its capture dependency (a layer's
mask, a window's content; :data:`~.record.DEPENDENCIES`), is no drawable: it
is in no map and in no changed set, and asking for it by id raises
:class:`ReplayUnsupported`. Its versions count as its holder's: when it
changes, every drawable under its holder has changed.
"""

from __future__ import annotations

__all__ = [
    "ReplayMaps",
    "ReplayUnsupported",
    "ReportUnavailable",
    "ReportedFrame",
    "ReportedMaps",
    "SessionFrames",
    "changed_between",
    "drawables",
    "frame_without",
    "moved_between",
    "object_map",
    "reported_frame",
]

import bisect
import contextlib
import hashlib
import math
from collections import OrderedDict
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
from arachne_compare import Box, ChangedSet, Footprint, ObjectMap

from arachne import config
from arachne.camera.multi_camera import MultiCamera
from arachne.camera.projection import (
    draw_kind,
    member_box,
    pixel_box,
    record_view,
    render_mapping_centre,
)
from arachne.frame_ir.contributors import LiveFrame, PixelContributors
from arachne.frame_ir.extract import FrameStream
from arachne.frame_ir.painter import camera_path, fell_back
from arachne.mobject.mobject import Mobject
from arachne.utils.family import extract_mobject_family_members

from .clock import exact, frames_in
from .draw import CameraExtras, _constant, _same_value
from .record import SAMPLE_DECIMALS, NodeState, content_fields, dependencies
from .restore import Unrestorable
from .routes import RecordRefused, _resolve
from .routes import _draw as _draw_answer

if TYPE_CHECKING:
    from arachne.frame_ir.core_painter import CorePainter
    from arachne.frame_ir.xf import Delta
    from arachne.session import Session

    from .draw import Drawing
    from .record import Capture, PlayRecord, Record
    from .routes import _Resolved


class ReplayUnsupported(Exception):
    """The frame can't be drawn again from the record on Cairo: the session
    draws on another path, or the record can't draw the scene or the instant.
    """


#: A drawable's box when it paints nothing.
_NO_BOX: Box = (0, 0, 0, 0)

#: A box in pixels as floats: ``x0, y0, x1, y1``, y down.
_Span = tuple[float, float, float, float]


@dataclass
class _Seen:
    """What one draw of an instant painted.

    ``boxes`` holds each drawable painted, in paint order, with its box in
    the frame's pixels; ``sources`` its source line where known; ``order``
    the drawables in the order painted, a drawable painted twice twice.
    ``held`` are the asked ids the frame holds, ``groups`` those of them that
    name a group (painting nothing of its own, holding submobjects), and
    ``resolved`` the drawables each asked id stands for. ``versions`` holds each drawable's recorded
    states (itself, then the leaves it paints), and ``evaluated`` the
    content key of those an evaluated instant changed, as evaluated there.
    ``inside`` says of each drawable painted whether the box of what it
    paints, unclipped, lies inside the frame. ``ink`` holds that box of
    each drawable painted, in pixels as floats, kept to the frame, ``None``
    where it paints nothing; ``content`` the content identity of each media
    object painted (:func:`_content_identity`); ``size`` the frame's width
    and height in pixels.
    """

    pixels: np.ndarray | None = None
    boxes: dict[str, Box] = field(default_factory=dict)
    sources: dict[str, str | None] = field(default_factory=dict)
    held: set[str] = field(default_factory=set)
    groups: set[str] = field(default_factory=set)
    resolved: dict[str, set[str]] = field(default_factory=dict)
    inside: dict[str, bool] = field(default_factory=dict)
    ink: dict[str, _Span | None] = field(default_factory=dict)
    content: dict[str, str] = field(default_factory=dict)
    size: tuple[int, int] | None = None
    order: list[str] = field(default_factory=list)
    versions: dict[str, tuple[NodeState | None, ...]] = field(default_factory=dict)
    evaluated: dict[str, bytes] = field(default_factory=dict)
    camera: _CameraView | None = None


@dataclass(frozen=True)
class _CameraView:
    """The camera's effective inputs at a drawn instant, by value.

    ``inputs`` are its plain values and background as the draw installed
    them, read calling no centre function. ``view`` is its projection as the
    draw holds it (:class:`~arachne.camera.projection.View`: the frame a
    MovingCamera's frame mobject gives, a ThreeDCamera's angles, distance
    and zoom), with its light's place, and ``centers`` the fixed-orientation
    centres the draw installed (a restore's evaluated ones where it
    restored), numbers rounded to
    :data:`~.record.SAMPLE_DECIMALS` places: a mobject animated to where it
    is moves by ulps and by nothing a frame shows.
    """

    inputs: CameraExtras | None
    view: tuple[object, ...]
    centers: tuple[tuple[int, object], ...]

    def same(self, other: _CameraView) -> bool:
        return (
            _same_inputs(self.inputs, other.inputs)
            and self.view == other.view
            and self.centers == other.centers
        )


def _same_inputs(a: CameraExtras | None, b: CameraExtras | None) -> bool:
    """Whether two cameras' plain values, fixed-in-frame mobjects and
    backgrounds are equal by value.
    """
    if a is None or b is None:
        return a is b
    return (
        len(a.values) == len(b.values)
        and all(
            k == m and _same_value(v, w)
            for (k, v), (m, w) in zip(a.values, b.values, strict=True)
        )
        and a.fixed_in_frame == b.fixed_in_frame
        and _same_background(a.background, b.background)
    )


def _rounded(value: object) -> object:
    """``value`` with every number in it rounded, arrays and tuples as tuples."""
    if isinstance(value, (bool, int, str)) or value is None:
        return value
    if isinstance(value, float):
        return round(value, SAMPLE_DECIMALS) + 0.0
    if isinstance(value, np.ndarray):
        return tuple(_rounded(float(x)) for x in value.ravel())
    if is_dataclass(value) and not isinstance(value, type):
        return tuple(_rounded(getattr(value, f.name)) for f in fields(value))
    if isinstance(value, (tuple, list)):
        return tuple(_rounded(x) for x in value)
    if isinstance(value, (np.floating, np.integer)):
        return _rounded(value.item())
    return repr(value)


#: The code of the centre functions a drawing installs, each returning a
#: recorded or evaluated value (:meth:`.CameraExtras.install`).
_CONSTANT_CODE = _constant(np.zeros(3)).__code__


def _installed_centers(
    camera: object, capture: Capture
) -> tuple[tuple[Mobject, np.ndarray], ...]:
    """The fixed-orientation centres the camera draws with now, as a drawing
    installed them: its capture's, or a restore's evaluated ones. Read from
    the installed functions when every one of them is a drawing's, which
    only return a value; else the capture's own record, calling no
    function of the scene's.
    """
    orientations = getattr(camera, "fixed_orientation_mobjects", None)
    if orientations and all(
        getattr(func, "__code__", None) is _CONSTANT_CODE
        for func in orientations.values()
    ):
        return tuple((mob, func()) for mob, func in orientations.items())
    recorded = capture.camera
    return recorded.centers if recorded is not None else ()


def _same_background(a: np.ndarray | None, b: np.ndarray | None) -> bool:
    if a is None or b is None:
        return a is b
    return a.shape == b.shape and bool(np.array_equal(a, b))


class _Filter:
    """The capture filter of one draw: it leaves out the drawables the asked
    ``ids`` stand for when ``remove`` is set, and notes what it paints.
    """

    def __init__(
        self,
        session: Session,
        resolved: _Resolved,
        ids: Collection[str],
        *,
        remove: bool,
        watch: bool = False,
        paint: bool = True,
    ) -> None:
        self.record = session.record
        self.camera = session.scene.renderer.camera
        self.capture: Capture = resolved.capture
        self.evaluated = resolved.prepare is not None
        self.ids = frozenset(ids)
        self.remove = remove
        self.watch = watch
        #: Whether the capture paints what it keeps: a draw whose pixels
        #: nothing reads paints nothing.
        self.paint = paint
        self.seen = _Seen()
        #: The tree's members the asked ids name, found at the first capture.
        self._named: list[Mobject] | None = None
        #: The nodes the capture dependencies of each member's holders
        #: reach, by member, found at the first capture.
        self._depends: dict[int, list[Mobject]] = {}
        #: The centre the render froze, found before the frame is drawn:
        #: finding it draws, which a frame being drawn reads nothing for.
        self._frozen = render_mapping_centre(self.record) if watch else None
        if self.ids:
            _refuse_dependencies(self.record, self.capture, self.ids)

    def __call__(
        self, handed: Sequence[Mobject], leaves: list[Mobject]
    ) -> list[Mobject]:
        if self._named is None:
            self._begin()
        assert self._named is not None
        camera = self.camera
        faces = FrameStream()._faces(handed, leaves)
        owners: dict[int, Mobject] = {}
        for leaf in leaves:
            if camera.type_or_raise(leaf) is not Mobject:
                face = faces.get(id(leaf))
                owners[id(leaf)] = face[0] if face is not None else leaf
        drawn = {id(owner): owner for owner in owners.values()}
        out: set[int] = set()
        for mob in self._named:
            name = self.record.origin(mob).id
            if id(mob) in drawn or _paints_itself(mob):
                # A drawable stands for itself, not for what it holds.
                found = [mob] if id(mob) in drawn else []
            else:
                family = {id(member) for member in mob.get_family()}
                found = [owner for key, owner in drawn.items() if key in family]
            for owner in found:
                self.seen.resolved.setdefault(name, set()).add(
                    self.record.origin(owner).id
                )
                out.add(id(owner))
        if self.watch:
            self._note(leaves, owners, drawn)
        if not self.paint:
            return []
        if not self.remove:
            return leaves
        return [
            leaf
            for leaf in leaves
            if id(leaf) not in owners or id(owners[id(leaf)]) not in out
        ]

    def _begin(self) -> None:
        """Find what the asked ids name in the frame's tree, as the draw
        shows it, and note the camera's own state.
        """
        named: list[Mobject] = []
        if self.ids:
            # What the frame paints: the scene's mobjects, and the moving ones
            # a play still paints once the scene removed them.
            capture = self.capture
            members = extract_mobject_family_members(
                [*capture.draw_list(), *capture.moving]
            )
            seen: set[int] = set()
            for mob in members:
                name = self.record.origin(mob).id
                if name in self.ids and id(mob) not in seen:
                    seen.add(id(mob))
                    self.seen.held.add(name)
                    named.append(mob)
                    if mob.submobjects and not _paints_itself(mob):
                        self.seen.groups.add(name)
        self._named = named
        if self.watch:
            self._depends = _held_through(self.record, self.capture)
            camera = self.camera
            light = getattr(camera, "light_source", None)
            self.seen.camera = _CameraView(
                CameraExtras.observe(camera, None, evaluate=False),
                (
                    _rounded(record_view(self.record, frozen=self._frozen)),
                    None if light is None else _rounded(light.get_center()),
                ),
                tuple(
                    (id(mob), _rounded(center))
                    for mob, center in _installed_centers(camera, self.capture)
                ),
            )

    def _note(
        self,
        leaves: list[Mobject],
        owners: Mapping[int, Mobject],
        drawn: Mapping[int, Mobject],
    ) -> None:
        """Note each drawable this capture paints: its box, source line and
        states.
        """
        camera = self.camera
        view = record_view(self.record, frozen=self._frozen)
        painted: dict[int, list[Mobject]] = {}
        for leaf in leaves:
            owner = owners.get(id(leaf))
            if owner is not None:
                painted.setdefault(id(owner), []).append(leaf)
        seen = self.seen
        seen.size = (camera.pixel_width, camera.pixel_height)
        for key, owner in drawn.items():
            origin = self.record.origin(owner)
            name = origin.id
            if owner is painted[key][0]:
                found = member_box(camera, view, owner, ink=True)
            else:
                found = pixel_box(camera, view, owner, ink=True)
            box = _pixel_box(found, camera.pixel_width, camera.pixel_height)
            seen.boxes[name] = _union(seen.boxes.get(name), box)
            # What the drawable paints itself: the leaves it owns here (a
            # surface's faces), none of what else its family holds, which is
            # drawn as drawables of their own.
            own = found if owner is painted[key][0] else None
            if own is None:
                for leaf in painted[key]:
                    own = _span_union(own, member_box(camera, view, leaf, ink=True))
            seen.ink[name] = _span_union(
                seen.ink.get(name),
                _kept_to(own, camera.pixel_width, camera.pixel_height),
            )
            identity = _content_identity(owner)
            if identity is not None:
                seen.content[name] = identity
            # A point cloud's ink is boxed from its points on the frame only
            # (:func:`~arachne.camera.projection.pixel_box`): never known
            # inside.
            seen.inside[name] = seen.inside.get(name, True) and (
                found is not None
                and not any(
                    draw_kind(mob) == "points" for mob in (owner, *painted[key])
                )
                and found[0] >= 0
                and found[1] >= 0
                and found[2] <= camera.pixel_width
                and found[3] <= camera.pixel_height
            )
            seen.order.append(name)
            seen.sources[name] = (
                None if origin.source_line is None else str(origin.source_line)
            )
            mobs = [owner, *(leaf for leaf in painted[key] if leaf is not owner)]
            # What it is drawn through changes it too.
            mobs.extend(self._depends.get(key, ()))
            seen.versions[name] = self._states(mobs)
            evaluated = self._evaluated_key(mobs)
            if evaluated is not None:
                seen.evaluated[name] = evaluated

    def _states(self, mobs: Sequence[Mobject]) -> tuple[NodeState | None, ...]:
        return tuple(self.record.node_state(mob, self.capture) for mob in mobs)

    def _evaluated_key(self, mobs: Sequence[Mobject]) -> bytes | None:
        """The content key of ``mobs`` as the evaluated instant holds them,
        when it changed any of them from its capture; else ``None``.
        """
        if not self.evaluated:
            return None
        states = self._states(mobs)
        if all(
            state is not None and state.matches(vars(mob))
            for mob, state in zip(mobs, states, strict=True)
        ):
            return None
        return _content_key(NodeState.of(mob) for mob in mobs)


def _holders(record: Record, capture: Capture) -> Iterator[tuple[Mobject, Mobject]]:
    """Each member of the frame's tree at ``capture`` under a holder of
    capture dependencies, with that holder, nearest first.
    """
    stack: list[tuple[Mobject, tuple[Mobject, ...]]] = [
        (mob, ()) for mob in reversed([*capture.draw_list(), *capture.moving])
    ]
    seen: set[int] = set()
    while stack:
        mob, above = stack.pop()
        if id(mob) in seen:
            continue
        seen.add(id(mob))
        state = record.node_state(mob, capture)
        if state is None:
            continue
        if dependencies(state):
            above = (mob, *above)
        for holder in above:
            yield mob, holder
        stack.extend((sub, above) for sub in reversed(state.submobjects))


def _reached(record: Record, capture: Capture, holder: Mobject) -> list[Mobject]:
    """The nodes ``holder``'s capture dependencies reach at ``capture``."""
    state = record.node_state(holder, capture)
    assert state is not None
    return [mob for mob, _ in record._walk(capture, dependencies(state))]


def _held_through(record: Record, capture: Capture) -> dict[int, list[Mobject]]:
    """For each member of the frame's tree under a holder of capture
    dependencies, the nodes they reach, by the member's id.
    """
    reached: dict[int, list[Mobject]] = {}
    found: dict[int, list[Mobject]] = {}
    for mob, holder in _holders(record, capture):
        if id(holder) not in reached:
            reached[id(holder)] = _reached(record, capture, holder)
        found.setdefault(id(mob), []).extend(reached[id(holder)])
    return found


def _refuse_dependencies(
    record: Record, capture: Capture, ids: Collection[str]
) -> None:
    """Raise :class:`ReplayUnsupported` for an id of ``ids`` naming a node
    drawn only through its holder, as a capture dependency.
    """
    done: set[int] = set()
    for _, holder in _holders(record, capture):
        if id(holder) in done:
            continue
        done.add(id(holder))
        for mob in _reached(record, capture, holder):
            name = record.origin(mob).id
            if name in ids:
                raise ReplayUnsupported(
                    f"{name} is drawn only through {record.origin(holder).id}, as"
                    " what its layer reads (a mask, or a window's content): it has"
                    " no footprint of its own and is not left out alone"
                )


def _paints_itself(mob: Mobject) -> bool:
    """Whether ``mob`` is a leaf a camera paints: it has points of its own and
    a kind of draw.
    """
    return bool(len(mob.points)) and draw_kind(mob) is not None


def _content_key(states: Iterable[NodeState | None]) -> bytes:
    """A digest of the values ``states`` hold (:func:`.record.content_fields`)."""
    digest = hashlib.blake2b(digest_size=16)
    for state in states:
        if state is None:
            digest.update(b"\x00")
            continue
        digest.update(b"\x01")
        for key, part, _ in content_fields(state):
            for data in (key.encode(), part):
                digest.update(len(data).to_bytes(4, "big"))
                digest.update(data)
    return digest.digest()


def _pixel_box(
    found: tuple[float, float, float, float] | None, width: int, height: int
) -> Box:
    """A box of floats as whole pixels holding it, one more on every side
    for antialiasing, kept to the frame; :data:`_NO_BOX` for none.
    """
    if found is None:
        return _NO_BOX

    def clamp(value: float, top: int) -> int:
        return min(max(int(value), 0), top)

    x0 = clamp(math.floor(found[0]) - 1, width)
    y0 = clamp(math.floor(found[1]) - 1, height)
    x1 = max(clamp(math.ceil(found[2]) + 1, width), x0)
    y1 = max(clamp(math.ceil(found[3]) + 1, height), y0)
    return (x0, y0, x1, y1)


def _kept_to(found: _Span | None, width: int, height: int) -> _Span | None:
    """A box of floats kept to the frame, ``None`` for none: a side outside
    the frame stands on its edge (:func:`_outside` tells a box kept to
    nothing).
    """
    if found is None:
        return None
    x0, y0, x1, y1 = (float(value) for value in found)
    return (
        min(max(x0, 0.0), width),
        min(max(y0, 0.0), height),
        min(max(x1, 0.0), width),
        min(max(y1, 0.0), height),
    )


def _outside(span: _Span) -> bool:
    """Whether a box kept to the frame holds none of it: the drawable lies
    wholly outside the frame.
    """
    return not (span[0] < span[2] and span[1] < span[3])


def _span_union(a: _Span | None, b: _Span | None) -> _Span | None:
    if a is None:
        return b
    if b is None:
        return a
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _content_identity(mob: Mobject) -> str | None:
    """What decides the picture a media object shows, ``None`` for anything
    else: the frame digest its asset's manifest lists for the frame on
    display, the digest of that frame's decoded pixels, which the decoder
    checks them against (:mod:`arachne.mobject.media.frames`). Two indices
    listing one file share it.
    """
    from arachne.mobject.media.objects import MediaObject

    if not isinstance(mob, MediaObject):
        return None
    media = mob._asset.manifest.media
    assert media is not None
    return media.frames[mob._frame].digest


def _union(a: Box | None, b: Box) -> Box:
    if a is None or a == _NO_BOX:
        return b
    if b == _NO_BOX:
        return a
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


@contextlib.contextmanager
def _replayable(session: Session) -> Iterator[None]:
    """Raise :class:`ReplayUnsupported` for a session that does not draw on
    Cairo, and for an instant the record can't draw.
    """
    _check(session)
    try:
        yield
    except (RecordRefused, Unrestorable) as error:
        raise ReplayUnsupported(str(error)) from error


def _drawn_path(session: Session) -> str:
    """The draw path the session's frames are drawn on
    (:func:`~arachne.frame_ir.painter.camera_path`), decided under the
    configuration the session was opened with, as its drawings decide it:
    under another, the camera's pixel size can disagree with the configured
    one, which sends a scene to Cairo for good.
    """
    from arachne.session import _under_its_settings

    def drawn(session: Session) -> str:
        camera = session.scene.renderer.camera
        path = session.draw_path if session.draw_path is not None else config.draw_path
        return camera_path(camera, path)

    return _under_its_settings(drawn)(session)


def _check(session: Session) -> None:
    """Raise :class:`ReplayUnsupported` unless the session's frames can be
    drawn again on Cairo, one camera drawing them.
    """
    camera = session.scene.renderer.camera
    drawn = _drawn_path(session)
    if drawn != "cairo":
        raise ReplayUnsupported(f"the session draws on {drawn!r}, not on 'cairo'")
    if isinstance(camera, MultiCamera):
        raise ReplayUnsupported(
            "the session's camera draws into displays of other cameras"
        )
    if session.record.refusal is not None:
        raise ReplayUnsupported(session.record.refusal)


def _draw(
    session: Session,
    t: Fraction,
    quality: str | None,
    ids: Collection[str] = (),
    *,
    remove: bool = False,
    watch: bool = False,
) -> _Seen:
    """Draw the frame at ``t`` whole, leaving out what ``ids`` stand for when
    ``remove`` is set, noting what it paints when ``watch`` is.
    """
    with _replayable(session):
        resolved = _resolve(session.record, t)
        leave_out = _Filter(session, resolved, ids, remove=remove, watch=watch)
        pixels = session._frame_leaving_out(t, quality, leave_out)
    seen = leave_out.seen
    seen.pixels = pixels
    return seen


def _described(session: Session) -> bool:
    """Whether the session's frames are painted from their XF description on
    the ``cpu`` route (``ir_cairo`` or ``core``), where no capture filter
    reaches what is painted.
    """
    from arachne.compose.session import route_of

    return _drawn_path(session) != "cairo" and route_of(session).name == "cpu"


def _watch(session: Session, t: Fraction, quality: str | None) -> _Seen:
    """What the frame at ``t`` paints, noted from the record (:class:`_Seen`,
    without pixels where the session's frames are described): drawn as the
    session draws it on Cairo, else drawn on Cairo painting nothing, since
    nothing of its pixels is read. The record, the capture lists and the
    camera's inputs are the same on every draw path, and so is what is
    noted.
    """
    if not _described(session):
        return _draw(session, t, quality, watch=True)
    camera = session.scene.renderer.camera
    if isinstance(camera, MultiCamera):
        raise ReplayUnsupported(
            "the session's camera draws into displays of other cameras"
        )
    if session.record.refusal is not None:
        raise ReplayUnsupported(session.record.refusal)
    try:
        resolved = _resolve(session.record, t)
        watch = _Filter(session, resolved, (), remove=False, watch=True, paint=False)
        session._drawing(
            quality,
            lambda drawing: _draw_answer(drawing, resolved, lambda play: None),
            leave_out=watch,
            draw_path="cairo",
        )
    except (RecordRefused, Unrestorable) as error:
        raise ReplayUnsupported(str(error)) from error
    return watch.seen


def drawables(
    session: Session, t: Fraction | float, quality: str | None = None
) -> Mapping[str, Box]:
    """The drawables of the frame at ``t``, in paint order, each with its
    box (``x0, y0, x1, y1``, half-open, y down) in pixels of the frame drawn
    at ``quality``: what it paints, with a pixel more on every side;
    ``(0, 0, 0, 0)`` for one that paints nothing.
    """
    return _draw(session, exact(t), quality, watch=True).boxes


def frame_without(
    session: Session,
    t: Fraction | float,
    ids: Collection[str],
    quality: str | None = None,
) -> np.ndarray:
    """The frame at ``t`` drawn whole without the drawables ``ids`` stand
    for, as the session draws it otherwise (:meth:`.Session.frame`), as an
    RGBA array. An id the frame does not hold leaves it as it is.
    """
    seen = _draw(session, exact(t), quality, ids, remove=True)
    assert seen.pixels is not None
    return seen.pixels


def object_map(
    session: Session,
    t: Fraction | float,
    ids: Sequence[str],
    quality: str | None = None,
) -> ObjectMap:
    """Where each of ``ids`` draws in the frame at ``t``: for each drawable
    an id stands for, the pixels the frame without it differs at, in any
    channel. An id the scene does not hold there is examined and empty. The
    map is not complete: a drawable no id stands for is untested.
    """
    instant = exact(t)
    return _map(
        session,
        instant,
        quality,
        _draw(session, instant, quality, ids, watch=True),
        ids,
    )


def _map(
    session: Session,
    t: Fraction,
    quality: str | None,
    seen: _Seen,
    ids: Sequence[str],
) -> ObjectMap:
    """The map of ``ids`` at ``t``, from ``seen``, the whole frame's draw
    there (which resolved ``ids``).
    """
    assert seen.pixels is not None
    whole = seen.pixels
    height, width = whole.shape[:2]
    objects: dict[str, Footprint] = {}
    for name in ids:
        if not seen.resolved.get(name) and name not in seen.groups:
            # Not held, or held painting nothing (points cleared): it draws
            # nothing here. A group holding nothing painted gets no entry.
            objects[name] = Footprint(
                _NO_BOX, np.zeros((0, 0), dtype=bool), source=seen.sources.get(name)
            )
    wanted = sorted(set().union(*(seen.resolved.get(name, ()) for name in ids)))
    for name in wanted:
        without = _draw(session, t, quality, [name], remove=True).pixels
        assert without is not None
        changed = np.any(without != whole, axis=2)
        rows = np.flatnonzero(changed.any(axis=1))
        if not rows.size:
            objects[name] = Footprint(
                _NO_BOX, np.zeros((0, 0), dtype=bool), source=seen.sources.get(name)
            )
            continue
        columns = np.flatnonzero(changed.any(axis=0))
        box = (int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1)
        objects[name] = Footprint(
            box,
            changed[box[1] : box[3], box[0] : box[2]],
            source=seen.sources.get(name),
        )
    return ObjectMap((height, width), objects, complete=False)


def changed_between(
    session: Session, t0: Fraction | float, t1: Fraction | float
) -> ChangedSet:
    """The drawables that changed between the frames at ``t0`` and ``t1``,
    for a session on any draw path of the ``cpu`` route.

    A drawable changed when the record holds another version of it, or of a
    leaf it paints, at one capture than at the other, or when it is drawn
    at one instant only. Where an instant is evaluated between captures,
    the drawables the evaluation changed are ``undecided`` unless their
    evaluated values are equal at both. ``camera`` is set when the camera's
    effective inputs differ by value (:class:`_CameraView`): its plain
    values and background, its projection and light, and the centres it
    holds fixed-orientation mobjects at.
    """
    quality = session._current_draw_quality()
    return _changed(
        _watch(session, exact(t0), quality), _watch(session, exact(t1), quality)
    )


def _changed(a: _Seen, b: _Seen) -> ChangedSet:
    """The changed set between two instants, from what each painted
    (:func:`changed_between`).
    """
    changed = set(a.versions).symmetric_difference(b.versions)
    undecided: set[str] = set()
    for name in set(a.versions) & set(b.versions):
        if name in a.evaluated or name in b.evaluated:
            if _key(a, name) != _key(b, name):
                undecided.add(name)
        elif not _same_versions(a.versions[name], b.versions[name]):
            changed.add(name)
    assert a.camera is not None
    assert b.camera is not None
    changed |= _reordered(a.order, b.order)
    camera = not a.camera.same(b.camera)
    return ChangedSet(frozenset(changed), frozenset(undecided), camera)


def moved_between(
    session: Session,
    t0: Fraction | float,
    t1: Fraction | float,
    quality: str | None = None,
) -> Mapping[str, float]:
    """How far each drawable painted at both ``t0`` and ``t1`` moved between
    their frames drawn at ``quality``, for a session on any draw path, read
    from the record and never from pixels: a frame painted from an earlier
    state paints the earlier place, so no painted box is read.

    A drawable's move is the largest shift of any side of the box of what
    it paints itself (a leaf's own draw, none of its children's; a surface's
    faces), in pixels of the frame at ``quality`` (the size the scene was
    executed at when ``None``), each box kept to the frame: a drawable
    outside the frame at both instants has not moved. A media object
    whose content identity differs between the instants (the digest of the
    frame on display's decoded pixels, as its asset's manifest lists it, not
    the frame's index) moved by ``math.inf``. A drawable that paints nothing
    at one of the instants, or is drawn at one only, has no move and is not
    listed. The camera moving moves every drawable's box.
    """
    return _moved(
        _watch(session, exact(t0), quality), _watch(session, exact(t1), quality)
    )


def _moved(a: _Seen, b: _Seen) -> dict[str, float]:
    """The moved set between two instants, from what each painted
    (:func:`moved_between`), at one size.
    """
    assert None in (a.size, b.size) or a.size == b.size, (a.size, b.size)
    moved: dict[str, float] = {}
    for name in sorted(set(a.ink) & set(b.ink)):
        before, after = a.ink[name], b.ink[name]
        if before is None or after is None:
            continue
        if a.content.get(name) != b.content.get(name):
            moved[name] = math.inf
            continue
        if _outside(before) and _outside(after):
            # Outside the frame at both: nothing of it moved in the frame,
            # wherever the sides kept to its edges went.
            moved[name] = 0.0
            continue
        moved[name] = max(abs(x - y) for x, y in zip(before, after, strict=True))
    return moved


def _reordered(first: Sequence[str], second: Sequence[str]) -> set[str]:
    """The drawables of both paint orders whose place among the others
    changed: those outside a longest run the two orders share, each drawable
    at the place it is painted last (on top).
    """
    common = set(first) & set(second)

    def last(order: Sequence[str]) -> list[str]:
        places = {name: k for k, name in enumerate(order) if name in common}
        return sorted(places, key=places.__getitem__)

    a, b = last(first), last(second)
    if a == b:
        return set()
    place = {name: k for k, name in enumerate(a)}
    sequence = [place[name] for name in b]
    # A longest increasing run of ``sequence`` (patience sorting).
    tails: list[int] = []
    tail_at: list[int] = []
    before = [-1] * len(sequence)
    for k, value in enumerate(sequence):
        slot = bisect.bisect_left(tails, value)
        if slot:
            before[k] = tail_at[slot - 1]
        if slot == len(tails):
            tails.append(value)
            tail_at.append(k)
        else:
            tails[slot] = value
            tail_at[slot] = k
    kept: set[str] = set()
    k = tail_at[-1]
    while k >= 0:
        kept.add(b[k])
        k = before[k]
    return set(b) - kept


def _key(seen: _Seen, name: str) -> bytes:
    found = seen.evaluated.get(name)
    return found if found is not None else _content_key(seen.versions[name])


def _same_versions(
    a: tuple[NodeState | None, ...], b: tuple[NodeState | None, ...]
) -> bool:
    return len(a) == len(b) and all(x is y for x, y in zip(a, b, strict=True))


def _render_grid(
    session: Session,
) -> tuple[Fraction, tuple[Fraction, ...], tuple[tuple[int, int], ...]]:
    """The frames a render of the session writes: the frame rate, each
    frame's instant, and each play's frames as a half-open span of frame
    numbers (:class:`SessionFrames`).
    """
    rates = {
        play.frame_rate
        for play in session.record.plays
        if not play.skipped and play.frame_rate is not None
    }
    if len(rates) > 1:
        raise ReplayUnsupported(
            "the scene's plays were drawn at different frame rates: "
            + ", ".join(str(rate) for rate in sorted(rates))
        )
    fps: Fraction = rates.pop() if rates else session._render_frame_rate()
    instants: list[Fraction] = []
    plays: list[tuple[int, int]] = []
    for play in session.record.plays:
        if play.skipped:
            continue
        found = frames_in(play.start, play.end, fps)
        if found:
            plays.append((len(instants), len(instants) + len(found)))
            instants.extend(found)
    if not session.record.plays:
        final = session.record.final
        assert final is not None, "the scene has not finished"
        instants, plays = [final.instant], [(0, 1)]
    return fps, tuple(instants), tuple(plays)


class _Watches:
    """What a session's frames at the last few instants asked paint, noted
    from the record at one quality (:func:`_watch`), kept by instant: the
    changed set and the moved set of a pair of frames read both frames, and
    consecutive pairs share one. Nothing is kept past a change of the
    session's record.
    """

    #: Instants kept.
    keep = 4

    def __init__(self, session: Session, quality: str | None) -> None:
        self.session = session
        self.quality = quality
        self._record: Record | None = None
        self._kept: OrderedDict[Fraction, _Seen] = OrderedDict()

    def seen(self, t: Fraction) -> _Seen:
        record = self.session.record
        if record is not self._record:
            self._kept.clear()
            self._record = record
        found = self._kept.get(t)
        if found is None:
            found = _watch(self.session, t, self.quality)
            self._kept[t] = found
            while len(self._kept) > self.keep:
                self._kept.popitem(last=False)
        else:
            self._kept.move_to_end(t)
        return found


class SessionFrames:
    """A session's frames as a render writes them (``arachne_compare.Frames``):
    each play's frames of the global grid at the frame rate the render draws
    at, but a skipped play's, drawn at ``quality`` (:meth:`.Session.frame`);
    a scene that plays nothing is its final frame alone, as a render saves
    it. Only a session whose frames can be drawn again on Cairo is taken.

    ``plays`` are each play's frames as a half-open span of frame numbers;
    ``fps`` is the frame rate.
    """

    def __init__(self, session: Session, quality: str | None = None) -> None:
        _check(session)
        self.session = session
        self.quality = quality
        self.fps, self.instants, self.plays = _render_grid(session)

    def __len__(self) -> int:
        return len(self.instants)

    def instant(self, i: int) -> Fraction:
        return self.instants[i]

    def frame(self, i: int) -> np.ndarray:
        return np.asarray(self.session.frame(self.instants[i], self.quality))


class ReplayMaps:
    """The object maps of two sessions' frames, drawn again on Cairo: the
    comparator's map source (``arachne_compare.MapSource``) for a reference
    and a candidate drawn at ``quality``, frame ``i`` being the ``i``-th
    frame of each one's :class:`SessionFrames`.

    :meth:`boxes` gives each side's drawables, from which the comparator
    chooses the ids it examines; :meth:`map` examines them on one side, so
    an id chosen for what one side shows is examined on the other too.
    :meth:`changed` is the candidate's changed set between two of its
    frames, the comparator's ``changed``, and :meth:`moved` its moved set
    (:func:`moved_between`), the comparator's ``moved``.

    A footprint :meth:`map` gives is ``whole`` when the box of what its
    drawable paints, unclipped, lies inside the frame and meets the box of
    no other drawable the frame lists (:func:`drawables`): nothing else can
    hide any of it or be drawn over it, so the pixels its removal changes
    are its whole picture. Otherwise ``whole`` is ``None``: not known; so
    it is for every footprint of a frame on the ``gpu`` route, or under a
    camera that paints a picture behind (:func:`_removal_shows_whole`).
    """

    def __init__(
        self, reference: Session, candidate: Session, quality: str | None = None
    ) -> None:
        self.quality = quality
        self.sessions = {"reference": reference, "candidate": candidate}
        self.frames = {
            "reference": SessionFrames(reference, quality),
            "candidate": SessionFrames(candidate, quality),
        }
        self._watches = _Watches(candidate, quality)

    def boxes(self, frame: int) -> tuple[Mapping[str, Box], Mapping[str, Box]]:
        return (
            drawables(
                self.sessions["reference"],
                self.frames["reference"].instant(frame),
                self.quality,
            ),
            drawables(
                self.sessions["candidate"],
                self.frames["candidate"].instant(frame),
                self.quality,
            ),
        )

    def map(self, side: str, frame: int, ids: Sequence[str] | None) -> ObjectMap:
        session = self.sessions[side]
        t = exact(self.frames[side].instant(frame))
        if ids is None:
            ids = list(drawables(session, t, self.quality))
        seen = _draw(session, t, self.quality, ids, watch=True)
        found = _map(session, t, self.quality, seen, ids)
        if not _removal_shows_whole(session, seen):
            return found
        return _alone_whole(found, seen)

    def changed(self, i: int, j: int) -> ChangedSet:
        frames = self.frames["candidate"]
        return _changed(
            self._watches.seen(exact(frames.instant(i))),
            self._watches.seen(exact(frames.instant(j))),
        )

    def moved(self, i: int, j: int) -> Mapping[str, float]:
        frames = self.frames["candidate"]
        return _moved(
            self._watches.seen(exact(frames.instant(i))),
            self._watches.seen(exact(frames.instant(j))),
        )


def _removal_shows_whole(session: Session, seen: _Seen) -> bool:
    """Whether the pixels a drawable's removal changes in the frame ``seen``
    noted can be all of its picture: on the ``cpu`` route, under a camera
    that paints one colour behind everything. A stack on the ``gpu`` route
    composes layers (masks, blurs, windows) over leaves after the capture
    filter noted them, and a picture painted behind (a background image or
    array) can hold a drawable's own colours where it stands; neither is
    read here, so no footprint is known whole there.
    """
    from arachne.compose.session import route_of

    if route_of(session).name != "cpu":
        return False
    view = seen.camera
    inputs = view.inputs if view is not None else None
    if inputs is None:
        return False
    return (
        inputs.background is None
        and dict(inputs.values).get("background_image") is None
    )


def _alone_whole(found: ObjectMap, seen: _Seen) -> ObjectMap:
    """``found`` with each footprint ``whole`` whose drawable's box, as
    ``seen`` noted it, lies inside the frame and meets no other drawable's
    box there (:class:`ReplayMaps`).
    """
    boxes = {name: box for name, box in seen.boxes.items() if box != _NO_BOX}
    objects = {}
    for name, footprint in found.objects.items():
        box = boxes.get(name)
        if (
            box is not None
            and seen.inside.get(name, False)
            and not any(
                _meets(box, other) for key, other in boxes.items() if key != name
            )
        ):
            footprint = replace(footprint, whole=True)
        objects[name] = footprint
    return ObjectMap(found.size, objects, complete=found.complete)


def _meets(a: Box, b: Box) -> bool:
    """Whether two half-open boxes share a pixel."""
    return bool(a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3])


#: Why a frame has no report of its own (:class:`ReportUnavailable`).
REFUSALS = frozenset(
    {
        "partial_capture",
        "no_report",
        "multi_camera",
        "record_refused",
        "not_core",
        "quality",
    }
)

#: The side of the squares of pixels the core's report is read in, one at a
#: time, each reduced to masks before the next is read.
_TILE = 64


class ReportUnavailable(Exception):
    """A frame whose pixels and object map cannot come from one draw by the
    core, and why (``reason``, one of :data:`REFUSALS`):

    - ``partial_capture``: a capture of a camera drawn from its own captures
      was drawn over an earlier picture, whose leaves its report cannot name
      (:class:`~arachne.frame_ir.contributors.LiveFrame`);
    - ``no_report``: the frame was drawn by a painter whose report is not
      read, such as one made for a single restored frame;
    - ``multi_camera``: the camera draws into displays of other cameras;
    - ``record_refused``: the record cannot draw the scene or the instant,
      or the scene's code recorded a finding that refuses drawing it;
    - ``not_core``: the session's frames are not drawn by the core; on Cairo
      their maps come from drawing them again (:class:`ReplayMaps`);
    - ``quality``: a quality whose pixel size is not the one the session was
      executed at, which the core does not draw the session's frames at;
      refused before the camera or the scene's draw path is touched.

    ``deltas`` holds what a refused draw handed the core before it was
    refused (``partial_capture``, ``no_report``, or ``record_refused`` when
    the record refused the instant as it was drawn), in order, as
    :attr:`ReportedFrame.deltas` does: a stream replayed from them stays
    whole. It is empty where nothing was handed.
    """

    def __init__(self, reason: str, detail: str, deltas: Sequence[Delta] = ()) -> None:
        assert reason in REFUSALS, reason
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail
        self.deltas = tuple(deltas)


@dataclass(frozen=True)
class ReportedFrame:
    """One frame drawn by the core and what that draw reported.

    ``pixels`` is the frame drawn (RGBA, read-only), and ``core_pixels`` the
    core's frame alone, before Cairo paints the overlay over it: the core's
    stream drawn again as the draw left it, nothing applied between, which
    gives the same bytes; ``pixels`` itself where the frame has no overlay
    leaf. ``map`` is complete: a
    footprint for every drawable the frame's stream orders, a pixel in it
    where a leaf of the drawable is reported shown, and examined and empty
    where none is (:func:`reported_frame`). ``core_map`` is the map of
    ``core_pixels``, from the same draw's report: the core's own leaves
    before Cairo's overlay is composited over them, reduced as ``map`` is,
    so a surface under an opaque overlay leaf is shown there, and a
    drawable of ``overlay`` is examined and empty; it is ``map`` itself
    where the frame has no overlay leaf. ``overlay`` holds the drawables
    Cairo painted over the core's frame (fixed in the frame, images, fills
    through a background image). ``deltas`` holds every XF delta the draw
    handed the core, in order, their geometry snapped: one, or one per
    capture of a camera drawn from its own captures, all of the one stream
    the report is read from (there a play's static picture is drawn by the
    camera's captures too; a frame drawn from the record draws none).
    ``delta`` is the last
    of them, and ``seq`` its sequence number in the painter's stream:
    consecutive from 0 while every frame of the stream is drawn through
    this call. ``provenance`` says where the answer
    came from: ``painter`` (``"core"``), ``fresh`` (the frame was drawn by
    the call, not taken from kept frames), ``instant``, ``live_whole``
    (whether it was a whole capture of a camera drawn from its own captures),
    ``deltas`` (``len(deltas)``) and ``table_ids_agree``.

    The map names each drawable by the stable id the session's record gives
    it, as its changed sets and replays do. The deltas' object table names a
    slot by the process's origin of its mobject when the slot was made, and
    executing another session renumbers that table: in a process that opened
    a session after this one, the table can name a slot otherwise than the
    map (``?#<n>``). ``table_ids_agree`` is false when it does, for a drawable
    of the frame; a consumer that reads the deltas' names with the map
    refuses such a frame. A delta sent is never renamed.
    """

    pixels: np.ndarray = field(repr=False)
    core_pixels: np.ndarray = field(repr=False)
    map: ObjectMap = field(repr=False)
    core_map: ObjectMap = field(repr=False)
    overlay: frozenset[str]
    delta: Delta = field(repr=False)
    deltas: tuple[Delta, ...] = field(repr=False)
    seq: int
    provenance: Mapping[str, object]


def reported_frame(
    session: Session,
    t: Fraction | float,
    quality: str | None = None,
    *,
    parts: bool = False,
) -> ReportedFrame:
    """The frame at ``t`` drawn by the core at ``quality``, with its object
    map from the same draw's report (:class:`ReportedFrame`).

    The frame is drawn by the call, on a drawing it holds while it runs,
    taking no frame from those the session keeps and keeping none, and the
    painter that drew it is read before anything else draws; neither the
    session's kept frames nor what any painter drew last is consulted. A
    pixel is in a drawable's footprint where a leaf of it is reported shown
    there. The footprint is ``whole`` only when it is known to be the
    drawable's whole picture: the box of what the drawable paints, unclipped,
    lies inside the frame (from the record), none of the pixels the report
    places it at lies on the frame's outermost rows or columns, and at none
    of them is a leaf of it hidden where another drawable's leaf lies above
    it, or where the pixel's sub-samples order its leaves both ways beside
    another drawable's. A drawable hidden only by itself (a closed surface's
    back faces) stays whole; anything the report cannot tell apart is not.
    A face's own entry is whole only where it is hidden nowhere. With
    ``parts``, each face of a face group
    is an entry too, named ``"<id>/<part>"`` (a stable id ends in ``#<n>``,
    so no drawable's id has this form), its ``parent`` the group's id.

    Raises :class:`ReportUnavailable` with its reason where the frame cannot
    be answered so.
    """
    _, found = _reported(session, exact(t), quality, parts)
    if isinstance(found, ReportUnavailable):
        raise found
    return found


def _unreportable(session: Session, quality: str | None) -> ReportUnavailable | None:
    """Why no frame of ``session`` can be reported at ``quality``, before
    anything is drawn; ``None`` when one may be. An incompatible quality is
    refused before the camera is resized or the scene's draw path decided.
    """
    from arachne.compose.session import route_of
    from arachne.constants import QUALITIES
    from arachne.lint.raised import drawing_refusal

    if quality is not None:
        if quality not in QUALITIES:
            raise ValueError(
                f"Unknown quality {quality!r}: one of {', '.join(QUALITIES)}."
            )
        size = (QUALITIES[quality]["pixel_height"], QUALITIES[quality]["pixel_width"])
        if size != session._executed_shape:
            return ReportUnavailable(
                "quality",
                f"{quality} is {size[1]} x {size[0]}; the core draws the session's"
                f" frames at the size it was executed at,"
                f" {session._executed_shape[1]} x {session._executed_shape[0]}",
            )
    if route_of(session).name != "cpu":
        return ReportUnavailable(
            "not_core", f"the session draws on the {route_of(session).name} route"
        )
    camera = session.scene.renderer.camera
    if isinstance(camera, MultiCamera):
        return ReportUnavailable(
            "multi_camera", "the session's camera draws into displays of other cameras"
        )
    # The camera at the size it is drawn at, so the path is the one its
    # drawing decides.
    session._use_quality(quality)
    drawn = _drawn_path(session)
    if drawn != "core":
        return ReportUnavailable(
            "not_core", f"the session draws on {drawn!r}, not on 'core'"
        )
    if session.record.refusal is not None:
        return ReportUnavailable("record_refused", session.record.refusal)
    finding = drawing_refusal(session.record)
    if finding is not None:
        return ReportUnavailable("record_refused", str(finding))
    return None


def _reported(
    session: Session,
    t: Fraction,
    quality: str | None,
    parts: bool,
    watched: Callable[[Fraction], _Seen] | None = None,
) -> tuple[np.ndarray | None, ReportedFrame | ReportUnavailable]:
    """The frame at ``t`` drawn by the core, and its report or why there is
    none; the pixels are ``None`` where nothing was drawn. ``watched`` gives
    what the record paints at an instant at ``quality`` (:func:`_watch`), as
    a caller keeps it.
    """
    from arachne.compose.session import refuse_pictures
    from arachne.lint.raised import RaisedFinding

    refused = _unreportable(session, quality)
    if refused is not None:
        return None, refused
    # A named error refusing the scene before anything is drawn is a
    # refusal; one raised while drawing stays an error.
    try:
        refuse_pictures(session, session.record)
    except RaisedFinding as error:
        return None, ReportUnavailable("record_refused", str(error))
    try:
        found: tuple[np.ndarray | None, ReportedFrame | ReportUnavailable] = (
            session._drawing(quality, lambda drawing: _draw_reported(drawing, t, parts))
        )
    except (RecordRefused, Unrestorable) as error:
        return None, ReportUnavailable("record_refused", str(error))
    pixels, answer = found
    if isinstance(answer, ReportUnavailable):
        return found
    return pixels, _contained(session, t, quality, answer, watched)


def _contained(
    session: Session,
    t: Fraction,
    quality: str | None,
    answer: ReportedFrame,
    watched: Callable[[Fraction], _Seen] | None = None,
) -> ReportedFrame:
    """``answer`` with a footprint ``whole``, in its map and its core's map,
    only where the box of what its drawable paints, unclipped, lies inside
    the frame, as the record says
    (:func:`_watch`). Where the record's draw and the core's split a
    drawable differently (a surface drawn face by face on Cairo, or by a
    camera's own captures), a drawable the record does not note is inside
    when every drawable noted under it is, and else as the one it is noted
    under is; one noted nowhere is not whole.
    """
    try:
        if watched is None:
            inside = _watch(session, t, quality).inside
        else:
            inside = watched(t).inside
    except ReplayUnsupported:
        inside = {}
    parents = _parents(session, (t,))
    decided: dict[str, bool] = {}

    def noted(name: str) -> bool:
        if name in inside:
            return inside[name]
        under = [
            value for below, value in inside.items() if name in _lineage(parents, below)
        ]
        if under:
            return all(under)
        return next(
            (inside[above] for above in _lineage(parents, name) if above in inside),
            False,
        )

    def contained(found: ObjectMap) -> ObjectMap:
        objects = {}
        for name, footprint in found.objects.items():
            owner = footprint.parent if footprint.parent is not None else name
            if owner not in decided:
                decided[owner] = noted(owner)
            if footprint.whole and not decided[owner]:
                footprint = replace(footprint, whole=False)
            objects[name] = footprint
        return ObjectMap(found.size, objects, complete=found.complete)

    found = contained(answer.map)
    core_map = found if answer.core_map is answer.map else contained(answer.core_map)
    return replace(answer, map=found, core_map=core_map)


def _no_static(play: PlayRecord) -> None:
    """No static picture: a painter describes every frame whole."""
    return None


def _draw_reported(
    drawing: Drawing, t: Fraction, parts: bool
) -> tuple[np.ndarray | None, ReportedFrame | ReportUnavailable]:
    """Draw the frame at ``t`` with ``drawing`` and read its painter's
    report before the drawing ends.
    """
    from arachne.frame_ir.core_painter import CorePainter

    if drawing.draw_path != "core" or drawing.stack is not None:
        return None, ReportUnavailable(
            "not_core", f"the session draws on {drawing.draw_path!r}, not on 'core'"
        )
    resolved = _resolve(drawing.record, t)
    # A camera drawn from its own captures draws the play's static picture
    # first, fresh, and the frame's captures over it.
    static = drawing.static if drawing.captured else _no_static
    kept: list[Delta] = []
    try:
        with _kept(drawing) as kept:
            pixels = np.array(_draw_answer(drawing, resolved, static))
    except (RecordRefused, Unrestorable) as error:
        # What the draw handed the core before it was refused is kept.
        return None, ReportUnavailable("record_refused", str(error), kept)
    pixels.setflags(write=False)
    sent = tuple(kept)
    painter: object = None
    # Each capture of the scene's camera is one frame of the core, but in a
    # scene that fell back to the camera's own draw. A restored frame is
    # drawn by a painter of its own (``restored``): the drawing's painter
    # has then drawn nothing.
    if sent and not (drawing.captured and fell_back(drawing.camera, "core")):
        painter = _stream_painter(drawing)
    if not isinstance(painter, CorePainter) or painter.last is None:
        return pixels, ReportUnavailable(
            "no_report",
            "the frame was not drawn by the core painter whose report is read"
            " (a painter made for one restored frame, or the camera's own draw)",
            sent,
        )
    if not painter.whole:
        return pixels, ReportUnavailable(
            "partial_capture",
            "the camera's capture was drawn over an earlier picture",
            sent,
        )
    try:
        found, core_map, overlay, agree = _report_map(painter, drawing.record, parts)
    except LiveFrame as error:
        return pixels, ReportUnavailable("partial_capture", str(error), sent)
    core_pixels = pixels
    if painter.core.overlay_entries():
        view = painter.state.view
        assert view is not None
        core_pixels = np.array(
            painter.core.draw(
                view["pixel_width"],
                view["pixel_height"],
                threads=painter.threads,
                overlay=False,
            )
        )
        core_pixels.setflags(write=False)
    delta = painter.last
    provenance = {
        "painter": "core",
        "fresh": True,
        "instant": t,
        "live_whole": bool(drawing.captured),
        "deltas": len(sent),
        "table_ids_agree": agree,
    }
    return pixels, ReportedFrame(
        pixels=pixels,
        core_pixels=core_pixels,
        map=found,
        core_map=core_map,
        overlay=overlay,
        delta=delta,
        deltas=sent,
        seq=delta.seq,
        provenance=MappingProxyType(provenance),
    )


def _stream_painter(drawing: Drawing) -> CorePainter | None:
    """The core painter whose stream a draw with ``drawing`` hands its
    deltas to, once it exists: the scene camera's live painter where frames
    are described from the camera's captures, else the drawing's own.
    """
    from arachne.frame_ir.core_painter import CorePainter
    from arachne.frame_ir.live import live_painter

    found: object = drawing.painter
    if drawing.captured:
        live = live_painter(drawing.camera)
        found = None if live is None else live.painter(drawing.camera)
    return found if isinstance(found, CorePainter) else None


@contextlib.contextmanager
def _kept(drawing: Drawing) -> Iterator[list[Delta]]:
    """Every delta a draw with ``drawing`` hands its core painter's stream
    (:func:`_stream_painter`), in order, filled in as the draw ends: the
    painter keeps them while it runs (``CorePainter.keep``), one the draw
    makes from its first, and keeps nothing more after unless it did before.
    """
    from arachne.frame_ir.core_painter import CorePainter

    found: list[Delta] = []
    marks: dict[int, tuple[CorePainter, bool, int]] = {}
    before = _stream_painter(drawing)
    if before is not None:
        marks[id(before)] = (before, before.keep, len(before.deltas))
        before.keep = True
    made = CorePainter.keep_all
    CorePainter.keep_all = True
    try:
        yield found
    finally:
        CorePainter.keep_all = made
        after = _stream_painter(drawing)
        if after is not None and id(after) not in marks:
            marks[id(after)] = (after, made, 0)
        for painter, keep, start in marks.values():
            if painter is after:
                found.extend(painter.deltas[start:])
            if not keep:
                del painter.deltas[start:]
            painter.keep = keep


def _slot_ids(painter: CorePainter, record: Record) -> dict[int, str]:
    """Each slot of the painter's stream named by the stable id ``record``
    gives its mobject, the id its changed sets and replays use. The stream's
    own object table holds the process's origin of each mobject when its
    slot was made, which another session's execution renumbers.
    """
    return {slot: record.origin(mob).id for mob, slot in painter.stream._slots.values()}


def _report_map(
    painter: CorePainter, record: Record, parts: bool
) -> tuple[ObjectMap, ObjectMap, frozenset[str], bool]:
    """The complete map of the painter's last frame from its report, read in
    tiles; the core's own map of that frame, from its report before Cairo's
    overlay leaves are composited over it (the map itself where the frame
    has none); the drawables of its overlay, by ``record``'s stable ids; and
    whether the stream's object table names every drawable of the frame as
    the map does.
    """
    from arachne.frame_ir import contributors

    state = painter.state
    view = state.view
    assert view is not None
    width, height = int(view["pixel_width"]), int(view["pixel_height"])
    named = _slot_ids(painter, record)
    objects = {
        slot: (named.get(slot, stable), line)
        for slot, (stable, line) in state.objects.items()
    }
    # Every drawable the stream orders, in paint order, with its source.
    held: dict[str, str | None] = {}
    groups: dict[str, list[int]] = {}
    agree = True
    for _, slot, part in state.order:
        stable, line = objects[slot]
        agree = agree and stable == state.objects[slot][0]
        held.setdefault(stable, line or None)
        if parts and state.records[slot].kind == "face_group":
            groups.setdefault(stable, []).append(part)
    entries = painter.core.overlay_entries()
    overlay = frozenset(objects[slot][0] for _, slot, _ in entries)
    composed = _Reduction(width, height, objects, groups, held)
    core = _Reduction(width, height, objects, groups, held) if entries else None
    reasons = contributors.round_cap_dots(painter.core) if entries else {}
    for y0 in range(0, height, _TILE):
        for x0 in range(0, width, _TILE):
            box = (x0, y0, min(x0 + _TILE, width), min(y0 + _TILE, height))
            composed.add(painter.contributors(box))
            if core is not None:
                # The core's own leaves, as the painter reads them before it
                # composites the overlay's over them.
                core.add(
                    contributors.with_reasons(
                        contributors.from_core(
                            painter.core.contributors(*box), state.objects
                        ),
                        reasons,
                    )
                )
    found = composed.map(height, width)
    return (
        found,
        found if core is None else core.map(height, width),
        overlay,
        agree,
    )


class _Reduction:
    """A frame's report reduced to footprints tile by tile
    (:func:`_report_map`): where each drawable, and with ``groups`` each of
    their faces, is shown, and whether it is hidden by another drawable or
    lies on the frame's outermost rows or columns.
    """

    def __init__(
        self,
        width: int,
        height: int,
        objects: Mapping[int, tuple[str, str]],
        groups: Mapping[str, list[int]],
        held: Mapping[str, str | None],
    ) -> None:
        self.width, self.height = width, height
        self.objects = objects
        self.groups = groups
        self.held = dict(held)
        self.shown: dict[str, list[int]] = {}
        self.hidden: set[str] = set()
        self.edge: set[str] = set()

    def add(self, found: Mapping[tuple[int, int], PixelContributors]) -> None:
        objects, groups, held = self.objects, self.groups, self.held
        shown, hidden, edge = self.shown, self.hidden, self.edge
        width = self.width
        last_x, last_y = width - 1, self.height - 1
        for (x, y), pixel in found.items():
            here: set[str] = set()
            seen_here: set[str] = set()
            leaves = pixel.leaves
            owners = [objects.get(leaf.object, (leaf.id,))[0] for leaf in leaves]
            mixed = len({o for o in owners if o is not None}) > 1
            for index, (leaf, owner) in enumerate(zip(leaves, owners, strict=True)):
                if owner is None:
                    continue
                held.setdefault(owner, None)
                face = f"{owner}/{leaf.part}" if owner in groups else None
                here.add(owner)
                if face is not None:
                    here.add(face)
                if leaf.shown:
                    seen_here.add(owner)
                    if face is not None:
                        seen_here.add(face)
                    continue
                if face is not None:
                    hidden.add(face)
                # Hidden by another drawable (one above it, or one beside
                # it where the sub-samples order the leaves both ways),
                # not by itself alone.
                if (pixel.crossing and mixed) or any(
                    other is not None and other != owner
                    for other in owners[index + 1 :]
                ):
                    hidden.add(owner)
            at = y * width + x
            for shown_name in seen_here:
                shown.setdefault(shown_name, []).append(at)
            hidden |= here - seen_here
            if x in (0, last_x) or y in (0, last_y):
                edge |= here

    def map(self, height: int, width: int) -> ObjectMap:
        footprints: dict[str, Footprint] = {}
        entries: list[tuple[str, str | None, str | None]] = []
        for name, source in self.held.items():
            entries.append((name, None, source))
            entries.extend(
                (f"{name}/{part}", name, source)
                for part in sorted(set(self.groups.get(name, ())))
            )
        for name, parent, source in entries:
            found = self.shown.get(name)
            if not found:
                footprints[name] = Footprint(
                    _NO_BOX,
                    np.zeros((0, 0), dtype=bool),
                    parent=parent,
                    source=source,
                    whole=False,
                )
                continue
            ys, xs = np.divmod(np.asarray(found, dtype=np.int64), width)
            box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            mask = np.zeros((box[3] - box[1], box[2] - box[0]), dtype=bool)
            mask[ys - box[1], xs - box[0]] = True
            footprints[name] = Footprint(
                box,
                mask,
                parent=parent,
                source=source,
                whole=name not in self.hidden and name not in self.edge,
            )
        return ObjectMap((height, width), footprints, complete=True)


def _parents(session: Session, instants: Iterable[Fraction]) -> dict[str, str]:
    """The id each drawable of ``session``'s tree at ``instants`` is held
    under, the first instant's where they differ.
    """
    parents: dict[str, str] = {}
    for instant in instants:
        for node in session.state_at(instant).nodes:
            for child in node.children:
                parents.setdefault(child, node.id)
    return parents


def _lineage(parents: Mapping[str, str], name: str) -> list[str]:
    """The ids ``name`` is held under, nearest first."""
    above = []
    while name in parents:
        name = parents[name]
        above.append(name)
    return above


class _ReportedFrames:
    """One side's frames of a :class:`ReportedMaps` (``arachne_compare.
    Frames``): each frame's pixels from the draw its map comes from.
    """

    def __init__(self, maps: ReportedMaps, side: str) -> None:
        self._maps = maps
        self.side = side
        self.fps, self.instants, self.plays = _render_grid(maps.sessions[side])

    def __len__(self) -> int:
        return len(self.instants)

    def instant(self, i: int) -> Fraction:
        return self.instants[i]

    def frame(self, i: int) -> np.ndarray:
        pixels, found = self._maps._entry(self.side, i)
        if pixels is None:
            assert isinstance(found, ReportUnavailable)
            raise found
        return pixels


class ReportedMaps:
    """The object maps of two sessions' frames drawn by the core, each from
    the core's report of the draw that made the frame: the comparator's map
    source (``arachne_compare.MapSource``) for a reference and a candidate
    drawn at ``quality``, frame ``i`` being the ``i``-th frame of each as a
    render writes them (:class:`SessionFrames`).

    ``frames`` holds each side's frames, whose pixels are those of the
    :class:`ReportedFrame` its map comes from, so the comparator's frame
    ``i`` and map ``i`` are one draw. The last :attr:`keep` frames of each
    session are kept by frame number, and a frame asked again after that is
    drawn again, in any order. :meth:`boxes` answers ``None``, so each map
    is asked whole; :meth:`map` answers ``None`` for a frame with no report,
    whose reason is kept in ``refused`` by side and frame number. Such a
    frame's pixels are the ones its draw made, where it made any.
    :meth:`changed` is the candidate's changed set between two frames, and
    :meth:`moved` its moved set (:func:`moved_between`); neither draws a
    frame. ``plays`` and ``fps`` are the candidate's. With ``parts``, faces
    are entries of the maps (:func:`reported_frame`).
    """

    #: Frames kept per session.
    keep = 4

    def __init__(
        self,
        reference: Session,
        candidate: Session,
        quality: str | None = None,
        *,
        parts: bool = False,
    ) -> None:
        for session in (reference, candidate):
            refused = _unreportable(session, quality)
            if refused is not None:
                raise refused
        self.quality = quality
        self.parts = parts
        self.sessions = {"reference": reference, "candidate": candidate}
        self.refused: dict[tuple[str, int], str] = {}
        shared: OrderedDict[
            int, tuple[np.ndarray | None, ReportedFrame | ReportUnavailable]
        ] = OrderedDict()
        self._kept = {
            "reference": shared,
            "candidate": shared if candidate is reference else OrderedDict(),
        }
        # The ids each reported frame's map holds, kept past its pixels:
        # what :meth:`changed` reconciles with, without drawing.
        held: dict[int, frozenset[str]] = {}
        self._held = {
            "reference": held,
            "candidate": held if candidate is reference else {},
        }
        self.frames = {
            "reference": _ReportedFrames(self, "reference"),
            "candidate": _ReportedFrames(self, "candidate"),
        }
        self.plays: Sequence[tuple[int, int]] = self.frames["candidate"].plays
        self.fps: Fraction = self.frames["candidate"].fps
        # What the record paints at each side's last few instants: a
        # reported frame reads it, and so do the changed and moved sets.
        watches = _Watches(reference, quality)
        if candidate is not reference:
            watches_candidate = _Watches(candidate, quality)
        else:
            watches_candidate = watches
        self._watches = {"reference": watches, "candidate": watches_candidate}

    def _entry(
        self, side: str, frame: int
    ) -> tuple[np.ndarray | None, ReportedFrame | ReportUnavailable]:
        kept = self._kept[side]
        found = kept.get(frame)
        if found is None:
            found = _reported(
                self.sessions[side],
                exact(self.frames[side].instant(frame)),
                self.quality,
                self.parts,
                self._watches[side].seen,
            )
            kept[frame] = found
            while len(kept) > self.keep:
                kept.popitem(last=False)
        else:
            kept.move_to_end(frame)
        pixels, answer = found
        if isinstance(answer, ReportUnavailable):
            self.refused[(side, frame)] = answer.reason
        else:
            self._held[side][frame] = frozenset(answer.map.objects)
        return pixels, answer

    def reported(self, side: str, frame: int) -> ReportedFrame:
        """The side's frame ``frame`` with its report; raises
        :class:`ReportUnavailable` for a frame with none.
        """
        _, found = self._entry(side, frame)
        if isinstance(found, ReportUnavailable):
            raise found
        return found

    def boxes(self, frame: int) -> None:
        return None

    def map(self, side: str, frame: int, ids: Sequence[str] | None) -> ObjectMap | None:
        _, found = self._entry(side, frame)
        if isinstance(found, ReportUnavailable):
            return None
        return found.map

    def changed(self, i: int, j: int) -> ChangedSet:
        """The candidate's changed set between frames ``i`` and ``j``, by the
        ids its maps hold. A camera drawn from its own captures can draw a
        surface face by face, its maps naming the faces where the record
        names the surface, or the reverse: a changed id the maps do not hold
        stands for the ids they hold under it or above it. It draws nothing:
        the ids are those of the maps of ``i`` and ``j`` already reported
        (the record's own where neither was).
        """
        session = self.sessions["candidate"]
        frames = self.frames["candidate"]
        a, b = exact(frames.instant(i)), exact(frames.instant(j))
        watches = self._watches["candidate"]
        found = _changed(watches.seen(a), watches.seen(b))
        held: set[str] = set()
        for frame in (i, j):
            held.update(self._held["candidate"].get(frame, ()))
        if not held or (found.ids | found.undecided) <= held:
            return found
        parents = _parents(session, (a, b))

        def held_for(names: frozenset[str]) -> frozenset[str]:
            out = set(names)
            for name in names - held:
                lineage = _lineage(parents, name)
                out.update(above for above in lineage if above in held)
                out.update(under for under in held if name in _lineage(parents, under))
            return frozenset(out)

        return ChangedSet(held_for(found.ids), held_for(found.undecided), found.camera)

    def moved(self, i: int, j: int) -> Mapping[str, float]:
        """The candidate's moved set between frames ``i`` and ``j``, at the
        size its frames are drawn at (:func:`moved_between`), by the ids the
        record gives its drawables. It draws nothing. Where the maps name a
        surface's faces and the record the surface, or the reverse, the move
        stays under the record's id: a surface's box and its faces' boxes
        move apart (a turning globe's box stands while its faces move), so
        no move is given to another id, and the comparator counts a moved
        drawable it finds no footprint for as untested.
        """
        frames = self.frames["candidate"]
        watches = self._watches["candidate"]
        return _moved(
            watches.seen(exact(frames.instant(i))),
            watches.seen(exact(frames.instant(j))),
        )
