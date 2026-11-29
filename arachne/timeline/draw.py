"""Drawing from the record.

A frame is drawn from a capture, never from the live scene: the mobjects it
reaches are given their recorded states for the draw and their own states
back afterwards, and the camera's executable inputs (ThreeDCamera's
fixed-orientation centre functions) were evaluated in the forward run and
are replaced by their recorded values. The draw is the two layers of CE
0.22.1's split (#4936): the play's static mobjects, then its moving
mobjects over them: the list flattened when it began
(``Scene.begin_animations``), with what the scene added to it since.

Every frame shows each mobject at its state there. CE decides what moves
when the play begins, and that decision is kept; but CE paints the static
mobjects once, then, and a driver added after them that writes them (moves
a body, replaces a readout's glyphs, turns the camera, moves its light)
leaves them frozen. Here each frame's static list is rebuilt from its
capture: the scene's roots there flattened as CE flattens them, minus the
moving families, in the camera's draw order. The play's static picture
covers the longest prefix of that list equal leaf for leaf, at unchanged
versions, to what it painted, while the camera's inputs are those it was
painted with; the rest is drawn at the frame's state. ``static_layer=False``
draws the whole list in every frame. A drawing given a capture filter
(``leave_out``) paints every frame whole, with no static picture, and each
of its captures leaves out the leaves the filter takes from it. Frames
drawn live (:class:`LiveFrames`)
reuse no static picture, since drawing them runs the scene's code, which can
read what no recorded state holds; only a frozen frame, during which nothing
runs, keeps CE's picture under it.
"""

from __future__ import annotations

__all__ = [
    "CameraExtras",
    "DrawReuse",
    "Drawing",
    "LeaveOut",
    "LiveFrames",
    "camera_nodes",
    "static_list",
]

import contextlib
import operator
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from types import TracebackType
from typing import TYPE_CHECKING, Any

import numpy as np

from .identity import one_of

if TYPE_CHECKING:
    from arachne.camera.camera import Camera
    from arachne.compose.stack import Stack
    from arachne.mobject.mobject import Mobject
    from arachne.mobject.values import FrozenBackground
    from arachne.typing import PixelArray

    from .record import Capture, NodeState, PlayRecord, Record


#: Camera attributes that are not plain drawing values: the pixel shape and
#: what is built from it (a session draws at its own quality), caches, and
#: the background array, recorded apart (``CameraExtras.background``).
_NOT_CAMERA_VALUES = frozenset(
    {
        "pixel_width",
        "pixel_height",
        "pixel_array",
        "_background",
        "_built_background",
        "pixel_array_to_cairo_context",
        "pixel_array_to_mapping_centre",
        "display_funcs",
        "canvas",
        "background_colored_vmobject_displayer",
        "rotation_matrix",
        "frame_rate",
        "fixed_in_frame_mobjects",
        "fixed_orientation_mobjects",
        "image_mobjects_from_cameras",
    }
)
#: The values the background is built from (``Camera.init_background``).
_BACKGROUND_INPUTS = frozenset(
    {"_background_color", "_background_opacity", "background_image"}
)


@dataclass(frozen=True)
class CameraExtras:
    """A camera's drawing inputs that are not mobjects.

    ``values`` are the camera's own plain values a draw reads (background
    colour, opacity and image, frame centre and size, line-width multiple,
    z-index use, a ThreeDCamera's shading and projection settings): every
    attribute holding a number, string, colour or small array, but the pixel
    shape and what is built from it. ``background`` is a background array the
    scene supplied (``Camera.set_background``), read-only like every camera
    background; ``None`` when it is the one the camera builds from its values. A
    ThreeDCamera also has the mobjects fixed in the frame, and each
    fixed-orientation mobject's centre as its function returned it at the
    captured instant. A MultiCamera has the displays it draws its
    sub-cameras into (``image_mobjects_from_cameras``), which a scene adds
    and removes as it goes (a ``ZoomedScene`` activating its zoom), and the
    inputs of each display's own camera, which draws into it
    (``sub_cameras``, recorded the same way). ``bindings`` are the camera's
    own mobjects by attribute (a ThreeDCamera's light, frame centre and
    trackers, a MovingCamera's frame), which a scene can rebind.
    """

    values: tuple[tuple[str, Any], ...]
    fixed_in_frame: frozenset[Mobject] = frozenset()
    centers: tuple[tuple[Mobject, np.ndarray], ...] = ()
    background: FrozenBackground | None = None
    displays: tuple[Mobject, ...] | None = None
    sub_cameras: tuple[tuple[Camera, CameraExtras], ...] = ()
    bindings: tuple[tuple[str, Mobject], ...] = ()

    @classmethod
    def observe(
        cls,
        camera: Camera,
        previous: CameraExtras | None,
        *,
        evaluate: bool = True,
    ) -> CameraExtras | None:
        """Evaluate ``camera``'s inputs now; ``previous`` itself when they are
        what it already holds. ``None`` for an object that is not a camera.
        Without ``evaluate``, for a state no frame draws, no centre function
        is called: each fixed-orientation mobject's centre is the one
        ``previous`` recorded for its family (the mobjects sharing its centre
        function), and a family it recorded none of is left unoriented.
        """
        from arachne.camera.camera import Camera
        from arachne.camera.three_d_camera import ThreeDCamera

        if not isinstance(camera, Camera):
            return None
        values = _camera_values(camera, previous.values if previous else None)
        background = _supplied_background(camera)
        fixed: frozenset[Mobject] = frozenset()
        centers: tuple[tuple[Mobject, np.ndarray], ...] = ()
        if isinstance(camera, ThreeDCamera):
            fixed = frozenset(camera.fixed_in_frame_mobjects)
            orientations = camera.fixed_orientation_mobjects
            centers = (
                _centers(orientations)
                if evaluate
                else _recorded_centers(orientations, previous)
            )
        displays = _displays(camera)
        sub_cameras = _sub_cameras(camera, displays, previous, evaluate)
        bindings = _bindings(camera, previous.bindings if previous else None)
        if previous is None:
            return cls(
                values, fixed, centers, background, displays, sub_cameras, bindings
            )
        if (
            displays is not None
            and previous.displays is not None
            and len(displays) == len(previous.displays)
            and all(a is b for a, b in zip(displays, previous.displays, strict=True))
        ):
            displays = previous.displays
        if previous.fixed_in_frame == fixed:
            fixed = previous.fixed_in_frame
        if (
            len(previous.centers) == len(centers)
            and all(
                a is c and np.array_equal(b, d)
                for (a, b), (c, d) in zip(previous.centers, centers, strict=True)
            )
            and _families(previous.centers) == _families(centers)
        ):
            centers = previous.centers
        if (
            values is previous.values
            and fixed is previous.fixed_in_frame
            and centers is previous.centers
            and background is previous.background
            and displays is previous.displays
            and sub_cameras is previous.sub_cameras
            and bindings is previous.bindings
        ):
            return previous
        return cls(values, fixed, centers, background, displays, sub_cameras, bindings)

    def bound(self) -> tuple[Any, ...]:
        """The camera's own mobjects, and its displays' cameras', by
        identity: what a rebinding changes.
        """
        return (
            tuple((name, id(mob)) for name, mob in self.bindings),
            tuple((id(sub), extras.bound()) for sub, extras in self.sub_cameras),
        )

    def same(self, other: CameraExtras) -> bool:
        """Whether ``other`` gives a camera what these give it
        (:meth:`install`): another observation of a camera that did not
        change, as each play's first capture and the final one observe it
        anew. Displays and their cameras are not compared: inputs with any
        are the same only as one object.
        """
        if self is other:
            return True
        if (
            self.displays is not None
            or other.displays is not None
            or self.sub_cameras
            or other.sub_cameras
        ):
            return False
        return (
            len(self.values) == len(other.values)
            and all(
                a == c and _same_value(b, d)
                for (a, b), (c, d) in zip(self.values, other.values, strict=True)
            )
            and self.fixed_in_frame == other.fixed_in_frame
            and len(self.centers) == len(other.centers)
            and all(
                a is c and np.array_equal(b, d)
                for (a, b), (c, d) in zip(self.centers, other.centers, strict=True)
            )
            and _families(self.centers) == _families(other.centers)
            and self.background is other.background
            and _same_bindings(self.bindings, other.bindings)
        )

    def install(self, camera: Camera) -> None:
        """Give ``camera`` these inputs."""
        from arachne.camera.three_d_camera import ThreeDCamera

        _set_camera_values(camera, self.values)
        _set_bindings(camera, self.bindings)
        if self.background is None:
            camera.background = camera._built_background
        else:
            camera.background = _fit(
                self.background, camera.pixel_height, camera.pixel_width
            )
        if isinstance(camera, ThreeDCamera):
            camera.fixed_in_frame_mobjects = set(self.fixed_in_frame)
            # One function per registration family, as the camera registered
            # it: _centers evaluated each family's centre function once and
            # gave its members one array, so the array's identity is the
            # family's, and the lowering groups a label by function identity.
            constants: dict[int, Callable[[], np.ndarray]] = {}
            camera.fixed_orientation_mobjects = {
                mob: constants.setdefault(id(value), _constant(value))
                for mob, value in self.centers
            }
        if self.displays is not None:
            camera.image_mobjects_from_cameras = list(self.displays)  # type: ignore[attr-defined]


def _bindings(
    camera: Camera, previous: tuple[tuple[str, Mobject], ...] | None
) -> tuple[tuple[str, Mobject], ...]:
    """The camera's own mobjects now, by attribute; ``previous`` itself when
    they are the same objects.
    """
    from arachne.mobject.mobject import Mobject

    found = tuple(
        (name, value)
        for name, value in vars(camera).items()
        if isinstance(value, Mobject)
    )
    if previous is not None and _same_bindings(previous, found):
        return previous
    return found


def _same_bindings(
    a: tuple[tuple[str, Mobject], ...], b: tuple[tuple[str, Mobject], ...]
) -> bool:
    return a is b or (
        len(a) == len(b)
        and all(m == n and x is y for (m, x), (n, y) in zip(a, b, strict=True))
    )


def _set_bindings(camera: Camera, bindings: tuple[tuple[str, Mobject], ...]) -> None:
    own = vars(camera)
    for name, mob in bindings:
        own[name] = mob


def _saved_inputs(camera: Any) -> tuple[Any, Any, Any, Any, Any]:
    """A camera's live inputs, as they are (calling no centre function)."""
    orientation = (
        (camera.fixed_in_frame_mobjects, camera.fixed_orientation_mobjects)
        if hasattr(camera, "fixed_orientation_mobjects")
        else None
    )
    return (
        _camera_values(camera, None),
        (camera.background, camera._built_background),
        orientation,
        vars(camera).get("image_mobjects_from_cameras"),
        _bindings(camera, None),
    )


def _restore_inputs(camera: Any, saved: tuple[Any, Any, Any, Any, Any]) -> None:
    values, backgrounds, orientation, displays, bindings = saved
    _set_camera_values(camera, values)
    _set_bindings(camera, bindings)
    camera.background, camera._built_background = backgrounds
    if orientation is not None:
        camera.fixed_in_frame_mobjects, camera.fixed_orientation_mobjects = orientation
    if displays is not None:
        camera.image_mobjects_from_cameras = displays


def _sub_cameras(
    camera: Camera,
    displays: tuple[Mobject, ...] | None,
    previous: CameraExtras | None,
    evaluate: bool = True,
) -> tuple[tuple[Camera, CameraExtras], ...]:
    """The inputs of each display's camera now (``evaluate`` as
    :meth:`CameraExtras.observe` takes it); ``previous.sub_cameras`` itself
    when they are the same.
    """
    from arachne.camera.camera import Camera

    before = previous.sub_cameras if previous is not None else ()
    earlier = {id(sub): extras for sub, extras in before}
    found: list[tuple[Camera, CameraExtras]] = []
    for display in displays or ():
        sub = getattr(display, "camera", None)
        if isinstance(sub, Camera) and sub is not camera:
            extras = CameraExtras.observe(sub, earlier.get(id(sub)), evaluate=evaluate)
            assert extras is not None
            found.append((sub, extras))
    if len(found) == len(before) and all(
        a is c and b is d for (a, b), (c, d) in zip(found, before, strict=True)
    ):
        return before
    return tuple(found)


def _displays(camera: Camera) -> tuple[Mobject, ...] | None:
    """A MultiCamera's displays, in the order it draws them; ``None`` for
    another camera.
    """
    displays = vars(camera).get("image_mobjects_from_cameras")
    return None if displays is None else tuple(displays)


def _centers(
    orientations: dict[Mobject, Callable[[], Any]],
) -> tuple[tuple[Mobject, np.ndarray], ...]:
    values: dict[int, np.ndarray] = {}
    centers = []
    for mob, center_func in orientations.items():
        value = values.get(id(center_func))
        if value is None:
            value = np.array(center_func(), dtype=float)
            value.flags.writeable = False
            values[id(center_func)] = value
        centers.append((mob, value))
    return tuple(centers)


def _recorded_centers(
    orientations: dict[Mobject, Callable[[], Any]], previous: CameraExtras | None
) -> tuple[tuple[Mobject, np.ndarray], ...]:
    """The centres ``previous`` recorded for the fixed-orientation mobjects
    of ``orientations``, calling no centre function, one array per centre
    function as :func:`_centers` gives them: each family (the mobjects
    sharing a function) takes the centre recorded for its first member that
    has one, and a family none of whose members has one is left out.
    """
    recorded = {id(mob): value for mob, value in previous.centers} if previous else {}
    values: dict[int, np.ndarray] = {}
    taken: set[int] = set()
    for mob, center_func in orientations.items():
        if id(center_func) in values or id(mob) not in recorded:
            continue
        value = recorded[id(mob)]
        if id(value) in taken:
            # Another family has it: an array of its own keeps the two apart.
            value = value.copy()
            value.flags.writeable = False
        taken.add(id(value))
        values[id(center_func)] = value
    return tuple(
        (mob, values[id(center_func)])
        for mob, center_func in orientations.items()
        if id(center_func) in values
    )


def _families(centers: tuple[tuple[Mobject, np.ndarray], ...]) -> tuple[int, ...]:
    """Which of ``centers`` are one registration family: for each, the index
    of the first holding its array (one array per centre function).
    """
    first: dict[int, int] = {}
    return tuple(
        first.setdefault(id(value), index) for index, (_, value) in enumerate(centers)
    )


def _camera_values(
    camera: Camera, previous: tuple[tuple[str, Any], ...] | None
) -> tuple[tuple[str, Any], ...]:
    """The camera's plain drawing values now, by attribute name; ``previous``
    itself when they are the same.
    """
    from arachne.utils.color import ManimColor

    found: list[tuple[str, Any]] = []
    for key, value in vars(camera).items():
        if key in _NOT_CAMERA_VALUES:
            continue
        if isinstance(value, np.ndarray):
            if value.size > 16:
                continue
            value = value.copy()
            value.flags.writeable = False
        elif not (
            value is None
            or isinstance(value, (bool, int, float, str, np.generic, ManimColor))
        ):
            continue
        found.append((key, value))
    values = tuple(found)
    if (
        previous is not None
        and len(previous) == len(values)
        and all(
            a == c and _same_value(b, d)
            for (a, b), (c, d) in zip(previous, values, strict=True)
        )
    ):
        return previous
    return values


def _same_value(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return a.shape == b.shape and bool(np.array_equal(a, b))
    return bool(a == b)


def _set_camera_values(camera: Camera, values: tuple[tuple[str, Any], ...]) -> None:
    """Give ``camera`` the plain ``values``, rebuilding its background when
    what it is built from changed.
    """
    own = vars(camera)
    rebuild = False
    for key, value in values:
        current = own.get(key, _MISSING)
        if current is not _MISSING and _same_value(current, value):
            continue
        own[key] = value.copy() if isinstance(value, np.ndarray) else value
        rebuild = rebuild or key in _BACKGROUND_INPUTS
    if rebuild:
        camera.init_background()


_MISSING = object()

#: A capture filter (:class:`Drawing`'s ``leave_out``): given the list one
#: capture of the camera is handed and the leaves the camera paints from it,
#: in its order, the leaves the capture paints.
LeaveOut = Callable[[Sequence["Mobject"], list["Mobject"]], list["Mobject"]]


def _supplied_background(camera: Camera) -> FrozenBackground | None:
    """The background array the scene supplied, itself: it is read-only, so
    it holds the pixels it held when supplied. ``None`` when the background
    is the one the camera built from its values.
    """
    live = camera.background
    if live is None or live is camera._built_background:
        return None
    return live


def _fit(background: FrozenBackground, height: int, width: int) -> FrozenBackground:
    """``background`` at a pixel shape of ``height`` by ``width``: itself at
    its own, else resampled to the nearest pixel (a session drawing at
    another quality than the script ran at).
    """
    from arachne.mobject.values import FrozenBackground, adopt

    if background.shape[:2] == (height, width):
        return background
    rows = np.arange(height) * background.shape[0] // height
    columns = np.arange(width) * background.shape[1] // width
    return adopt(np.asarray(background)[rows][:, columns], FrozenBackground)


def _constant(value: np.ndarray) -> Callable[[], np.ndarray]:
    return lambda: value


def camera_nodes(camera: Camera) -> list[Mobject]:
    """The mobjects a camera draws with that the scene may not hold: a
    ThreeDCamera's trackers, frame centre and light, a MovingCamera's frame.
    """
    from arachne.mobject.mobject import Mobject

    found: list[Mobject] = []
    for value in vars(camera).values():
        if isinstance(value, Mobject):
            found.append(value)
        elif isinstance(value, (list, tuple)):
            found.extend(item for item in value if isinstance(item, Mobject))
    # A MultiCamera's displays draw their own cameras, whose frames move.
    for display in vars(camera).get("image_mobjects_from_cameras", ()):
        sub_camera = getattr(display, "camera", None)
        if sub_camera is not None and sub_camera is not camera:
            found.extend(
                value
                for value in vars(sub_camera).values()
                if isinstance(value, Mobject)
            )
    return found


def static_list(
    camera: Camera, roots: Sequence[Mobject], moving: Sequence[Mobject]
) -> list[Mobject]:
    """The static mobjects of a frame whose scene holds ``roots`` (in CE's
    draw order, the foreground last) and moves ``moving``: as
    ``Scene.get_moving_and_static_mobjects`` flattens them, from the
    mobjects' states now.
    """
    from arachne.utils.family import extract_mobject_family_members
    from arachne.utils.iterables import list_difference_update

    z = camera.use_z_index
    return list_difference_update(
        extract_mobject_family_members(
            roots, use_z_index=z, only_those_with_points=True
        ),
        extract_mobject_family_members(moving, use_z_index=z),
    )


@dataclass
class _Picture:
    """What a play's static picture painted: each leaf in the camera's draw
    order, with its version at the play's static capture; and the last
    picture of a prefix of them drawn since, with its length.
    """

    painted: tuple[tuple[Mobject, NodeState | None], ...]
    prefix: tuple[int, PixelArray] | None = None


@dataclass(frozen=True)
class _Validity:
    """How long a play's static picture holds, read from its record.

    ``nodes`` are the ids of the static mobjects the picture depends on (not
    the play's moving ones); ``until`` the seq of the first capture at which
    one of them, or one of the camera's own mobjects, changed, and
    ``camera_until`` that of the camera's alone (``None``: never).
    """

    nodes: frozenset[int]
    until: int | Fraction | None
    camera_until: int | Fraction | None


def _same_items(a: Sequence[Any], b: Sequence[Any]) -> bool:
    return a is b or (len(a) == len(b) and all(map(operator.is_, a, b)))


def _paints_its_list(camera: Camera) -> bool:
    """Whether the camera's capture paints the leaves it is handed one after
    another and nothing else, so that a list painted in two captures paints
    what it paints in one: CE's flat, moving and 3D cameras (a MultiCamera
    also captures into its displays' cameras, afresh at each capture).
    """
    from arachne.camera.camera import Camera
    from arachne.camera.moving_camera import MovingCamera
    from arachne.camera.three_d_camera import ThreeDCamera

    return one_of(type(camera), (Camera, MovingCamera, ThreeDCamera))


def _reset_rotation(camera: Camera) -> None:
    """Make a ThreeDCamera's depth order read its rotation now: its
    ``get_mobjects_to_display`` reads the rotation its last capture set.
    """
    from arachne.camera.three_d_camera import ThreeDCamera

    if isinstance(camera, ThreeDCamera):
        camera.reset_rotation_matrix()


def _depths_ordered(camera: Camera, painted: Sequence[Mobject]) -> bool:
    """Whether every depth a ThreeDCamera sorts ``painted`` by is a number
    (``ThreeDCamera.get_mobjects_to_display``'s key); always for another
    camera.
    """
    from arachne.camera.three_d_camera import ThreeDCamera

    if not isinstance(camera, ThreeDCamera):
        return True
    rotation = camera.get_rotation_matrix()
    return not any(
        getattr(mob, "shade_in_3d", False)
        and np.isnan(np.dot(mob.get_z_index_reference_point(), rotation.T)[2])
        for mob in painted
    )


def _one_batch(camera: Camera, a: Mobject, b: Mobject) -> bool:
    """Whether ``a`` and ``b``, next to each other in a list the camera
    paints, are painted as one batch: vectorized mobjects filled from one
    background image, which the camera composites together.
    """
    from arachne.mobject.types.vectorized_mobject import VMobject

    if (
        camera.type_or_raise(a) is not VMobject
        or camera.type_or_raise(b) is not VMobject
    ):
        return False
    image = a.get_background_image()
    return bool(image) and bool(image == b.get_background_image())


@dataclass(frozen=True, eq=False)
class _DrawKey:
    """What a frame drawn from a capture is drawn from: the camera, its pixel
    size and the configured one (which a stroke's thickness is drawn from,
    ``Camera.adjusted_thickness``, and the scene's code can change between
    plays), the draw path and static layer, the camera's recorded inputs and
    the background they give it (which the camera builds afresh from an image
    found by name, and which is never written in place: a change makes a new
    array), the scene's roots, foreground and moving lists there, the play's static
    list and whether its static picture holds, the version of every
    mobject the frame reaches (the camera's own included), in walk order,
    and what the record kept for them beside their states (:class:`_Kept`).
    Two keys match when each of these is the same object (the camera's
    inputs: the same values, :meth:`CameraExtras.same`), never by content:
    a mobject's version changes whenever anything it holds does.
    """

    camera: Camera
    shape: tuple[int, int]
    configured: tuple[int, int]
    draw_path: str
    static_layer: bool
    extras: CameraExtras | None
    background: PixelArray | None
    roots: tuple[Mobject, ...]
    foreground: tuple[Mobject, ...]
    moving: tuple[Mobject, ...]
    static: tuple[Mobject, ...]
    holds: bool
    states: tuple[NodeState, ...]
    kept: _Kept

    def matches(self, other: _DrawKey) -> bool:
        return (
            self.camera is other.camera
            and self.shape == other.shape
            and self.configured == other.configured
            and self.draw_path == other.draw_path
            and self.static_layer == other.static_layer
            and self.holds == other.holds
            and self.background is other.background
            and _same_items(self.states, other.states)
            and _same_items(self.roots, other.roots)
            and _same_items(self.foreground, other.foreground)
            and _same_items(self.moving, other.moving)
            and _same_items(self.static, other.static)
            and self.kept.same(other.kept)
            and (
                self.extras is other.extras
                or (
                    self.extras is not None
                    and other.extras is not None
                    and self.extras.same(other.extras)
                )
            )
        )


@dataclass(frozen=True)
class _Kept:
    """What the record kept of a capture for the mobjects it shows, beside
    their states, which a drawing gives them back (:meth:`Drawing.kept`): the
    depth reference points, the pictures of the displays of other cameras,
    and each camera's read of each image a shown mobject fills from. It is
    what :meth:`Drawing.show` installs and what a reuse key holds, so
    that a frame is reused only when it is drawn from the same of each.
    Each part is a tuple of tuples, equal when their members are the same
    objects.
    """

    references: tuple[tuple[Mobject, Any], ...] = ()
    pictures: tuple[tuple[Mobject, PixelArray], ...] = ()
    reads: tuple[tuple[Camera, Any, PixelArray | None], ...] = ()

    def same(self, other: _Kept) -> bool:
        return (
            _same_rows(self.references, other.references)
            and _same_rows(self.pictures, other.pictures)
            and _same_rows(self.reads, other.reads)
        )


def _same_rows(a: Sequence[Sequence[Any]], b: Sequence[Sequence[Any]]) -> bool:
    return a is b or (
        len(a) == len(b)
        and all(
            len(x) == len(y) and all(map(operator.is_, x, y))
            for x, y in zip(a, b, strict=True)
        )
    )


def _live_pixels(mob: Mobject, state: NodeState) -> bool:
    """Whether ``mob``, at ``state``, shows pixels no recorded state holds: a
    display of a camera's picture, which it reads from that camera as it is
    drawn, or an image whose pixels are a view of memory still written.
    """
    from arachne.mobject.types.image_mobject import ImageMobjectFromCamera

    if isinstance(mob, ImageMobjectFromCamera):
        return True
    pixels = state.get("_pixel_array")
    while isinstance(pixels, np.ndarray):
        if pixels.flags.writeable:
            return True
        pixels = pixels.base
    return False


def _reads_outside(states: Sequence[tuple[Mobject, NodeState]]) -> bool:
    """Whether drawing the walked mobjects reads a mobject outside them: a
    depth sort reads each one's ``z_index_group``
    (``Mobject.get_z_index_reference_point``), which can be any mobject.
    """
    walked = {id(mob) for mob, _ in states}
    for _, state in states:
        group = state.get("z_index_group")
        if group is not None and id(group) not in walked:
            return True
    return False


class DrawReuse:
    """The last frames drawn from captures, at most ``capacity`` of them,
    each with what it was drawn from (:class:`_DrawKey`): a frame drawn
    from the same takes those pixels instead of being drawn (the option
    ``draw_reuse``). A render keeps one, the frame before; a session a
    few, which :meth:`clear` empties.

    It holds the versions it keys by, so none is let go while it is kept,
    and a key made from one execution's record never matches another's.
    ``drawn`` counts the frames drawn while reuse was on, ``reused`` those
    that took a kept frame's pixels.
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._kept: deque[tuple[_DrawKey, PixelArray]] = deque()
        self.drawn = 0
        self.reused = 0

    def __len__(self) -> int:
        return len(self._kept)

    def clear(self) -> None:
        """Keep no frame: the next frame of every key is drawn."""
        self._kept.clear()

    def find(self, key: _DrawKey) -> PixelArray | None:
        """The pixels kept for ``key``, if any, now the last let go."""
        kept = self._kept
        for index in range(len(kept) - 1, -1, -1):
            found, pixels = kept[index]
            if found.matches(key):
                if index != len(kept) - 1:
                    del kept[index]
                    kept.append((found, pixels))
                self.reused += 1
                return pixels
        return None

    def keep(self, key: _DrawKey, pixels: PixelArray) -> None:
        """Keep a copy of ``pixels``, drawn from ``key``, letting the oldest
        frame go when full.
        """
        self.drawn += 1
        kept = pixels.copy()
        kept.flags.writeable = False
        self._kept.append((key, kept))
        while len(self._kept) > self.capacity:
            self._kept.popleft()


class Drawing:
    """Draws captures of a record with the scene's camera.

    Inside its ``with`` block, :meth:`show` gives the mobjects a capture
    reaches their recorded states; on leaving it, every mobject shown and the
    camera get back what they held before.

    ``static_layer`` (the option of that name, unless given) says whether a
    play's static picture is reused under its frames while it holds, or
    every frame draws its static mobjects: the same frames either way.

    ``draw_path`` (the option of that name, unless given) says how a shown
    frame becomes pixels: on ``cairo`` the camera draws the shown mobjects;
    on ``ir_cairo`` a painter (:mod:`arachne.frame_ir.painter`) describes
    the frame in XF and draws it from that description alone. Its frames are
    the frame's static list then its moving list, as with the static layer
    off, from a stream kept per record and process across drawings.

    ``reuse`` (a :class:`DrawReuse`) gives a frame drawn from a capture the
    pixels of a kept frame drawn from the same recorded state, instead of
    drawing it; :attr:`reused` says whether the last :meth:`sample` did. A
    frame some evaluation brings to its instant (``prepare``) holds a state
    the record does not, and is neither kept nor taken. Only the engine's
    flat, moving and 3D cameras reuse, as the engine made them: a
    MultiCamera's capture also draws into its displays' cameras, and a
    camera class of the scene's own, or a camera method or display function
    the scene's code replaced (:func:`~arachne.frame_ir.painter.user_camera`),
    or a scene that fell back to its camera's own draw (:attr:`captured`),
    runs code that can read what no recorded state holds at every draw. A
    reused frame is delivered as a drawn one is (:meth:`_deliver`).

    ``leave_out``, a capture filter, takes leaves out of every capture the
    drawing makes on ``cairo`` (:meth:`capture`): a drawing given one paints
    every frame whole, reusing no static picture and keeping none, and
    neither takes nor keeps a frame of ``reuse``.

    ``stack`` (:class:`~arachne.compose.stack.Stack`) draws each frame as a
    stack of layers on the GPU, on ``cairo``: every capture the drawing
    makes hands the stack what it would paint (after the filter, if there
    is one), and the frame is the stack's. Its frames are painted whole,
    and none is taken from or kept in ``reuse``.
    """

    def __init__(
        self,
        record: Record,
        *,
        static_layer: bool | None = None,
        draw_path: str | None = None,
        reuse: DrawReuse | None = None,
        leave_out: LeaveOut | None = None,
        stack: Stack | None = None,
    ) -> None:
        from arachne import config

        if static_layer is None:
            static_layer = config.static_layer
        if draw_path is None:
            draw_path = config.draw_path
        from arachne.frame_ir.painter import (
            camera_path,
            captured,
            painter_for,
            user_camera,
        )

        self.record = record
        self.static_layer = static_layer
        camera = record._scene.renderer.camera
        #: The draw path the frames were asked for on (the scene's route,
        #: ``painter.camera_path``, is kept by it).
        self._asked = draw_path
        # A camera the scene's code changed in a way XF cannot carry draws on
        # Cairo (render.fallback).
        draw_path = camera_path(camera, draw_path)
        self.draw_path = draw_path
        #: Whether frames are described from the camera's own captures: a
        #: camera the scene's code changed draws as on Cairo, each capture
        #: described by what it produced (``arachne.frame_ir.live``), so its
        #: code runs as often as CE runs it.
        self.captured = captured(camera, draw_path)
        #: The painters of the draw path (``None`` on ``cairo``, and where
        #: frames are described from the camera's captures): one for frames,
        #: one for the plays' static pictures.
        painted = "cairo" if self.captured else draw_path
        self.painter = painter_for(record, painted)
        self.static_painter = painter_for(record, painted, "static")
        if leave_out is not None and self.painter is not None:
            raise ValueError("A capture filter draws on the cairo draw path only.")
        if stack is not None and self.painter is not None:
            raise ValueError("A stack draws on the cairo draw path only.")
        self.leave_out = leave_out
        self.stack = stack
        #: The painter that drew last, which settles the cameras on exit.
        self._painted_by: Any = None
        self.camera: Camera = record._scene.renderer.camera
        #: Per play (by index): what its static picture painted, and how
        #: long that picture holds.
        self._pictures: dict[int, _Picture] = {}
        self._validity: dict[int, _Validity] = {}
        self._saved: dict[int, tuple[Mobject, NodeState]] = {}
        #: Every camera given recorded inputs (the scene's, and the cameras
        #: of its displays), with what it held before.
        self._cameras_saved: dict[int, tuple[Any, tuple[Any, Any, Any, Any, Any]]] = {}
        #: Display cameras whose picture was replaced, with what they held.
        self._pictures_saved: dict[int, tuple[Any, PixelArray]] = {}
        # A camera the scene's code changed runs that code at every draw,
        # whichever path draws it: on a path that describes frames
        # (:attr:`captured`) and on Cairo alike. A capture filter's frames
        # and a stack's are painted whole, from what no key says.
        if reuse is not None and (
            not _paints_its_list(self.camera)
            or self.captured
            or user_camera(self.camera) is not None
            or leave_out is not None
            or stack is not None
        ):
            reuse = None
        self.reuse = reuse
        #: Whether the last frame :meth:`sample` gave took a kept frame's pixels.
        self.reused = False
        #: Each camera's image read given an image's name, by its displayer
        #: and the name: the camera, displayer and image.
        self._image_reads_saved: dict[tuple[int, str], tuple[Any, Any, Any]] = {}

    def __enter__(self) -> Drawing:
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        try:
            if self._painted_by is not None:
                self._painted_by.settle()
        finally:
            self._painted_by = None
            for mob, state in self._saved.values():
                state.install(mob)
            self._saved.clear()
            for camera, saved in self._cameras_saved.values():
                _restore_inputs(camera, saved)
            self._cameras_saved.clear()
            for sub_camera, picture in self._pictures_saved.values():
                sub_camera.pixel_array = picture
            self._pictures_saved.clear()
            self._settle_image_reads()

    def _settle_image_reads(self) -> None:
        """Leave each camera given an image read holding, under the image's
        name, what it holds by now: its first read under that name, as a
        camera drawing as the scene runs then finds it, or nothing.
        """
        record = self.record
        latest = record._captures[-1] if record._captures else None
        for (_, name), (camera, displayer, image) in self._image_reads_saved.items():
            held = (
                record.image_read(camera, image, latest, displayer.pixel_array)
                if latest is not None and str(image) == name
                else None
            )
            reads = displayer.file_name_to_pixel_array_map
            if held is None:
                reads.pop(name, None)
            else:
                reads[name] = held
        self._image_reads_saved.clear()

    def show(self, capture: Capture, roots: Sequence[Mobject]) -> None:
        """Give every mobject reachable from ``roots`` (and the camera's own)
        its state at ``capture``, and the camera its recorded inputs. A
        mobject the depth sort places by its ``z_index_group`` holds, in its
        place, the point the capture found
        (:class:`~arachne.timeline.record.DepthReference`), and a display of
        a camera the scene's camera does not draw into shows the picture the
        capture kept (``Capture.pictures``).
        """
        from .record import NodeState

        if self.stack is not None:
            self.stack.at(capture)
        if capture.camera is not None:
            # First, so the camera's own mobjects reached below are the capture's.
            self._install_camera(self.camera, capture.camera)
        saved = self._saved
        reached = list(self.record._walk(capture, [*roots, *camera_nodes(self.camera)]))
        for mob, _ in reached:
            if id(mob) not in saved:
                saved[id(mob)] = (mob, NodeState.of(mob))
        for mob, state in reached:
            state.install(mob)
        self._install_kept(capture, self.kept(capture, reached), pictures=True)

    def kept(
        self, capture: Capture, nodes: Sequence[tuple[Mobject, NodeState]]
    ) -> _Kept:
        """What the record kept for ``capture`` of what the states of the
        ``nodes`` shown only refer to: each shown mobject's depth reference
        point (the depth sort places it by its ``z_index_group``, which the
        scene may not hold), each shown display's picture of a camera the
        scene's camera does not draw into, and, for each camera drawing
        ``capture`` and each image a shown mobject fills from, its first read
        of the image under the name the image had there
        (:meth:`.Record.image_pixels`), whatever the scene painted into it
        since.
        """
        record = self.record
        references: tuple[tuple[Mobject, Any], ...] = ()
        pictures: tuple[tuple[Mobject, PixelArray], ...] = ()
        if capture.references or capture.pictures:
            shown = {id(mob) for mob, _ in nodes}
            references = tuple(
                (mob, reference)
                for mob, reference in capture.references
                if id(mob) in shown
            )
            pictures = tuple(
                (mob, picture) for mob, picture in capture.pictures if id(mob) in shown
            )
        reads: list[tuple[Camera, Any, PixelArray | None]] = []
        if record._image_reads:
            images = {}
            for _, state in nodes:
                image = state.get("background_image")
                if record.models_image(image):
                    images[id(image)] = image
            if images:
                cameras = [self.camera]
                if capture.camera is not None:
                    cameras.extend(sub for sub, _ in capture.camera.sub_cameras)
                reads.extend(
                    (camera, image, record.image_pixels(camera, image, capture))
                    for camera in cameras
                    for image in images.values()
                )
        return _Kept(references, pictures, tuple(reads))

    def show_kept(
        self, capture: Capture, nodes: Sequence[tuple[Mobject, NodeState]]
    ) -> None:
        """Give the ``nodes`` shown, their states installed, the depth
        reference points and image reads :meth:`kept` finds for ``capture``.
        """
        self._install_kept(capture, self.kept(capture, nodes), pictures=False)

    def _install_kept(self, capture: Capture, kept: _Kept, *, pictures: bool) -> None:
        for mob, reference in kept.references:
            mob.__dict__["z_index_group"] = reference
        if kept.reads:
            if capture.camera is not None and capture.camera.sub_cameras:
                # Shaped as the capture shapes them, before any reads
                # through a displayer it would make at that shape.
                self.camera.update_sub_cameras()  # type: ignore[attr-defined]
            for camera, image, _ in kept.reads:
                self._show_image_read(camera, image, capture)
        if pictures:
            for mob, picture in kept.pictures:
                self._show_picture(mob.camera, picture)

    def _show_image_read(self, camera: Any, image: Any, capture: Capture) -> None:
        """Give ``camera`` what it holds of ``image`` at ``capture``, under the
        name the image has now, which its draw reads it by.
        """
        displayer = camera.get_background_colored_vmobject_displayer()
        held = self.record.image_read(camera, image, capture, displayer.pixel_array)
        reads = displayer.file_name_to_pixel_array_map
        name = str(image)
        if (id(displayer), name) not in self._image_reads_saved:
            self._image_reads_saved[id(displayer), name] = (camera, displayer, image)
        if held is None:
            reads.pop(name, None)
        else:
            reads[name] = held

    def show_camera(self, capture: Capture) -> None:
        """Give the camera, alone, its recorded inputs at ``capture``: for a
        read of a live scene that holds that capture (a forward run's),
        which then calls none of the camera's callbacks, as drawing from
        the record calls none.
        """
        if capture.camera is not None:
            self._install_camera(self.camera, capture.camera)

    def _install_camera(self, camera: Camera, extras: CameraExtras) -> None:
        """Give ``camera`` and its displays' cameras their recorded inputs,
        saving what they held first.
        """
        if id(camera) not in self._cameras_saved:
            self._cameras_saved[id(camera)] = (camera, _saved_inputs(camera))
        extras.install(camera)
        for sub_camera, sub_extras in extras.sub_cameras:
            self._install_camera(sub_camera, sub_extras)

    def _show_picture(self, sub_camera: Any, picture: PixelArray) -> None:
        """Give ``sub_camera`` ``picture``, saving the one it held first."""
        if id(sub_camera) not in self._pictures_saved:
            self._pictures_saved[id(sub_camera)] = (sub_camera, sub_camera.pixel_array)
        sub_camera.pixel_array = picture

    def capture(self, mobjects: list[Mobject], **options: Any) -> None:
        """Paint ``mobjects`` into the camera as one capture of it
        (``Camera.capture_mobjects``, given ``options``), less the leaves the
        capture filter takes out, if there is one.
        """
        camera = self.camera
        if self.leave_out is None and self.stack is None:
            camera.capture_mobjects(mobjects, **options)
            return
        _reset_rotation(camera)
        leaves = camera.get_mobjects_to_display(mobjects, **options)
        if self.stack is not None:
            # What a layer reads is painted only through it.
            leaves = self.stack.own(mobjects, leaves)
        if self.leave_out is not None:
            leaves = self.leave_out(mobjects, leaves)
        if self.stack is not None:
            self.stack.add(mobjects, leaves)
            return
        camera.capture_mobjects(leaves, include_submobjects=False)

    def reset(self) -> None:
        """Start a frame whole: the camera's background alone."""
        self.camera.reset()
        if self.stack is not None:
            self.stack.begin()

    def pixels(self) -> PixelArray:
        """The frame drawn since :meth:`reset`: the camera's picture, or the
        stack's.
        """
        if self.stack is not None:
            return self.stack.draw()
        return self.camera.pixel_array.copy()

    def static(self, play: PlayRecord) -> PixelArray | None:
        """The play's static picture: its static mobjects as they were when
        its animations began, or ``None`` when it has none.
        """
        if not play.static:
            return None
        capture = self.record._captures[play.static_seq]
        # The scene's mobjects too: the static list is flattened to leaves,
        # and a face's surface is found among their families.
        self.show(capture, [*capture.draw_list(), *play.static])
        camera = self.camera
        if self.static_painter is not None:
            pixels = self.static_painter.paint(
                camera,
                [("static", list(play.static))],
                t=capture.instant,
                roots=capture.draw_list(),
            )
            self._painted_by = self.static_painter
            camera.set_pixel_array(pixels)
            return pixels
        camera.reset()
        with self._captures(
            capture.instant, ("static", play.index), capture, reset=True
        ):
            self.capture(list(play.static))
        self._pictures[play.index] = self._painted(play, capture)
        kept = camera.pixel_array.copy()
        if self.captured:
            from arachne.frame_ir.live import keep_static_picture

            keep_static_picture(camera, kept)
        return kept

    def _captures(
        self, t: Fraction, play: Any, capture: Capture, *, reset: bool = False
    ) -> contextlib.AbstractContextManager[Any]:
        """Within: the camera's captures are frames at the scene's instant
        ``t`` of the play ``play`` (its index; ``("static", index)`` for its
        static picture; ``"final"``) of the scene as ``capture`` holds it,
        described from what the camera produced, where this drawing's frames
        are (:attr:`captured`); else nothing changes. ``reset``: the camera
        was reset just before (``live``).
        """
        if not self.captured:
            return contextlib.nullcontext()
        from arachne.frame_ir.live import live

        return live(
            self.camera,
            t,
            self.draw_path,
            play,
            reset=reset,
            roots=capture.draw_list(),
        )

    def _painted(self, play: PlayRecord, capture: Capture) -> _Picture:
        """What the play's static picture paints, its static mobjects shown at
        its static ``capture``: the leaves the camera's capture of them paints,
        in that order, with their versions there.
        """
        camera = self.camera
        _reset_rotation(camera)
        painted = camera.get_mobjects_to_display(list(play.static))
        return _Picture(
            tuple((mob, self.record.node_state(mob, capture)) for mob in painted)
        )

    def sample(
        self,
        play: PlayRecord,
        capture: Capture,
        static: PixelArray | None,
        *,
        prepare: Callable[[Drawing], None] | None = None,
        instant: Fraction | None = None,
    ) -> PixelArray:
        """The frame at ``capture``: its static mobjects, then the play's
        moving mobjects there over them, or the whole scene when nothing
        moves. ``static`` is the play's static picture (:meth:`static`),
        which stands for the static mobjects while they and the camera's
        inputs are unchanged since the play began. ``prepare`` runs once the
        capture is shown (a trusted play's evaluation at an instant between
        captures); ``instant`` is the instant the frame shows then, which a
        described frame is labelled with (by default the capture's).
        """
        pixels = self._reusing(play, capture, static, prepare, instant)
        self._deliver()
        return pixels

    def _deliver(self) -> None:
        """A frame of the scene has been delivered, by this drawing's painter:
        its frames stay on the path they took (``painter.deliver``). A frame
        described from the camera's captures was delivered by the live
        painter that drew it (``live.LivePainter.around``).
        """
        from arachne.frame_ir.painter import deliver, painter_kind

        if not self.captured:
            deliver(self.camera, self._asked, painter_kind(self.draw_path))

    def _reusing(
        self,
        play: PlayRecord,
        capture: Capture,
        static: PixelArray | None,
        prepare: Callable[[Drawing], None] | None,
        instant: Fraction | None,
    ) -> PixelArray:
        """The frame at ``capture``: a kept frame's pixels when it was drawn
        from the same recorded state, else :meth:`_sample`'s (kept in its
        turn). Reuse replaces the drawing of the pixels alone: what a
        delivered frame does besides (:meth:`_deliver`) is :meth:`sample`'s.
        """
        self.reused = False
        reuse = self.reuse if prepare is None else None
        if reuse is None:
            return self._sample(play, capture, static, prepare, instant)
        key = self._reuse_key(play, capture)
        found = reuse.find(key) if key is not None else None
        if found is not None:
            # The camera holds the frame, as when it is drawn.
            self.camera.set_pixel_array(found)
            self.reused = True
            return found.copy()
        pixels = self._sample(play, capture, static, None, instant)
        if key is not None:
            reuse.keep(key, pixels)
        return pixels

    def _reuse_key(self, play: PlayRecord, capture: Capture) -> _DrawKey | None:
        """What the frame at ``capture`` is drawn from (:class:`_DrawKey`);
        ``None`` when it shows pixels no recorded state holds (a display of
        another camera's live picture) or reads a mobject the frame does not
        reach, so it is drawn and not kept.
        """
        from arachne import config

        camera = self.camera
        if capture.camera is not None:
            # The camera as it was drawn with, before its own mobjects (the
            # light it holds at the capture, say) are walked: one the scene
            # has since replaced is part of what the frame is drawn from.
            self._install_camera(camera, capture.camera)
        reached = [
            *capture.draw_list(),
            *capture.moving,
            *play.static,
            *camera_nodes(camera),
        ]
        states = tuple(self.record._walk(capture, reached))
        if any(_live_pixels(mob, state) for mob, state in states) or _reads_outside(
            states
        ):
            return None
        holds = (
            self.painter is None
            and self.static_layer
            and self._picture_holds(play, capture)
        )
        return _DrawKey(
            camera,
            (camera.pixel_height, camera.pixel_width),
            (config.pixel_height, config.pixel_width),
            self.draw_path,
            self.static_layer,
            capture.camera,
            camera.background,
            capture.roots,
            capture.foreground,
            capture.moving,
            play.static,
            holds,
            tuple(state for _, state in states),
            self.kept(capture, states),
        )

    def _sample(
        self,
        play: PlayRecord,
        capture: Capture,
        static: PixelArray | None,
        prepare: Callable[[Drawing], None] | None,
        instant: Fraction | None,
    ) -> PixelArray:
        targets = list(capture.moving) or capture.draw_list()
        if self.painter is not None:
            return self._paint(play, capture, targets, prepare, instant)
        shown = capture.instant if instant is None else instant
        with self._captures(shown, play.index, capture):
            if self.leave_out is not None or self.stack is not None:
                # Drawn whole: no static picture stands for what it leaves out,
                # nor for the layers a stack draws.
                self._draw_static(play, capture, None, targets, prepare)
            elif self.static_layer and self._picture_holds(play, capture):
                # A frame described from the camera's captures finds a drawn
                # face's surface among the scene's roots: they hold their
                # state at this capture, whichever drawing kept the picture.
                self.show(
                    capture,
                    [*capture.draw_list(), *targets] if self.captured else targets,
                )
                if prepare is not None:
                    prepare(self)
                if static is not None:
                    self.camera.set_frame_to_background(static)
                else:
                    self.camera.reset()
            else:
                self._draw_static(play, capture, static, targets, prepare)
            self.capture(targets)
        return self.pixels()

    def restored(
        self,
        play: PlayRecord,
        capture: Capture,
        prepare: Callable[[Drawing], None],
        instant: Fraction,
    ) -> PixelArray:
        """The frame at ``instant``, which ``prepare`` restores from
        ``capture``, on a draw path that describes frames: described whole
        and drawn by a painter of its own, made for it and discarded after.
        What a restore builds, and the state it reaches, belong to no other
        frame, so none of it is kept in the record's stream, and the frames
        drawn after are described as though it had not been drawn.
        """
        from arachne.frame_ir.painter import IrCairoPainter

        assert self.painter is not None
        targets = list(capture.moving) or capture.draw_list()
        return self._paint(
            play, capture, targets, prepare, instant, painter=IrCairoPainter()
        )

    def _paint(
        self,
        play: PlayRecord,
        capture: Capture,
        targets: list[Mobject],
        prepare: Callable[[Drawing], None] | None,
        instant: Fraction | None = None,
        *,
        painter: Any = None,
    ) -> PixelArray:
        """The frame at ``instant`` (by default the capture's) from the
        painter (``painter``, else the drawing's): its static list rebuilt at
        the frame's state, then the moving list, each as one capture of the
        camera would draw it.
        """
        if painter is None:
            painter = self.painter
        assert painter is not None
        self.show(capture, [*capture.draw_list(), *targets])
        if prepare is not None:
            prepare(self)
        camera = self.camera
        listed = static_list(camera, capture.draw_list(), capture.moving)
        terms = None
        if prepare is None and play.route == "trusted":
            terms = {
                id(mob): term for mob, term in play.leaf_terms(capture.instant).items()
            }
        pixels = painter.paint(
            camera,
            [("static", listed), ("moving", targets)],
            t=capture.instant if instant is None else instant,
            terms=terms,
            roots=capture.draw_list(),
        )
        self._painted_by = painter
        camera.set_pixel_array(pixels)
        return pixels

    def _picture_holds(self, play: PlayRecord, capture: Capture) -> bool:
        """Whether the frame at ``capture`` has the static list the play's
        static picture painted, every member at the version it painted, and
        the camera's inputs and depth reference points it was painted with.
        """
        start = self.record._captures[play.static_seq]
        if not (
            capture.camera is start.camera
            and _same_items(capture.roots, start.roots)
            and _same_items(capture.foreground, start.foreground)
            and _same_items(capture.moving, start.moving)
            # A depth reference point that moved can reorder the picture's
            # leaves while every version stays the same.
            and capture.references is start.references
        ):
            return False
        validity = self._validity_of(play)
        if validity.until is not None and capture.seq >= validity.until:
            return False
        # A moving family that took in a static mobject moves it now.
        nodes = validity.nodes
        return not any(
            id(mob) in nodes for mob, _ in self.record._walk(capture, capture.moving)
        )

    def _validity_of(self, play: PlayRecord) -> _Validity:
        validity = self._validity.get(play.index)
        if validity is None:
            record = self.record
            start = record._captures[play.static_seq]
            if start.camera is not None:
                # The camera's own mobjects as the play began (a MultiCamera's
                # displays then), not as the drawing found the camera.
                self._install_camera(self.camera, start.camera)
            moving = {id(mob) for mob in start.moving}
            depends = list(self._depends(start, moving))
            camera = [mob for mob, _ in record._walk(start, camera_nodes(self.camera))]
            validity = self._validity[play.index] = _Validity(
                frozenset(id(mob) for mob in depends if id(mob) not in moving),
                record.first_change([*depends, *camera], start),
                record.first_change(camera, start),
            )
        return validity

    def _depends(self, capture: Capture, moving: set[int]) -> Iterator[Mobject]:
        """The mobjects a static picture painted at ``capture`` depends on:
        every one reachable from the scene's roots that does not move, with
        the whole family under it (a moving member included: the camera
        paints a static mobject's family with it).
        """
        record = self.record
        seen: set[int] = set()
        stack = [(mob, False) for mob in reversed(capture.draw_list())]
        while stack:
            mob, under_static = stack.pop()
            if id(mob) in seen or (id(mob) in moving and not under_static):
                continue
            state = record.node_state(mob, capture)
            if state is None:
                continue
            seen.add(id(mob))
            yield mob
            stack.extend((sub, True) for sub in reversed(state.submobjects))

    def _draw_static(
        self,
        play: PlayRecord,
        capture: Capture,
        static: PixelArray | None,
        targets: list[Mobject],
        prepare: Callable[[Drawing], None] | None,
    ) -> None:
        """Draw the frame's static list at ``capture`` into the camera, over
        as much of the play's static picture as still holds.
        """
        start = self.record._captures[play.static_seq]
        validity = self._validity_of(play)
        same_camera = capture.camera is start.camera and (
            validity.camera_until is None or capture.seq < validity.camera_until
        )
        picture = None
        if self.static_layer and static is not None and same_camera:
            picture = self._picture_of(play)
        # Every root: the frame's static list is rebuilt from their states.
        self.show(capture, [*capture.draw_list(), *targets])
        if prepare is not None:
            prepare(self)
        camera = self.camera
        listed = static_list(camera, capture.draw_list(), capture.moving)
        if static is not None and picture is not None:
            _reset_rotation(camera)
            # The leaves its capture of the list paints, in that order.
            painted = camera.get_mobjects_to_display(listed)
            kept = self._kept(picture, painted, capture)
            if kept:
                if kept < len(picture.painted):
                    static = self._prefix_picture(picture, painted, kept)
                camera.set_frame_to_background(static)
                if kept < len(painted):
                    self.capture(painted[kept:], include_submobjects=False)
                return
        self.reset()
        self.capture(listed)

    def _picture_of(self, play: PlayRecord) -> _Picture:
        """What the play's static picture painted, found without painting it
        when another drawing painted it (a session keeps its pictures).
        """
        picture = self._pictures.get(play.index)
        if picture is None:
            capture = self.record._captures[play.static_seq]
            self.show(capture, play.static)
            picture = self._pictures[play.index] = self._painted(play, capture)
        return picture

    def _kept(self, picture: _Picture, painted: list[Mobject], capture: Capture) -> int:
        """How many of the leaves the frame paints for its static list
        (``painted``, in the camera's order) a picture of ``picture``'s first
        leaves stands for: the longest prefix equal to them, at the versions
        they were painted at, cut where painting it apart from the rest
        paints what painting them at once does.
        """
        record = self.record
        kept = 0
        for (mob, state), now in zip(picture.painted, painted, strict=False):
            if now is not mob or record.node_state(mob, capture) is not state:
                break
            kept += 1
        whole = len(picture.painted)
        if not _paints_its_list(self.camera):
            # The picture stands for all of the list or for none of it.
            return whole if kept == whole == len(painted) else 0
        if (
            kept
            and not kept == whole == len(painted)
            and not _depths_ordered(self.camera, painted)
        ):
            # A depth that is no number sorts no list stably: the parts of a
            # list sorted apart may come out in another order than the whole.
            return 0
        while 0 < kept < len(painted) and _one_batch(
            self.camera, painted[kept - 1], painted[kept]
        ):
            kept -= 1
        return kept

    def _prefix_picture(
        self, picture: _Picture, painted: list[Mobject], kept: int
    ) -> PixelArray:
        """A picture of the frame's first ``kept`` static leaves, painted
        again only when the cut moves: they are as the static picture painted
        them.
        """
        if picture.prefix is not None and picture.prefix[0] == kept:
            return picture.prefix[1]
        camera = self.camera
        camera.reset()
        self.capture(painted[:kept], include_submobjects=False)
        found = camera.pixel_array.copy()
        picture.prefix = (kept, found)
        return found

    def final(self) -> PixelArray:
        """The scene as its script left it, as CE draws its last frame."""
        capture = self.record.final
        assert capture is not None, "the scene has not finished"
        targets = capture.draw_list()
        self.show(capture, targets)
        if self.painter is not None:
            pixels = self.painter.paint(
                self.camera, [("static", targets)], t=capture.instant
            )
            self._painted_by = self.painter
            self.camera.set_pixel_array(pixels)
        else:
            self.reset()
            with self._captures(capture.instant, "final", capture, reset=True):
                self.capture(targets)
            pixels = self.pixels()
        self._deliver()
        return pixels


class LiveFrames:
    """Draws a play's frames from the live scene while it runs, as CE draws
    them but for its static picture: for a record that can't draw them
    afterwards (``Record.refusal``). Each frame draws its static list, rebuilt
    from the live scene, then the moving list; only a frozen frame keeps
    CE's static picture (``static_layer``).

    The route hands it every evaluated instant (:meth:`pending`); the frames
    an instant answers are drawn just before the next instant is evaluated
    (:meth:`flush`), while the scene still holds it, and only those inside
    the play's actual span.
    """

    def __init__(
        self,
        scene: Any,
        fps: Fraction,
        write: Callable[[PixelArray, int], None],
        *,
        static_layer: bool | None = None,
        check: Callable[[], None] | None = None,
    ) -> None:
        if static_layer is None:
            from arachne import config

            static_layer = config.static_layer
        #: Called with each capture recorded and before anything of it is
        #: painted: the play's static capture, then each sample's.
        self.check = check
        self.scene = scene
        self.camera: Camera = scene.renderer.camera
        self.fps = fps
        self.write = write
        self.static_layer = static_layer
        self._static: PixelArray | None = None
        self._pending: tuple[Fraction, Fraction] | None = None
        self._open = False
        #: The index of the play whose frames are drawn.
        self._play: int | None = None

    def begin(self, play: PlayRecord) -> None:
        """The play's animations have begun. A frozen frame's static picture
        is drawn now, as CE draws it: nothing runs while the frame is held, so
        it is drawn under the frame, and the renderer keeps it as its
        background after the play. With ``static_layer`` off, none is.
        """
        self._open = True
        self._play = play.index
        self._pending = None
        self._static = None
        if self.check is not None:
            self.check()
        if play.held and play.static and self.static_layer:
            from arachne.frame_ir.live import keep_static_picture, live

            # Reset before the frame's route is read off the camera, as its
            # code has always seen it; the live scope is told of the reset,
            # so the capture is known to begin on the camera's background.
            self.camera.reset()
            from arachne.utils.iterables import list_update

            scene = self.scene
            roots = list_update(scene.mobjects, scene.foreground_mobjects)
            with live(
                self.camera,
                play.start,
                play=("static", play.index),
                reset=True,
                roots=roots,
            ):
                self.camera.capture_mobjects(list(play.static))
            self._static = self.camera.pixel_array.copy()
            keep_static_picture(self.camera, self._static)

    def pending(self, instant: Fraction, until: Fraction) -> None:
        """The scene holds ``instant``, which answers up to ``until``."""
        self._pending = (instant, until)

    def flush(self, upto: Fraction) -> None:
        """Draw the frames the pending instant answers before ``upto``."""
        from .clock import frames_in

        if self._pending is None or not self._open:
            return
        instant, until = self._pending
        self._pending = None
        frames = frames_in(instant, min(until, upto), self.fps)
        if not frames:
            return
        if self.check is not None:
            self.check()
        scene = self.scene
        foreground = set(map(id, scene.foreground_mobjects))
        roots = [
            *(m for m in scene.mobjects if id(m) not in foreground),
            *scene.foreground_mobjects,
        ]
        targets = list(scene.moving_mobjects) or roots
        camera = self.camera
        from arachne.frame_ir.live import live

        with live(camera, instant, play=self._play, roots=roots):
            if self._static is not None:
                camera.set_frame_to_background(self._static)
            else:
                # No static picture: drawing runs the scene's code, which can
                # read what no state holds (a class attribute, a global, a
                # call count).
                camera.reset()
                camera.capture_mobjects(
                    static_list(camera, roots, scene.moving_mobjects)
                )
            camera.capture_mobjects(targets)
        self.write(camera.pixel_array.copy(), len(frames))

    def end(self, end: Fraction) -> PixelArray | None:
        """The play ended at ``end``: draw what the last instant still owes,
        and return its static picture.
        """
        self.flush(end)
        self._open = False
        return self._static
