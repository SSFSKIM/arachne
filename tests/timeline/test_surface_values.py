"""A Surface built with the speed levers on holds the values it holds with
them off: every face's points, colours and paint are equal in bytes, dtype,
flags and order, and its frames are the same. What changes is how many
values there are: the faces' points are slices of one array, adopted once
for the whole Surface, rather than one array per face, and faces whose paints
or colour arrays are equal hold one of each.
"""

from __future__ import annotations

import gc
import struct
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from arachne import (
    DEGREES,
    LEFT,
    ORIGIN,
    PI,
    RED,
    RIGHT,
    UL,
    Arrow3D,
    Cone,
    Cylinder,
    Dot,
    Dot3D,
    Line3D,
    Rotate,
    Sphere,
    Square,
    Surface,
    ThreeDScene,
    Torus,
    UpdateFromAlphaFunc,
    VMobject,
    tempconfig,
)
from arachne.camera.three_d_camera import ThreeDCamera
from arachne.mobject.three_d.three_dimensions import _share_equal_values
from arachne.mobject.values import (
    FrozenColors,
    FrozenPoints,
    FrozenVector,
    Paint,
    count_work,
    is_shared,
)
from arachne.timeline import origins
from arachne.timeline.origins import ORIGINS
from arachne.utils.hashing import get_hash_from_play_call

from .conftest import render


def _array(value: np.ndarray) -> tuple:
    flags = value.flags
    return (
        type(value).__name__,
        value.dtype.str,
        value.shape,
        value.strides,
        flags.writeable,
        flags.c_contiguous,
        flags.f_contiguous,
        value.tobytes(),
    )


def _value(value: object) -> tuple:
    if isinstance(value, np.ndarray):
        return _array(value)
    return (type(value).__name__, repr(value))


def snapshot(mob) -> list[tuple]:
    """Every family member's points and paint, in family order, exactly."""
    rows = []
    for member in mob.get_family():
        paint = None
        if isinstance(member, VMobject):
            paint = tuple(
                (name, _value(value)) for name, value in member.paint.fields().items()
            )
        rows.append((type(member).__name__, _array(member.points), paint))
    return rows


def _wave(u, v):
    return np.array([u, v, np.sin(u) * np.cos(v)])


def _int_at_the_first_sample(u, v):
    # np.apply_along_axis takes each face's dtype from its first row: the
    # first face's is an integer one, every other face's a float one.
    if u == 0 and v == 0:
        return np.array([0, 0, 0])
    return np.array([u, v, u * v])


class Doubled(Surface):
    """A Surface whose class maps its points its own way."""

    def apply_function(self, function, **kwargs):
        return super().apply_function(lambda p: 2 * function(p), **kwargs)


def _float16_at_the_first_sample(u, v):
    # The first face's dtype is float16; elsewhere a value float16 can't
    # hold, which only a float16 face would overflow on.
    if u == 0 and v == 0:
        return np.array([0, 0, 0], dtype=np.float16)
    return np.array([u, v, 1e6 if u > 0.6 else 0.0])


def _under_overflow_raising(build):
    def built():
        with np.errstate(over="raise"):
            return build()

    return built


def _one_column_first_face():
    calls = []

    def function(u, v):
        # The first face's 16 points map to one column, the rest to three.
        calls.append(None)
        return np.array([u]) if len(calls) <= 16 else np.array([u, v, 0.0])

    return Surface(function, resolution=2)


def _scratch_buffer():
    scratch = np.zeros(3)
    calls = []

    def function(u, v):
        # The first point maps to an integer array, every other into one
        # writable array the function reuses.
        calls.append(None)
        if len(calls) == 1:
            return np.array([0, 0, 0])
        scratch[:] = (u, v, u * v)
        return scratch

    return Surface(function, resolution=2)


class Peeking(Surface):
    """A Surface whose map reads its own first face's points."""

    def __init__(self, **kwargs):
        super().__init__(self.peek, resolution=2, **kwargs)

    def peek(self, u, v):
        return np.array([u, v, self.list_of_faces[0].points[0, 2] + 1])


class Recurving(Surface):
    """A Surface whose map changes how many points make its curves."""

    def __init__(self, **kwargs):
        super().__init__(self.recurve, resolution=(2, 1), **kwargs)

    def recurve(self, u, v):
        self.n_points_per_cubic_curve = 20
        return np.array([u, v, 0.0])


class Rehandling(Surface):
    """A Surface whose map gives it its own handle step."""

    def __init__(self, **kwargs):
        super().__init__(self.rehandle, resolution=(2, 1), **kwargs)

    def rehandle(self, u, v):
        self.scale_handle_to_anchor_distances = lambda factor: self
        return np.array([u, v, 0.0])


SURFACES = {
    "checkerboard": lambda: Surface(
        _wave, u_range=(0, 3), v_range=(-1, 2), resolution=(5, 4)
    ),
    "one colour": lambda: Surface(
        _wave, resolution=3, checkerboard_colors=False, fill_color=RED, stroke_width=2
    ),
    "jagged": lambda: Surface(_wave, resolution=(3, 2), should_make_jagged=True),
    "a list": lambda: Surface(lambda u, v: [u, v, 0], resolution=2),
    "integers": lambda: Surface(
        lambda u, v: np.array([round(3 * u), round(3 * v), 0]), resolution=3
    ),
    "an integer first sample": lambda: Surface(_int_at_the_first_sample, resolution=3),
    "its own map": lambda: Doubled(_wave, resolution=2),
    "sphere": lambda: Sphere(resolution=(6, 4)),
    "moved sphere": lambda: Sphere(center=(1, 2, 0), resolution=(4, 3)),
    "torus": lambda: Torus(resolution=(5, 4)),
    "cylinder": lambda: Cylinder(resolution=(5, 3)),
    "cone": lambda: Cone(resolution=(4, 5)),
    "dot": lambda: Dot3D(resolution=(4, 3)),
    "line": lambda: Line3D(LEFT, RIGHT, resolution=(2, 5)),
    "arrow": lambda: Arrow3D(LEFT, RIGHT, resolution=6),
    "a float16 first sample under raising overflow": _under_overflow_raising(
        lambda: Surface(_float16_at_the_first_sample, resolution=2)
    ),
    "one column on the first face": _one_column_first_face,
    "a reused scratch array": _scratch_buffer,
    "a map reading the faces": Peeking,
    "a map changing the curves' length": Recurving,
    "a map giving the Surface its own handle step": Rehandling,
}


@pytest.mark.parametrize("build", SURFACES.values(), ids=SURFACES.keys())
def test_a_surface_holds_the_same_values_with_the_levers_on_and_off(build):
    with tempconfig({"speed_levers": False}):
        off = snapshot(build())
    with tempconfig({"speed_levers": True}):
        on = snapshot(build())
    assert len(on) == len(off)
    for number, (a, b) in enumerate(zip(on, off, strict=True)):
        assert a == b, f"family member {number} differs"


def _root(array: np.ndarray) -> np.ndarray:
    while isinstance(array.base, np.ndarray):
        array = array.base
    return array


@pytest.mark.parametrize("levers", [True, False], ids=["on", "off"])
def test_with_the_levers_on_the_faces_points_are_slices_of_one_array(levers):
    with tempconfig({"speed_levers": levers}):
        surface = Surface(_wave, resolution=(4, 3))
    faces = surface.family_members_with_points()
    assert len(faces) == 12
    roots = {id(_root(face.points)) for face in faces}
    assert len(roots) == (1 if levers else len(faces))
    for face in faces:
        assert not face.points.flags.writeable
        assert not _root(face.points).flags.writeable


def test_a_surface_whose_function_raises_raises_with_the_levers_on():
    def fails(u, v):
        if u > 0.5:
            raise ArithmeticError("outside the domain")
        return np.array([u, v, 0.0])

    with (
        tempconfig({"speed_levers": True}),
        pytest.raises(ArithmeticError, match="outside the domain"),
    ):
        Surface(fails, resolution=2)


def test_the_function_is_called_once_per_point_in_order_with_the_levers_on():
    seen = {}
    for levers in (True, False):
        calls = []

        def recorded(u, v, calls=calls):
            calls.append((float(u), float(v)))
            return np.array([u, v, 0.0])

        with tempconfig({"speed_levers": levers}):
            Surface(recorded, resolution=(3, 2))
        seen[levers] = calls
    assert seen[True] == seen[False]
    assert ORIGIN.tolist() == [0.0, 0.0, 0.0]


class Surfaces(ThreeDScene):
    """Two Surfaces of equal values in two places, one of them turning, and
    a mobject fixed in the frame over two plays.
    """

    def construct(self):
        self.set_camera_orientation(phi=60 * DEGREES, theta=-45 * DEGREES)
        still = Surface(_wave, resolution=(6, 4)).shift(2 * LEFT)
        turning = Surface(_wave, resolution=(6, 4)).shift(2 * RIGHT)
        self.add(still, turning, Sphere(resolution=(6, 4)).scale(0.5))
        self.add_fixed_in_frame_mobjects(Square(0.5).set_fill(RED, 1).to_corner(UL))
        self.play(Rotate(turning, PI / 3), run_time=0.6)
        self.play(Rotate(still, -PI / 4), run_time=0.4)
        self.wait(0.2)


@pytest.mark.parametrize("draw_path", ["cairo", "core"])
def test_surfaces_draw_the_same_frames_with_the_levers_on_and_off(draw_path):
    if draw_path == "core":
        pytest.importorskip("arachne_core")
    _, on = render(Surfaces, 5, draw_path=draw_path, speed_levers=True)
    _, off = render(Surfaces, 5, draw_path=draw_path, speed_levers=False)
    assert len(on) == len(off) > 1
    for number, (a, b) in enumerate(zip(on, off, strict=True)):
        assert a.tobytes() == b.tobytes(), f"frame {number} differs"


@pytest.mark.parametrize("levers", [True, False], ids=["on", "off"])
@pytest.mark.parametrize(
    "build",
    [
        lambda: Surface(_wave, resolution=(4, 3)),
        lambda: Cylinder(resolution=(4, 3)),
        lambda: Cone(resolution=(4, 3)),
    ],
    ids=["surface", "cylinder", "cone"],
)
def test_with_the_levers_on_faces_of_equal_values_hold_one_of_each(build, levers):
    with tempconfig({"speed_levers": levers}):
        surface = build()
    faces = surface.family_members_with_points()
    paints = {id(face.paint) for face in faces}
    strokes = {id(face.stroke_rgbas) for face in faces}
    sheens = {id(face.sheen_direction) for face in faces}
    fills = {face.fill_rgbas.tobytes() for face in faces}
    if levers:
        # A checkerboard of two colours (one without it), and the bases'.
        assert len(paints) <= len(fills) + 2
        assert len(strokes) <= len(paints)
        assert len(sheens) <= len(paints)
    else:
        assert len(paints) == len(strokes) == len(faces)


KINDS = (FrozenPoints, FrozenColors, FrozenVector, Paint)


def _live_values() -> Counter:
    gc.collect()
    return Counter(type(o) for o in gc.get_objects() if type(o) in KINDS)


def _values_a_surface_scene_holds(levers: bool) -> Counter:
    with tempconfig({"speed_levers": levers}):
        before = _live_values()
        surfaces = [
            Surface(_wave, resolution=(8, 6)),
            Sphere(resolution=(8, 6)),
            Torus(resolution=(6, 6)).set_fill(RED, 0.5),
        ]
        held = _live_values()
        held.subtract(before)
        assert sum(len(s) for s in surfaces) == 8 * 6 + 8 * 6 + 6 * 6
    return held


def test_with_the_levers_on_a_surface_scene_holds_fewer_values():
    on = _values_a_surface_scene_holds(True)
    off = _values_a_surface_scene_holds(False)
    assert on[Paint] < off[Paint]
    assert on[FrozenColors] < off[FrozenColors]
    assert on[FrozenVector] < off[FrozenVector]
    assert sum(on.values()) < sum(off.values())


def _paint_values(mob) -> tuple:
    return tuple((name, _value(value)) for name, value in mob.paint.fields().items())


def test_values_are_shared_only_when_exactly_equal():
    mobs = [VMobject().set_fill(RED, 0.5).set_stroke(width=2) for _ in range(7)]
    same, width_float, negative_zero, int_fill, float_fill, listed = mobs[1:]
    width_float.stroke_width = 2.0
    negative_zero.sheen_factor = -0.0
    int_fill.fill_rgbas = np.zeros((1, 4), dtype=np.int64)
    float_fill.fill_rgbas = np.zeros((1, 4))
    listed.stroke_width = [2]
    before = [_paint_values(mob) for mob in mobs]
    listed_paint = listed.paint

    _share_equal_values(mobs)

    assert [_paint_values(mob) for mob in mobs] == before
    assert same.paint is mobs[0].paint
    paints = {id(mob.paint) for mob in mobs}
    assert len(paints) == len(mobs) - 1
    assert listed.paint is listed_paint
    # A paint unequal to every other keeps its own arrays: no paint is built.
    assert width_float.fill_rgbas is not mobs[0].fill_rgbas
    assert int_fill.fill_rgbas is not float_fill.fill_rgbas


class Width(float):
    """A float of a class of its own."""


def _nan(payload: int) -> float:
    return struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000000 | payload))[0]


@pytest.mark.parametrize(
    "assign",
    [
        pytest.param(
            lambda mob: setattr(
                mob,
                "fill_rgbas",
                np.zeros((1, 4), dtype=np.dtype(np.float64, metadata={"unit": "x"})),
            ),
            id="dtype metadata",
        ),
        pytest.param(
            lambda mob: setattr(
                mob, "fill_rgbas", np.zeros((1, 4), dtype=[("r", "f8"), ("g", "f8")])
            ),
            id="structured dtype",
        ),
        pytest.param(
            lambda mob: setattr(mob, "stroke_width", Width(2)), id="a float subclass"
        ),
        pytest.param(
            lambda mob: setattr(mob, "stroke_width", [2]), id="a mutable width"
        ),
    ],
)
def test_a_paint_holding_a_value_not_compared_exactly_is_left_alone(assign):
    mobs = [VMobject().set_fill(RED, 0.5) for _ in range(2)]
    for mob in mobs:
        assign(mob)
    paints = [mob.paint for mob in mobs]
    _share_equal_values(mobs)
    assert [mob.paint for mob in mobs] == paints
    assert mobs[0].paint is not mobs[1].paint


def test_scalars_are_compared_by_their_bytes():
    first, second, third = (VMobject().set_fill(RED, 0.5) for _ in range(3))
    first.sheen_factor = _nan(1)
    second.sheen_factor = _nan(2)
    third.sheen_factor = _nan(1)
    _share_equal_values([first, second, third])
    assert first.paint is third.paint
    assert first.paint is not second.paint


@pytest.mark.parametrize(
    "build",
    [
        lambda: Surface(_wave, resolution=(4, 3)),
        lambda: Cone(resolution=(4, 3)),
        lambda: Arrow3D(LEFT, RIGHT, resolution=4),
    ],
    ids=["surface", "cone", "arrow"],
)
def test_with_the_levers_on_a_surface_builds_no_more_paints(build):
    built = {}
    for levers in (True, False):
        with tempconfig({"speed_levers": levers}), count_work() as work:
            build()
        built[levers] = work.paints
    assert built[True] <= built[False]


def _tagged(levers: bool) -> list[tuple]:
    """The origin of every mobject a Surface made at one line of this file,
    while tagging.
    """
    with ORIGINS.kept():
        ORIGINS.start(str(Path(__file__).parent), __file__)
        with tempconfig({"speed_levers": levers}):
            surface = Surface(_wave, resolution=(4, 3))  # one line for both
        found = [ORIGINS.get(mob) for mob in surface.get_family()]
    assert all(origin is not None for origin in found)
    return [(o.id, o.source_line, o.scene_line) for o in found]


def test_a_surface_s_mobjects_have_the_same_origins_with_the_levers_on_and_off():
    on, off = _tagged(True), _tagged(False)
    assert on == off
    assert len({origin_id for origin_id, _, _ in on}) == len(on)


@pytest.mark.parametrize("levers", [True, False], ids=["on", "off"])
def test_with_the_levers_on_a_surface_finds_its_faces_scene_line_once(
    levers, monkeypatch
):
    calls = []
    find = origins.scene_location

    def counted(*args):
        calls.append(args)
        return find(*args)

    monkeypatch.setattr(origins, "scene_location", counted)
    _tagged(levers)
    faces = 4 * 3
    if levers:
        assert len(calls) < faces
    else:
        # Each face, the Surface and the group its faces are made in.
        assert len(calls) == faces + 2


def _segment_key(levers: bool) -> str:
    """The Cairo segment cache's key of a play over two Surfaces."""
    with tempconfig({"speed_levers": levers}):
        surfaces = [
            Surface(_wave, resolution=(4, 3)),
            Surface(_wave, resolution=(4, 3)).shift(RIGHT),
        ]
        faces = surfaces[0].family_members_with_points()
        assert (faces[0].paint is faces[2].paint) is levers
        return get_hash_from_play_call(
            surfaces[0],
            ThreeDCamera(),
            [],
            surfaces,
            backend="cairo",
            encoder_fingerprint="test",
            renderer_state=None,
        )


def test_the_segment_cache_keys_a_surface_play_the_same_with_the_levers_on_and_off():
    """The key's memo writes a value it has met before, by hash or by
    identity, as a placeholder that does not say which value it repeats: a
    value shared by more owners than before would key two plays that draw
    differently as one. Shared paints are keyed by their content, as equal
    paints were, and each face's points are still an array of its own.
    """
    assert _segment_key(True) == _segment_key(False)


def _sampling_key(levers: bool, last: int) -> str:
    """The segment key of a play whose updater closes over three faces' fill
    arrays: the first two faces' and face ``last``'s.
    """
    with tempconfig({"speed_levers": levers}):
        surface = Surface(_wave, resolution=(4, 3))
        faces = surface.family_members_with_points()
        samples = [faces[0].fill_rgbas, faces[1].fill_rgbas, faces[last].fill_rgbas]

        def tint(mob, alpha):
            mob.set_fill(samples[int(alpha * 2.999)][0, :3])

        return get_hash_from_play_call(
            surface,
            ThreeDCamera(),
            [UpdateFromAlphaFunc(Dot(), tint)],
            [surface],
            backend="cairo",
            encoder_fingerprint="test",
            renderer_state=None,
        )


def test_shared_colour_arrays_a_play_closes_over_key_it_by_content():
    """On a checkerboard, face 2's fill equals face 0's and face 3's face
    1's. With the levers on each pair is one array; the key must still tell
    the two sample lists apart, as it does with the levers off.
    """
    assert _sampling_key(True, 2) != _sampling_key(True, 3)
    assert _sampling_key(True, 2) == _sampling_key(False, 2)
    assert _sampling_key(True, 3) == _sampling_key(False, 3)


def _scene_keys(scene_class: type, levers: bool) -> list[str]:
    keys: list[str] = []

    def recorded(*args, **kwargs):
        key = get_hash_from_play_call(*args, **kwargs)
        keys.append(key)
        return key

    with patch("arachne.renderer.cairo_renderer.get_hash_from_play_call", recorded):
        render(scene_class, 5, disable_caching=False, speed_levers=levers)
    return keys


def test_every_segment_key_of_the_surface_scene_is_the_same_with_the_levers_on_and_off():
    on, off = _scene_keys(Surfaces, True), _scene_keys(Surfaces, False)
    assert len(on) == 3  # two plays and a wait
    assert on == off


class SpecialPaint(Paint):
    """A paint of a class of its own."""


@pytest.mark.parametrize(
    "special_first", [False, True], ids=["plain first", "special first"]
)
def test_a_paint_of_another_class_is_neither_shared_nor_replaced(special_first):
    plain, special = (VMobject().set_fill(RED, 0.5) for _ in range(2))
    special.paint = SpecialPaint(**special.paint.fields())
    mobs = [special, plain] if special_first else [plain, special]
    _share_equal_values(mobs)
    assert type(special.paint) is SpecialPaint
    assert type(plain.paint) is Paint


def test_only_arrays_the_sharing_newly_gives_another_holder_are_marked():
    first = VMobject().set_fill(RED, 0.5)
    copied = first.copy()
    copied.stroke_width = 9
    copied.stroke_width = first.stroke_width  # an equal paint, on the same arrays
    distinct = VMobject().set_fill(RED, 0.5)  # an equal paint, on arrays of its own
    _share_equal_values([first, copied])
    assert copied.paint is first.paint
    assert not is_shared(first.fill_rgbas)
    _share_equal_values([first, distinct])
    assert distinct.paint is first.paint
    assert is_shared(first.fill_rgbas)


def test_only_marked_arrays_are_shared():
    assert not is_shared(None)
    assert not is_shared(np.zeros(3))
    assert not is_shared(VMobject().set_fill(RED, 0.5).fill_rgbas)
