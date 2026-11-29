"""A camera's recorded inputs observed anew are the same as before when the
camera did not change, and are not when any one input did.
"""

from __future__ import annotations

import gc
import weakref
from unittest.mock import patch

import numpy as np

from arachne import Dot, Square, VGroup, tempconfig
from arachne.camera.camera import Camera
from arachne.camera.three_d_camera import ThreeDCamera
from arachne.timeline import draw
from arachne.timeline.draw import CameraExtras


def _observed(camera) -> CameraExtras:
    extras = CameraExtras.observe(camera, None)
    assert extras is not None
    return extras


def test_inputs_observed_anew_of_an_unchanged_camera_are_the_same():
    camera = ThreeDCamera()
    anchor = Dot()
    camera.add_fixed_in_frame_mobjects(Square())
    camera.add_fixed_orientation_mobjects(anchor)
    first, again = _observed(camera), _observed(camera)
    assert first is not again
    assert first.same(again)
    assert again.same(first)


def test_inputs_with_any_one_change_are_not_the_same():
    camera = ThreeDCamera()
    anchor = Dot()
    camera.add_fixed_orientation_mobjects(anchor)
    before = _observed(camera)

    camera.background_opacity = 0.5
    assert not before.same(_observed(camera))
    camera.background_opacity = 1.0
    assert before.same(_observed(camera))

    held = Square()
    camera.add_fixed_in_frame_mobjects(held)
    assert not before.same(_observed(camera))
    camera.remove_fixed_in_frame_mobjects(held)
    assert before.same(_observed(camera))

    anchor.shift(np.array([1.0, 0.0, 0.0]))
    assert not before.same(_observed(camera))


def test_inputs_whose_registration_families_changed_are_not_the_same():
    """Mobjects kept facing the camera by one centre function are one family:
    a member registered apart, or back with its family, at an equal centre,
    changes the inputs though no centre moved.
    """
    camera = ThreeDCamera()
    label = VGroup(Square(0.2), Square(0.1))
    camera.add_fixed_orientation_mobjects(label)
    shared = _observed(camera)
    camera.add_fixed_orientation_mobjects(label[1], center_func=label.get_center)
    apart = _observed(camera)
    assert not shared.same(apart)
    assert not apart.same(shared)
    family = camera.fixed_orientation_mobjects[label]
    camera.add_fixed_orientation_mobjects(label[1], center_func=family)
    assert shared.same(_observed(camera))
    assert not apart.same(_observed(camera))


def test_a_supplied_background_is_the_same_only_as_itself():
    camera = Camera()
    before = _observed(camera)
    camera.set_background(np.zeros_like(camera.background))
    assert not before.same(_observed(camera))


def test_with_the_levers_on_an_unchanged_fixed_in_frame_set_is_one_value():
    camera = ThreeDCamera()
    camera.add_fixed_in_frame_mobjects(VGroup(Square(), Dot()))
    for levers in (True, False):
        with tempconfig({"speed_levers": levers}):
            first, again = _observed(camera), _observed(camera)
        assert first.fixed_in_frame == again.fixed_in_frame
        assert first.fixed_in_frame == frozenset(camera.fixed_in_frame_mobjects)
        assert (first.fixed_in_frame is again.fixed_in_frame) is levers


def test_a_changed_fixed_in_frame_set_is_observed_anew_with_the_levers_on():
    camera = ThreeDCamera()
    other = ThreeDCamera()
    held, added = Square(), Dot()
    camera.add_fixed_in_frame_mobjects(held)
    other.add_fixed_in_frame_mobjects(held)
    with tempconfig({"speed_levers": True}):
        before = _observed(camera)
        assert _observed(other).fixed_in_frame == before.fixed_in_frame
        camera.add_fixed_in_frame_mobjects(added)
        after = _observed(camera)
        assert after.fixed_in_frame == frozenset({held, added})
        assert before.fixed_in_frame == frozenset({held})
        camera.remove_fixed_in_frame_mobjects(added)
        assert _observed(camera).fixed_in_frame == before.fixed_in_frame
        assert not after.same(_observed(camera))


def test_a_fixed_in_frame_set_lives_only_as_long_as_what_observed_it():
    camera = ThreeDCamera()
    camera.add_fixed_in_frame_mobjects(Square())
    with tempconfig({"speed_levers": True}):
        extras = _observed(camera)
    kept = weakref.ref(extras.fixed_in_frame)
    owner = weakref.ref(camera)
    del extras, camera
    gc.collect()
    assert kept() is None
    assert owner() is None


class _Alike(Square):
    """A mobject equal to every other of its class."""

    def __eq__(self, other):
        return isinstance(other, _Alike)

    def __hash__(self):
        return 1


def test_a_fixed_in_frame_set_is_reused_only_for_the_same_mobjects():
    camera = ThreeDCamera()
    first, second = _Alike(), _Alike()
    camera.add_fixed_in_frame_mobjects(first)
    with tempconfig({"speed_levers": True}):
        before = _observed(camera)
        camera.remove_fixed_in_frame_mobjects(first)
        camera.add_fixed_in_frame_mobjects(second)
        after = _observed(camera)
    assert [m is first for m in before.fixed_in_frame] == [True]
    assert [m is second for m in after.fixed_in_frame] == [True]


def test_a_fixed_in_frame_set_is_kept_for_its_camera_only_while_it_lives():
    camera = ThreeDCamera()
    camera.add_fixed_in_frame_mobjects(Square())
    with tempconfig({"speed_levers": True}):
        extras = _observed(camera)
    key = id(camera)
    assert key in draw._FIXED_IN_FRAME
    del camera
    gc.collect()
    # The set lives on in what observed it; its camera's entry does not.
    assert extras.fixed_in_frame
    assert key not in draw._FIXED_IN_FRAME


def _built_in_observing(camera, levers: bool, times: int) -> int:
    """How many sets and frozensets observing ``camera`` ``times`` times
    builds in the draw module.
    """
    built = [0]

    def counting(kind):
        def build(*args):
            built[0] += 1
            return kind(*args)

        return build

    with (
        tempconfig({"speed_levers": levers}),
        patch.object(draw, "frozenset", counting(frozenset), create=True),
        patch.object(draw, "set", counting(set), create=True),
    ):
        # Kept, as a record keeps what it observed.
        kept = [_observed(camera)]
        built[0] = 0
        kept.extend(_observed(camera) for _ in range(times))
    return built[0]


def test_with_the_levers_on_an_unchanged_camera_builds_no_fixed_in_frame_set():
    camera = ThreeDCamera()
    camera.add_fixed_in_frame_mobjects(VGroup(*(Square() for _ in range(20))))
    on = _built_in_observing(camera, True, 5)
    off = _built_in_observing(camera, False, 5)
    assert on <= off
    assert off - on == 5
