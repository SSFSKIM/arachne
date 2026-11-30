"""The scale scenes as both engines run them: a frame id's state is set
directly, whatever was set before it. Run here on Arachne, whose API agrees
with CE 0.20.1's for every call the sources make.
"""

from __future__ import annotations

import numpy as np
import pytest
import sources

import arachne

SIZE = {"pixel_width": 64, "pixel_height": 36}
COUNTS = {"arrows": 16, "arrows_flat": 16, "points": 50, "spheres": 6}


def _state(source: sources.Source) -> list[np.ndarray]:
    camera = source.camera
    found = [np.array([camera.get_phi(), camera.get_theta()])] if source.turns else []
    found += [m.get_all_points().copy() for m in source.mobjects]
    return found


def _built(name: str) -> sources.Source:
    with arachne.tempconfig(SIZE):
        return sources.build(arachne, name, COUNTS[name])


@pytest.mark.parametrize("name", sorted(COUNTS))
def test_a_frame_state_is_the_same_whatever_was_set_before(name):
    direct, stepped = _built(name), _built(name)
    direct.set_state(37)
    for k in (5, 80, 99, 37):
        stepped.set_state(k)
    for a, b in zip(_state(direct), _state(stepped), strict=True):
        np.testing.assert_allclose(a, b, atol=1e-12)


@pytest.mark.parametrize("name", ["arrows", "points"])
def test_the_orbit_turns_the_camera_to_the_frame_id(name):
    source = _built(name)
    source.set_state(37)
    assert source.camera.get_theta() == pytest.approx(sources.orbit_theta(37))
    assert source.camera.get_phi() == pytest.approx(sources.PHI)


def test_the_flat_camera_is_still():
    source = _built("arrows_flat")
    before = _state(source)
    source.set_state(37)
    assert not source.turns
    for a, b in zip(before, _state(source), strict=True):
        np.testing.assert_array_equal(a, b)


def test_the_spheres_sit_at_the_benchmark_placements():
    source = _built("spheres")
    for k in (0, 37):
        source.set_state(k)
        at = sources.sphere_placements(source.count, k)[:, :, 3]
        centres = np.array([s.get_center() for s in source.mobjects])
        np.testing.assert_allclose(centres, at, atol=1e-12)


def test_the_sphere_field_is_n_fill_only_surfaces_of_the_prototype_resolution():
    source = _built("spheres")
    assert source.count == len(source.mobjects) == COUNTS["spheres"]
    for sphere in source.mobjects:
        assert isinstance(sphere, arachne.Sphere)
        # 8 bands pole to pole by 16 around: the prototype's 8 by 16.
        assert len(sphere.submobjects) == 8 * 16
        assert sphere.width == pytest.approx(2 * sources.SPHERE_RADIUS, rel=0.05)
        # Fill only, as the core draws a mesh's instances: no face is stroked.
        for face in sphere.submobjects:
            assert face.get_stroke_width() == 0
            assert face.get_fill_opacity() == 1


def test_the_arrow_count_is_the_arrows_drawn():
    source = _built("arrows")
    (field,) = source.mobjects
    assert source.count == len(field.submobjects) == 16
