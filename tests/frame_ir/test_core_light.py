"""The light the core draws a 3D scene in, as ``core_light`` and the soft
light's parameters name it: from a config file's ``[CLI]`` section or set at
run time, CE's by default, the soft light selectable, a value the core does
not take refused.
"""

from __future__ import annotations

import numpy as np
import pytest

from arachne import BLUE, DEGREES, RED, Sphere, Text, tempconfig
from arachne._config.utils import ManimConfig, make_config_parser
from arachne.camera.three_d_camera import ThreeDCamera
from arachne.frame_ir.canonical import RATIO_GRID
from arachne.frame_ir.core_painter import CorePainter, light_model
from arachne.mobject.three_d.three_d_utils import (
    get_3d_vmob_end_corner_index,
    get_3d_vmob_unit_normal,
)

arachne_core = pytest.importorskip("arachne_core")

SMALL = {"pixel_width": 192, "pixel_height": 108}


def test_a_config_files_cli_section_names_the_light_and_its_parameters(tmp_path):
    cfg = tmp_path / "light.cfg"
    cfg.write_text(
        "[CLI]\ncore_light = ce\ncore_light_ambient = 0.5\ncore_light_wrap = 0.25\n"
    )
    named = ManimConfig().digest_file(str(cfg))
    assert named.core_light == "ce"
    assert (named.core_light_ambient, named.core_light_wrap) == (0.5, 0.25)


def test_the_default_is_ces_light_and_the_soft_light_takes_the_cores_own_parameters():
    default = ManimConfig().digest_parser(make_config_parser())
    assert default.core_light == "ce"
    assert (default.core_light_ambient, default.core_light_wrap) == (None, None)
    with tempconfig({"core_light": default.core_light}):
        assert light_model() is None
    with tempconfig({"core_light": "soft"}):
        assert light_model() == (1, arachne_core.SOFT_DIFFUSE)


def test_a_parameter_set_at_run_time_is_the_light_the_core_is_handed():
    ambient, wrap = arachne_core.SOFT_DIFFUSE
    with tempconfig({"core_light": "soft", "core_light_ambient": 0.6}):
        assert light_model() == (1, (0.6, wrap))
    with tempconfig({"core_light": "soft", "core_light_wrap": "0"}):
        assert light_model() == (1, (ambient, 0.0))
    with tempconfig({"core_light": "ce", "core_light_ambient": 0.6}):
        assert light_model() is None


@pytest.mark.parametrize(
    ("key", "value"),
    [("core_light", "phong"), ("core_light_ambient", "bright")],
)
def test_a_light_or_parameter_the_config_does_not_know_is_refused(key, value):
    config = ManimConfig().digest_parser(make_config_parser())
    with pytest.raises(ValueError, match=key):
        setattr(config, key, value)


def _painted(**light):
    """A red sphere drawn on the core in ``light``: the delta it was handed
    and the frame.
    """
    with tempconfig({**SMALL, **light}):
        sphere = Sphere(resolution=(8, 16), fill_color=RED, checkerboard_colors=False)
        camera = ThreeDCamera()
        camera.set_phi(70 * DEGREES)
        camera.set_theta(-30 * DEGREES)
        painter = CorePainter()
        frame = painter.paint(camera, [("moving", [sphere])], roots=[sphere])
    return painter.last, frame


def _face_group(delta):
    (record,) = [record for _, record in delta.set if record.kind == "face_group"]
    return record.fields


def test_a_surface_in_the_soft_light_carries_its_corners_smooth_normals():
    sent, _ = _painted(core_light="soft")
    assert sent.view["light_model"] == (1, arachne_core.SOFT_DIFFUSE)
    fields = _face_group(sent)
    assert "normals" not in fields
    normals = np.array(fields["corner_normals"])
    assert normals.shape == (4 * len(fields["uv"]), 3)
    np.testing.assert_allclose(np.linalg.norm(normals, axis=-1), 1.0, atol=1e-6)
    np.testing.assert_array_equal(normals, np.round(normals / RATIO_GRID) * RATIO_GRID)


def test_a_surface_in_ces_light_is_handed_ces_normals_and_no_light_model():
    sent, _ = _painted(core_light="ce")
    assert "light_model" not in sent.view
    fields = _face_group(sent)
    assert "corner_normals" not in fields
    assert "normals" in fields


def test_a_higher_ambient_share_lightens_the_side_away_from_the_light():
    _, dim = _painted(core_light="soft", core_light_ambient=0.1)
    _, bright = _painted(core_light="soft", core_light_ambient=0.9)
    lit = dim[..., 3] > 0
    assert lit.sum() > 1000
    assert bright[lit, 0].astype(int).sum() > dim[lit, 0].astype(int).sum()


def test_an_ambient_share_outside_its_range_is_refused_by_the_core():
    with pytest.raises(arachne_core.XfError, match=r"ambient share in 0\.\.=1"):
        _painted(core_light="soft", core_light_ambient=1.5)


def test_a_shaded_glyph_carries_ces_normals_in_the_field_it_always_had():
    """A shaded glyph drawn on the core in CE's light carries, at both lit
    corners, the normal CE lights it by there. A glyph of one contour (L)
    closes with a cubic of no length, so its first corner's chord three back
    is exactly zero: CE's normal there is the other chord turned toward +Z,
    ``OUT`` for a label in the xy-plane, and the writer carries it, not the
    zero vector. A glyph of several contours (B) has no such corner. Both
    deltas are written at one XF version: the normal rides in ``normals``.
    """
    versions = []
    for letter in "LB":
        glyph = Text(letter, font_size=160).set_shade_in_3d(True)[0]
        with tempconfig({**SMALL, "core_light": "ce"}):
            camera = ThreeDCamera()
            camera.set_phi(60 * DEGREES)
            camera.set_theta(-60 * DEGREES)
            painter = CorePainter()
            painter.paint(camera, [("moving", [glyph])], roots=[glyph])
        sent = painter.last
        (record,) = [r for _, r in sent.set if r.kind == "path"]
        corners = (0, get_3d_vmob_end_corner_index(glyph))
        want = [get_3d_vmob_unit_normal(glyph, i) for i in corners]
        np.testing.assert_allclose(
            record.fields["normals"], want, rtol=0, atol=RATIO_GRID
        )
        if letter == "L":
            points = glyph.points
            assert (points[-4] == points[0]).all(), "the closing cubic's corner"
            np.testing.assert_array_equal(record.fields["normals"][0], (0, 0, 1))
        versions.append(bytes(sent.to_core().to_bytes())[:4])
    assert versions[0] == versions[1], versions


def _interior(frame: np.ndarray, margin: int = 2) -> np.ndarray:
    """The pixels a glyph covers, ``margin`` pixels in from any edge: those at
    least half as bright as the frame's brightest, eroded (an antialiased
    edge, its notches included, is not the light's to judge).
    """
    level = frame[..., :3].max(-1).astype(int)
    inside = level * 2 >= level.max()
    for _ in range(margin):
        inside &= np.roll(inside, 1, 0) & np.roll(inside, -1, 0)
        inside &= np.roll(inside, 1, 1) & np.roll(inside, -1, 1)
    return inside


@pytest.mark.parametrize("light", ["soft", "ce"])
def test_shaded_text_on_the_core_is_one_colour_inside_each_glyph(light):
    """Shaded ``Text``, made by its constructor and drawn on the core through
    the scene's extraction and the snapped writer, is lit flat by the soft
    light: one colour inside each glyph, a single contour (L, S) or several
    (B, 8), whichever way each winds, however near the light. CE's light runs
    a gradient across them.
    """
    text = Text("LSB8", font_size=160, color=BLUE).set_shade_in_3d(True)
    camera_settings = {"pixel_width": 1280, "pixel_height": 720, "core_light": light}
    flat = []
    for glyph in text:
        with tempconfig(camera_settings):
            camera = ThreeDCamera()
            camera.set_phi(60 * DEGREES)
            camera.set_theta(-60 * DEGREES)
            # A light near the text, so a glyph lit at its corners runs a
            # gradient the eye sees.
            camera.light_source.move_to(np.array([-3.0, -1.0, 1.5]))
            painter = CorePainter()
            frame = painter.paint(camera, [("moving", [glyph])], roots=[glyph])
        inside = _interior(frame)
        assert inside.sum() > 500, inside.sum()
        rgb = frame[inside][:, :3].astype(int)
        flat.append(int((rgb.max(0) - rgb.min(0)).max()) <= 1)
    assert all(flat) == (light == "soft"), flat


def test_a_cached_segment_is_keyed_by_the_soft_light_and_ces_keeps_the_cores_key():
    """A play's cache key carries the light it is drawn in on the core: a
    render in the soft light never reuses CE's segments or another soft
    light's, and CE's light keys a segment as the core always has.
    """
    from arachne.renderer.cairo_renderer import CairoRenderer

    renderer = object.__new__(CairoRenderer)
    renderer.camera = ThreeDCamera()
    states = {}
    for name, light in {
        "ce": {"core_light": "ce"},
        "soft": {"core_light": "soft"},
        "softer": {"core_light": "soft", "core_light_ambient": 0.7},
    }.items():
        with tempconfig({"draw_path": "core", **light}):
            states[name] = renderer._painter_state()
    assert states["ce"] == ("core",)
    assert len(set(states.values())) == 3
    with tempconfig({"draw_path": "cairo", "core_light": "soft"}):
        assert renderer._painter_state() == ()
