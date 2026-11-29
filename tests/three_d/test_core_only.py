"""A frame holding a mesh is refused by name, ``render.core_only``, wherever
it would be captured: only the core draws a mesh, and until its writer
places one, every capture asks the camera, which refuses it rather than
draw nothing. A refused render writes no file.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from arachne import Camera, Group, Mobject, Square, ThreeDCamera, tempconfig
from arachne.lint.codes import CODES
from arachne.lint.raised import RaisedFinding
from arachne.session import Session
from arachne.timeline.camera_code import display_funcs_rewired

from . import mesh_scenes
from .mesh_scenes import Holding, HoldingInAGroup, tetrahedron

SCENES = Path(mesh_scenes.__file__)
SMALL = {"pixel_width": 96, "pixel_height": 54, "frame_rate": 15}


def line_of(tag: str) -> int:
    for number, line in enumerate(SCENES.read_text().splitlines(), start=1):
        if line.rstrip().endswith(f"# @{tag}"):
            return number
    raise LookupError(tag)


def files_under(root: Path) -> list[str]:
    return sorted(str(path) for path in root.rglob("*") if path.is_file())


def assert_core_only(error: RaisedFinding, camera: type) -> None:
    assert error.code == "render.core_only"
    assert error.severity == "error"
    assert error.detail["subject"].startswith("Mesh")
    assert camera.__name__ in error.detail["cause"]
    assert "Mesh" in str(error)
    assert "core" in str(error)


def test_the_code_names_the_core_and_never_advises_cairo():
    entry = CODES["render.core_only"]
    assert entry.severity == "error"
    assert entry.cls == "CoreOnly"
    assert entry.detail == ("subject", "path", "cause")
    assert entry.meaning == (
        "a scene holds an object only the core draws, and this frame would be"
        " drawn another way"
    )
    assert "ThreeDCamera" in entry.fix
    assert "auto or core" in entry.fix
    assert "Cairo" not in entry.fix


@pytest.mark.parametrize("draw_path", ["cairo", "ir_cairo", "core"])
def test_a_render_holding_a_mesh_is_refused_and_writes_no_file(tmp_path, draw_path):
    if draw_path != "cairo":
        pytest.importorskip("arachne_core")
    media = tmp_path / "media"
    with (
        tempconfig({**SMALL, "media_dir": str(media), "draw_path": draw_path}),
        pytest.raises(RaisedFinding) as refused,
    ):
        Holding().render()
    assert_core_only(refused.value, ThreeDCamera)
    assert files_under(media) == []


def test_a_2d_render_holding_a_mesh_in_a_group_is_refused(tmp_path):
    media = tmp_path / "media"
    with (
        tempconfig({**SMALL, "media_dir": str(media)}),
        pytest.raises(RaisedFinding) as refused,
    ):
        HoldingInAGroup().render()
    assert_core_only(refused.value, Camera)
    assert files_under(media) == []


@pytest.mark.parametrize("camera_class", [Camera, ThreeDCamera])
def test_a_camera_used_alone_refuses_a_mesh_and_draws_nothing(camera_class):
    with tempconfig(SMALL):
        camera = camera_class()
        before = np.array(camera.pixel_array)
        with pytest.raises(RaisedFinding) as refused:
            camera.capture_mobjects([Square(), tetrahedron()])
    assert_core_only(refused.value, camera_class)
    assert np.array_equal(camera.pixel_array, before)


def test_the_camera_s_display_entry_refuses_a_mesh_too():
    with tempconfig(SMALL):
        camera = Camera()
        plain = Mobject()
        assert camera.display_funcs[Mobject]([plain], camera.pixel_array) == [plain]
        with pytest.raises(RaisedFinding) as refused:
            camera.display_funcs[Mobject]([plain, tetrahedron()], camera.pixel_array)
    assert_core_only(refused.value, Camera)
    # The entry is still the camera's own.
    assert not display_funcs_rewired(camera)


def test_an_image_of_a_mesh_is_refused_and_none_is_saved(tmp_path):
    with tempconfig({**SMALL, "media_dir": str(tmp_path / "media")}):
        mesh = tetrahedron()
        for capture in (
            mesh.get_image,
            lambda: mesh.save_image("held"),
            Group(Square(), mesh).get_image,
        ):
            with pytest.raises(RaisedFinding) as refused:
                capture()
            assert_core_only(refused.value, Camera)
    assert files_under(tmp_path) == []


def test_a_session_s_frame_holding_a_mesh_is_refused_at_the_mesh_s_line(tmp_path):
    session = Session.open(
        SCENES, "Holding", config={**SMALL, "media_dir": str(tmp_path / "media")}
    )
    try:
        with pytest.raises(RaisedFinding) as refused:
            session.frame(0.1)
    finally:
        session.close()
    assert_core_only(refused.value, ThreeDCamera)
    assert refused.value.line == line_of("mesh")
