"""A frame holding a mesh is refused by name, ``render.core_only``, wherever
it would be captured: only the core draws a mesh, and until its writer
places one, every capture asks the camera, which refuses it rather than
draw nothing. A mesh of no vertex (a level that crosses nothing) is a mesh
all the same, refused as one rather than passed over as point-free. A
refused render writes no file, in its own process or with workers.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from arachne import (
    Camera,
    Group,
    Mobject,
    MovingCamera,
    Square,
    ThreeDCamera,
    tempconfig,
)
from arachne.camera.camera import display_plain_mobjects
from arachne.lint.codes import CODES
from arachne.lint.raised import RaisedFinding
from arachne.session import Session
from arachne.timeline.camera_code import display_funcs_rewired
from arachne.utils.hashing import get_json

from ..renderer.test_workers import at, renders
from . import mesh_scenes
from .mesh_scenes import (
    AfterAPlay,
    Holding,
    HoldingInAGroup,
    HoldingNothing,
    HoldingNothingInAGroup,
    no_crossing,
    tetrahedron,
)

SCENES = Path(mesh_scenes.__file__)
SMALL = {"pixel_width": 96, "pixel_height": 54, "frame_rate": 15}

#: Each kind of mesh, with its scenes: one of four triangles, and one of no
#: vertex at all; the tag of the line of the scene that made it.
MESHES = {
    "tetrahedron": (tetrahedron, Holding, HoldingInAGroup, "mesh"),
    "no-crossing": (no_crossing, HoldingNothing, HoldingNothingInAGroup, "empty"),
}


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
@pytest.mark.parametrize("kind", MESHES)
def test_a_render_holding_a_mesh_is_refused_and_writes_no_file(
    tmp_path, draw_path, kind
):
    if draw_path != "cairo":
        pytest.importorskip("arachne_core")
    scene = MESHES[kind][1]
    media = tmp_path / "media"
    with (
        tempconfig({**SMALL, "media_dir": str(media), "draw_path": draw_path}),
        pytest.raises(RaisedFinding) as refused,
    ):
        scene().render()
    assert_core_only(refused.value, ThreeDCamera)
    assert files_under(media) == []


@pytest.mark.parametrize("kind", MESHES)
def test_a_2d_render_holding_a_mesh_in_a_group_is_refused(tmp_path, kind):
    scene = MESHES[kind][2]
    media = tmp_path / "media"
    with (
        tempconfig({**SMALL, "media_dir": str(media)}),
        pytest.raises(RaisedFinding) as refused,
    ):
        scene().render()
    assert_core_only(refused.value, Camera)
    assert files_under(media) == []


@pytest.mark.parametrize("draw_path", ["cairo", "ir_cairo", "core"])
def test_a_cached_render_refused_after_a_play_keeps_no_segment(tmp_path, draw_path):
    """Caching on, an ordinary play drawn and its segment written before the
    mesh is held: the refusal takes that segment too, and says where the
    mesh was made.
    """
    if draw_path != "cairo":
        pytest.importorskip("arachne_core")
    media = tmp_path / "media"
    settings = {
        **SMALL,
        "media_dir": str(media),
        "draw_path": draw_path,
        "disable_caching": False,
    }
    with tempconfig(settings), pytest.raises(RaisedFinding) as refused:
        AfterAPlay().render()
    assert_core_only(refused.value, ThreeDCamera)
    assert refused.value.line == line_of("after")
    assert files_under(media) == []


@pytest.fixture(scope="module")
def by_workers(tmp_path_factory) -> tuple[dict, Path]:
    """Two plays drawn by two workers, the second holding a mesh: what the
    render did and wrote, rendered once for the tests below.
    """
    root = tmp_path_factory.mktemp("by-workers")
    (found,) = renders(root, "AfterAPlay", [at(2, draw_path="cairo")], file=SCENES)
    return found, root


def test_a_render_by_workers_refused_after_a_play_writes_no_file(by_workers):
    """The worker drawing the mesh's play refuses it, which fails the
    render, and nothing is left.
    """
    found, root = by_workers
    assert found["forks"] == 2
    assert found["error"] is not None
    assert "render.core_only" in found["error"]
    assert found["movie_exists"] is False
    assert found["left"] == []
    assert found["children"] == []
    assert files_under(root / "media") == []


# The finding crosses the worker boundary as a worker's failure today, its
# code only in the message: carrying it whole (code and line) comes with the
# work that makes meshes draw, which edits the renderer.
@pytest.mark.xfail(
    strict=True, reason="the worker boundary carries no structured finding yet"
)
def test_a_render_by_workers_raises_the_finding_whole_at_the_mesh_s_line(by_workers):
    found, _ = by_workers
    assert found["error_type"] == "RaisedFinding"
    assert found["error_code"] == "render.core_only"
    assert found["error_line"] == line_of("after")


@pytest.mark.parametrize("camera_class", [Camera, ThreeDCamera])
@pytest.mark.parametrize("kind", MESHES)
def test_a_camera_used_alone_refuses_a_mesh_and_draws_nothing(camera_class, kind):
    make = MESHES[kind][0]
    with tempconfig(SMALL):
        camera = camera_class()
        before = np.array(camera.pixel_array)
        with pytest.raises(RaisedFinding) as refused:
            camera.capture_mobjects([Square(), make()])
    assert_core_only(refused.value, camera_class)
    assert np.array_equal(camera.pixel_array, before)


@pytest.mark.parametrize("kind", MESHES)
def test_the_camera_s_display_entry_refuses_a_mesh_too(kind):
    make = MESHES[kind][0]
    with tempconfig(SMALL):
        camera = Camera()
        plain = Mobject()
        assert camera.display_funcs[Mobject]([plain], camera.pixel_array) == [plain]
        with pytest.raises(RaisedFinding) as refused:
            camera.display_funcs[Mobject]([plain, make()], camera.pixel_array)
    error = refused.value
    assert error.code == "render.core_only"
    assert error.detail["subject"].startswith("Mesh")
    assert "the display of plain mobjects" in error.detail["cause"]
    # The entry is still the camera's own.
    assert not display_funcs_rewired(camera)


@pytest.mark.parametrize("camera_class", [Camera, MovingCamera, ThreeDCamera])
def test_every_camera_s_display_entry_is_the_one_engine_function(camera_class):
    with tempconfig(SMALL):
        first, second = camera_class(), camera_class()
    assert first.display_funcs[Mobject] is display_plain_mobjects
    assert second.display_funcs[Mobject] is display_plain_mobjects
    assert not display_funcs_rewired(first)


@pytest.mark.parametrize("camera_class", [Camera, ThreeDCamera])
def test_the_display_entry_keys_a_play_s_segment_as_the_do_nothing_entry_did(
    camera_class,
):
    """A segment cached before the entry refused meshes is found again: the
    camera's part of the key reads the entry as the lambda it was.
    """
    with tempconfig(SMALL):
        camera = camera_class()
    entry = json.loads(get_json(camera.display_funcs[Mobject]))
    assert entry == {
        "code": "            Mobject: lambda batch, pa: batch,  # Do nothing\n",
        "nonlocals": {},
    }


def test_a_camera_made_after_the_entry_is_rebound_keys_and_reads_as_rewired(
    monkeypatch,
):
    """Scene code that rebinds the module's name before a camera is made
    gives that camera a function of its own: keyed by its own source and
    told from the engine's, never as the do-nothing entry.
    """
    import arachne.camera.camera as camera_module

    with tempconfig(SMALL):
        stock = Camera()

    def own(batch, pixel_array):
        return batch[:1]

    monkeypatch.setattr(camera_module, "display_plain_mobjects", own)
    with tempconfig(SMALL):
        rebound = Camera()
    assert rebound.display_funcs[Mobject] is own
    stock_key = json.loads(get_json(stock.display_funcs[Mobject]))
    rebound_key = json.loads(get_json(rebound.display_funcs[Mobject]))
    assert "lambda batch, pa: batch" in stock_key["code"]
    assert "return batch[:1]" in rebound_key["code"]
    assert rebound_key != stock_key
    assert not display_funcs_rewired(stock)
    assert display_funcs_rewired(rebound)


def test_two_cameras_key_the_shared_display_entry_each_in_full():
    """Each camera held a lambda of its own; one function shared by two
    cameras in one key is read in full in each, not as a repeat.
    """
    with tempconfig(SMALL):
        first, second = Camera(), Camera()
    both = json.loads(
        get_json({"first": first.display_funcs, "second": second.display_funcs})
    )
    assert both["first"] == both["second"]
    assert "lambda batch, pa: batch" in json.dumps(both["second"])


def test_a_wrapper_of_the_display_entry_is_told_from_it():
    with tempconfig(SMALL):
        camera = Camera()

    def wrapper(batch, pixel_array):
        return display_plain_mobjects(batch, pixel_array)

    wrapper.__name__ = display_plain_mobjects.__name__
    wrapper.__qualname__ = display_plain_mobjects.__qualname__
    wrapper.__module__ = display_plain_mobjects.__module__
    camera.display_funcs[Mobject] = wrapper
    assert display_funcs_rewired(camera)


@pytest.mark.parametrize("kind", MESHES)
def test_an_image_of_a_mesh_is_refused_and_none_is_saved(tmp_path, kind):
    make = MESHES[kind][0]
    with tempconfig({**SMALL, "media_dir": str(tmp_path / "media")}):
        mesh = make()
        for capture in (
            mesh.get_image,
            lambda: mesh.save_image("held"),
            Group(Square(), mesh).get_image,
        ):
            with pytest.raises(RaisedFinding) as refused:
                capture()
            assert_core_only(refused.value, Camera)
    assert files_under(tmp_path) == []


@pytest.mark.parametrize("kind", MESHES)
def test_a_session_s_frame_holding_a_mesh_is_refused_at_the_mesh_s_line(tmp_path, kind):
    scene, tag = MESHES[kind][1], MESHES[kind][3]
    session = Session.open(
        SCENES, scene.__name__, config={**SMALL, "media_dir": str(tmp_path / "media")}
    )
    try:
        with pytest.raises(RaisedFinding) as refused:
            session.frame(0.1)
    finally:
        session.close()
    assert_core_only(refused.value, ThreeDCamera)
    assert refused.value.line == line_of(tag)
