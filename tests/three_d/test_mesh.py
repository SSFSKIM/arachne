"""The mesh object as data: built from vertices and triangles, it moves under
every transformation, copies, morphs only into a mesh of its own triangles,
and keys its state. It is private: no public name reaches it.
"""

from __future__ import annotations

import numpy as np
import pytest

import arachne
from arachne import (
    BLUE_D,
    OUT,
    PI,
    RED,
    RIGHT,
    UP,
    FadeIn,
    Square,
    Transform,
)
from arachne.mobject.three_d._mesh import Mesh
from arachne.mobject.three_d.meshers import grid_mesh
from arachne.timeline.keys import unkeyable
from arachne.timeline.record import NodeState, content_fields
from arachne.utils.space_ops import rotation_matrix

#: A tetrahedron: four vertices, four triangles facing outwards.
CORNERS = np.array([[1.0, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]])
FACES = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])


def tetrahedron(**kwargs) -> Mesh:
    return Mesh(CORNERS, FACES, **kwargs)


def sphere(n: int = 24) -> Mesh:
    theta = np.linspace(0, np.pi, n)[:, None]
    phi = np.linspace(0, 2 * np.pi, 2 * n)[None, :]
    grid = np.stack(
        [
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta) * np.ones_like(phi),
        ],
        axis=-1,
    )
    return Mesh(*grid_mesh(grid, closed=(False, True)))


def keys(mob) -> dict[str, bytes]:
    return {name: part for name, part, *_ in content_fields(NodeState.of(mob))}


def test_a_mesh_is_its_vertices_and_its_triangles():
    mesh = tetrahedron()
    assert np.array_equal(mesh.points, CORNERS)
    assert mesh.triangles.dtype == np.uint32
    assert np.array_equal(mesh.triangles, FACES)
    with pytest.raises(ValueError, match="read-only"):
        mesh.triangles[0, 0] = 3
    assert mesh.color == BLUE_D
    assert mesh.opacity == 1.0
    assert mesh.shade_in_3d is True
    assert mesh.vertex_colors is None
    assert mesh.submobjects == []


def test_the_arrays_it_was_given_are_its_own_to_change():
    corners, faces = CORNERS.copy(), FACES.copy()
    mesh = Mesh(corners, faces)
    corners[0] = 9.0
    faces[0] = 3
    assert np.array_equal(mesh.points, CORNERS)
    assert np.array_equal(mesh.triangles, FACES)


@pytest.mark.parametrize(
    ("vertices", "triangles", "kwargs", "says"),
    [
        (CORNERS[:, :2], FACES, {}, "vertices"),
        (np.where(CORNERS > 0, np.nan, CORNERS), FACES, {}, "finite"),
        (CORNERS, FACES[:, :2], {}, "triangles"),
        (CORNERS, FACES + 1, {}, "vertex"),
        (CORNERS, FACES - 1, {}, "vertex"),
        (CORNERS, FACES + 0.5, {}, "whole"),
        (CORNERS, FACES, {"opacity": 1.5}, "opacity"),
        (CORNERS, FACES, {"normals": np.ones((3, 3))}, "normals"),
        (CORNERS, FACES, {"vertex_colors": np.ones((4, 3))}, "vertex_colors"),
        (CORNERS, FACES, {"vertex_colors": np.full((4, 4), 2.0)}, "vertex_colors"),
    ],
    ids=[
        "flat-vertices",
        "nan-vertex",
        "pairs",
        "past-the-end",
        "negative",
        "fractional",
        "opacity",
        "normals",
        "rgb-colours",
        "colours-past-one",
    ],
)
def test_a_mesh_that_is_not_one_is_refused(vertices, triangles, kwargs, says):
    with pytest.raises(ValueError, match=says):
        Mesh(vertices, triangles, **kwargs)


def test_it_moves_under_every_transformation_and_keeps_its_triangles():
    mesh = tetrahedron()
    rotation = rotation_matrix(PI / 3, [1, 2, 3])
    mesh.rotate(PI / 3, axis=[1, 2, 3], about_point=np.zeros(3))
    mesh.scale(2.0, about_point=np.zeros(3))
    mesh.shift(RIGHT)
    expected = CORNERS @ rotation.T * 2.0 + RIGHT
    assert np.allclose(mesh.points, expected)
    mesh.stretch(3.0, dim=1, about_point=np.zeros(3))
    expected[:, 1] *= 3.0
    assert np.allclose(mesh.points, expected)
    mesh.apply_function(lambda p: p + p**2 * 0.1)
    expected = expected + expected**2 * 0.1
    assert np.allclose(mesh.points, expected)
    assert np.array_equal(mesh.triangles, FACES)
    assert np.allclose(mesh.get_center(), (expected.max(0) + expected.min(0)) / 2)


def test_a_rigid_move_keeps_its_shape_and_changes_its_placement():
    """Its vertices as made stay the shape, which a frame uploads once; the
    move is the placement's.
    """
    mesh = sphere()
    shape, affine = mesh._shape()
    assert np.array_equal(affine, np.hstack([np.eye(3), np.zeros((3, 1))]))
    mesh.rotate(PI / 5, axis=UP)
    turned = keys(mesh)["_placement"]
    mesh.shift(OUT)
    moved_shape, moved = mesh._shape()
    assert moved_shape is shape
    assert keys(mesh)["_placement"] != turned
    assert not np.allclose(moved, affine)
    assert np.allclose(shape @ moved[:, :3].T + moved[:, 3], mesh.points)
    # A small mesh is placed too: its shape is uploaded once all the same.
    small = tetrahedron()
    small_shape, _ = small._shape()
    small.shift(UP)
    assert small._shape()[0] is small_shape


def test_given_normals_ride_a_rigid_move_and_are_dropped_by_any_other():
    normals = CORNERS / np.linalg.norm(CORNERS, axis=1, keepdims=True)
    mesh = tetrahedron(normals=normals)
    assert np.array_equal(mesh._shape_normals(), normals)
    mesh.rotate(PI / 4, axis=OUT).scale(2.0)
    assert np.array_equal(mesh._shape_normals(), normals)
    assert np.array_equal(mesh.copy()._shape_normals(), normals)
    mesh.apply_function(lambda p: p * [1.0, 2.0, 3.0] + p[0])
    assert mesh._shape_normals() is None
    assert tetrahedron()._shape_normals() is None


def test_an_explicit_affine_is_placed_keeping_its_shape_and_given_normals():
    normals = CORNERS / np.linalg.norm(CORNERS, axis=1, keepdims=True)
    mesh = tetrahedron(normals=normals)
    shape, _ = mesh._shape()
    matrix = np.array([[2.0, 1, 0], [0, 1, 0], [0.5, 0, 3]])
    mesh.apply_matrix(matrix)
    moved_shape, affine = mesh._shape()
    assert moved_shape is shape
    assert np.array_equal(mesh._shape_normals(), normals)
    assert np.allclose(affine, np.hstack([matrix, np.zeros((3, 1))]))
    assert np.allclose(mesh.points, CORNERS @ matrix.T)
    # About a point, and a smaller matrix filled out with the identity, as
    # any mobject takes them.
    about = tetrahedron().apply_matrix([[0.0, -1], [1, 0]], about_point=UP)
    turned = (CORNERS - UP) @ np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]]).T + UP
    assert np.allclose(about.points, turned)
    assert about._shape()[1][:, 3].any()


def test_an_explicit_affine_maps_any_other_mobject_as_before():
    matrix = np.array([[2.0, 1, 0], [0, 1, 0], [0.5, 0, 3]])
    square = Square()
    expected = square.points @ matrix.T
    assert type(square).apply_matrix is arachne.Mobject.apply_matrix
    assert np.allclose(square.apply_matrix(matrix).points, expected)


def test_a_copy_moves_apart_from_its_original():
    mesh = tetrahedron(color=RED, opacity=0.5)
    twin = mesh.copy()
    twin.shift(UP)
    assert np.array_equal(mesh.points, CORNERS)
    assert np.allclose(twin.points, CORNERS + UP)
    assert twin.triangles is mesh.triangles
    assert (twin.color, twin.opacity) == (RED, 0.5)


def test_every_field_it_records_has_a_content_key():
    mesh = tetrahedron(normals=CORNERS, vertex_colors=np.full((4, 4), 0.5)).shift(UP)
    state = NodeState.of(mesh)
    found = {
        name: unkeyable(value)
        for name, value in zip(state.keys, state.values, strict=True)
    }
    assert found == dict.fromkeys(state.keys)


@pytest.mark.parametrize(
    ("change", "field"),
    [
        (lambda m: setattr(m, "points", m.points + [0.1, 0, 0]), "_points"),
        (lambda m: m.apply_function(lambda p: p + (p[0] > 0.5) * 0.25), "_points"),
        (lambda m: m.set_color(RED), "color"),
        (lambda m: m.set_opacity(0.5), "_opacity"),
    ],
    ids=["every-vertex", "one-vertex", "colour", "opacity"],
)
def test_the_content_key_moves_with_what_it_draws(change, field):
    mesh = tetrahedron()
    before = keys(mesh)
    change(mesh)
    after = keys(mesh)
    assert before[field] != after[field]


def test_the_content_key_moves_with_a_triangle():
    other = FACES.copy()
    other[0] = [0, 2, 1]
    assert keys(tetrahedron())["_triangles"] != keys(Mesh(CORNERS, other))["_triangles"]
    assert keys(tetrahedron())["_triangles"] == keys(tetrahedron())["_triangles"]


def test_a_mesh_morphs_into_a_mesh_of_its_own_triangles():
    mesh = tetrahedron(opacity=0.25)
    target = tetrahedron(color=RED, opacity=0.75).shift(UP)
    play = Transform(mesh, target)
    play.begin()
    play.interpolate(0.5)
    assert np.allclose(mesh.points, CORNERS + UP / 2)
    assert mesh.opacity == pytest.approx(0.5)
    play.interpolate(1.0)
    assert mesh.color == RED
    FadeIn(tetrahedron()).begin()


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (lambda: tetrahedron(), lambda: Mesh(CORNERS, FACES[[1, 0, 2, 3]])),
        (lambda: tetrahedron(), lambda: Mesh(np.vstack([CORNERS, [0, 0, 0]]), FACES)),
        (lambda: tetrahedron(), Square),
        (Square, lambda: tetrahedron()),
    ],
    ids=["other-triangles", "other-vertex-count", "into-a-square", "from-a-square"],
)
def test_any_other_morph_is_refused_by_name(start, end):
    with pytest.raises(ValueError, match=r"mesh.*FadeOut, FadeIn"):
        Transform(start(), end()).begin()


def test_the_mesh_has_no_public_name():
    assert not hasattr(arachne, "Mesh")
    assert "Mesh" not in arachne.__all__
    assert not any(value is Mesh for value in vars(arachne).values())
