"""The glTF reader and writer: the subset read, what is reported as unused,
and each refusal, as ``model.unreadable`` with its reason, one test each.
Every file is built in memory by the engine's own writer, then changed one
way at a time.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from arachne.assets.gltf import (
    SCENE_AXES,
    GltfScene,
    Material,
    Mesh,
    Node,
    Primitive,
    distance_to_triangles,
    pack_glb,
    read_glb,
    scene_document,
    scene_matrix,
    write_glb,
)
from arachne.assets.manifest import ModelPartSpec, ModelSpec
from arachne.assets.reader import read_model
from arachne.lint.raised import RaisedFinding

from .helpers import refused

#: One triangle, one material.
TRIANGLE = Primitive(
    np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    np.array([[0, 1, 2]]),
    np.array([[0.0, 0.0, 1.0]] * 3),
    0,
)


def _scene() -> GltfScene:
    """A root holding a child moved by a translation, each with a mesh."""
    return GltfScene(
        nodes=(
            Node("Root", 0, (1,)),
            Node(
                "Child",
                1,
                (),
                (1.0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 1.0, 0, 0.5, 0.25, -2.0, 1.0),
            ),
        ),
        meshes=(Mesh("A", (TRIANGLE,)), Mesh(None, (TRIANGLE,))),
        materials=(Material("Red", (0.5, 0.0, 0.0, 1.0)),),
        roots=(0,),
    )


def _edited(edit: Callable[[dict[str, Any], bytes], bytes | None]) -> bytes:
    """``_scene()``'s file with its document changed by ``edit``, which may
    also give the binary chunk to write instead.
    """
    document, binary = scene_document(_scene())
    document = copy.deepcopy(document)
    replaced = edit(document, binary)
    return pack_glb(document, binary if replaced is None else replaced)


def _reason(data: bytes) -> str:
    error = refused("model.unreadable", lambda: read_glb(data))
    return error.detail["reason"]


def test_the_writer_reads_back_to_the_same_scene_with_the_same_bytes():
    data = write_glb(_scene())
    assert data == write_glb(_scene())
    again = read_glb(data)
    assert again == _scene()
    assert write_glb(again) == data
    assert data[:4] == b"glTF"
    assert len(data) % 4 == 0


def test_a_node_moved_by_translation_rotation_and_scale_is_moved_in_that_order():
    def trs(document, binary):
        node = document["nodes"][1]
        del node["matrix"]
        node.update(translation=[1, 2, 3], rotation=[0, 0, 0.6, 0.8], scale=[2, 1, 1])

    scene = read_glb(_edited(trs))
    # A quarter of x, z, w = 0.6, 0.8 turns about z by 2 atan(0.75).
    angle = 2 * np.arctan2(0.6, 0.8)
    turn = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ]
    )
    expected = np.eye(4)
    expected[:3, :3] = turn @ np.diag([2, 1, 1])
    expected[:3, 3] = [1, 2, 3]
    assert np.allclose(scene.nodes[1].transform(), expected)
    assert np.allclose(scene.world(1), expected)


def test_the_files_axes_go_to_the_scenes_by_one_fixed_rule():
    assert np.array_equal(SCENE_AXES @ [0, 1, 0], [0, 0, 1])  # up stays up
    assert np.array_equal(SCENE_AXES @ [0, 0, 1], [0, -1, 0])  # towards the viewer
    assert np.array_equal(SCENE_AXES @ [1, 0, 0], [1, 0, 0])
    assert np.linalg.det(SCENE_AXES) == 1
    assert np.array_equal(scene_matrix(3.0) @ [0, 1, 0, 1], [0, 0, 3, 1])


def test_a_base_colour_is_linear_and_shown_through_the_srgb_curve():
    material = Material("m", (0.0, 0.214041140, 1.0, 1.0))
    red, green, blue = material.display_rgb()
    assert (red, blue) == (0.0, pytest.approx(1.0))
    assert green == pytest.approx(0.5, abs=1e-6)


def test_appearance_data_it_does_not_draw_is_listed_as_unused():
    def shiny(document, binary):
        material = document["materials"][0]
        material["pbrMetallicRoughness"].update(metallicFactor=0.5, roughnessFactor=1)
        material.update(emissiveFactor=[0, 0.5, 0], alphaMode="BLEND")
        material["normalTexture"] = {"index": 0}
        document["meshes"][1]["primitives"][0]["attributes"]["COLOR_0"] = 0
        document["extensionsUsed"] = ["KHR_texture_transform"]

    assert read_glb(_edited(shiny)).unused == (
        (None, "extension KHR_texture_transform"),
        (0, "metallicFactor"),
        (0, "roughnessFactor"),
        (0, "emissiveFactor"),
        (0, "normalTexture"),
        (0, "alphaMode"),
        (0, "COLOR_0"),
    )
    # A plain file has nothing unused; a black emission is no emission.
    assert read_glb(write_glb(_scene())).unused == ()


def test_a_vertex_no_triangle_uses_widens_no_box():
    stray = Primitive(
        np.vstack([TRIANGLE.positions, [[100.0, 100.0, 100.0]]]),
        TRIANGLE.triangles,
        None,
        0,
    )
    scene = GltfScene(
        (Node(None, 0),), (Mesh(None, (stray,)),), (Material(None),), (0,)
    )
    low, high = scene.box()
    assert (tuple(low), tuple(high)) == ((0.0, 0.0, 0.0), (1.0, 1.0, 0.0))


def test_the_writer_leaves_out_empty_arrays():
    plain = Primitive(TRIANGLE.positions, TRIANGLE.triangles)
    scene = GltfScene((Node(None, 0),), (Mesh(None, (plain,)),), (), (0,))
    document, _ = scene_document(scene)
    assert "materials" not in document
    assert "material" not in document["meshes"][0]["primitives"][0]
    assert read_glb(write_glb(scene)) == scene


def test_a_scene_with_no_roots_is_written_without_an_empty_list():
    scene = GltfScene((), (), (), ())
    document, _ = scene_document(scene)
    assert document["scenes"] == [{}]
    assert read_glb(write_glb(scene)) == scene


def test_the_distance_to_triangles_is_to_the_nearest_point_of_any():
    corners = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [5, 5, 5]])
    triangles = np.array([[0, 1, 2], [3, 3, 3]])
    assert distance_to_triangles([0.25, 0.25, 0.5], corners, triangles) == 0.5
    assert distance_to_triangles([2, 0, 0], corners, triangles) == 1
    assert distance_to_triangles([5, 5, 6], corners, triangles) == 1
    assert distance_to_triangles([0, 0, 0], corners, triangles[:0]) == np.inf


def test_a_refusal_is_model_unreadable_with_its_reason():
    error = refused("model.unreadable", lambda: read_glb(b"not a model"))
    assert "is not a binary glTF file" in error.detail["reason"]
    assert error.severity == "error"


# The refusals, one test each


def test_a_required_extension_is_refused():
    def requires(document, binary):
        document["extensionsRequired"] = ["KHR_draco_mesh_compression"]

    reason = _reason(_edited(requires))
    assert "requires the extensions KHR_draco_mesh_compression" in reason


def test_a_primitive_that_is_not_triangles_is_refused():
    def lines(document, binary):
        document["meshes"][0]["primitives"][0]["mode"] = 1

    assert "draws triangles (mode 4) alone" in _reason(_edited(lines))


def test_a_sparse_accessor_is_refused():
    def sparse(document, binary):
        document["accessors"][0]["sparse"] = {"count": 1}

    assert "accessors[0] is sparse" in _reason(_edited(sparse))


def test_an_accessor_nothing_reads_is_checked_too():
    def unread(extra: dict[str, Any]):
        def edit(document, binary):
            document["accessors"].append({"bufferView": 0, "count": 1, **extra})

        return edit

    floats = {"componentType": 5126, "type": "VEC3"}
    assert "accessors[6] is sparse" in _reason(
        _edited(unread({**floats, "sparse": {}}))
    )
    assert "accessors[6] reaches past its buffer view" in _reason(
        _edited(unread({**floats, "count": 1000}))
    )
    assert "accessors[6].componentType is 5127" in _reason(
        _edited(unread({"componentType": 5127, "type": "VEC3"}))
    )
    assert "accessors[6].type is 'VEC5'" in _reason(
        _edited(unread({"componentType": 5126, "type": "VEC5"}))
    )


def test_a_matrix_of_small_components_is_sized_with_padded_columns():
    """A MAT3 of unsigned bytes starts each column on a multiple of 4
    bytes: it ends after 4 + 4 + 3 = 11 bytes, not 9.
    """

    def matrices(*view_lengths: int):
        def edit(document, binary):
            for length in view_lengths:
                document["bufferViews"].append(
                    {"buffer": 0, "byteOffset": 0, "byteLength": length}
                )
                document["accessors"].append(
                    {
                        "bufferView": len(document["bufferViews"]) - 1,
                        "componentType": 5121,
                        "count": 1,
                        "type": "MAT3",
                    }
                )

        return edit

    assert read_glb(_edited(matrices(11))) == _scene()
    # Beside one that fits, one 9 bytes long is cut short.
    assert "accessors[7] reaches past its buffer view" in _reason(
        _edited(matrices(11, 9))
    )


def test_a_component_type_written_as_a_float_is_refused_as_unreadable():
    def floated(document, binary):
        document["accessors"][0]["componentType"] = 5126.0

    assert "accessors[0].componentType is 5126.0" in _reason(_edited(floated))


def test_an_accessor_past_its_buffer_view_is_refused():
    def overlong(document, binary):
        document["accessors"][0]["count"] = 4

    assert "accessors[0] reaches past its buffer view" in _reason(_edited(overlong))


def test_a_buffer_view_past_the_buffer_is_refused():
    def overlong(document, binary):
        document["bufferViews"][0]["byteLength"] = len(binary) + 4

    assert "reaches past the file's buffer" in _reason(_edited(overlong))


def test_an_index_past_the_vertices_is_refused():
    def wild(document, binary):
        # The first primitive's indices are its third accessor: name vertex 7.
        view = document["bufferViews"][document["accessors"][2]["bufferView"]]
        data = bytearray(binary)
        data[view["byteOffset"] : view["byteOffset"] + 4] = (7).to_bytes(4, "little")
        return bytes(data)

    assert "names vertex 7, and the primitive has 3" in _reason(_edited(wild))


def test_morph_targets_are_refused():
    def morphs(document, binary):
        document["meshes"][0]["primitives"][0]["targets"] = [{"POSITION": 0}]

    assert "has morph targets" in _reason(_edited(morphs))


def test_a_transform_that_cannot_be_inverted_is_refused():
    def flattened(document, binary):
        node = document["nodes"][1]
        del node["matrix"]
        node["scale"] = [1, 0, 1]

    assert "nodes[1]'s transform cannot be inverted" in _reason(_edited(flattened))


def test_the_two_file_form_is_refused_as_such():
    document, binary = scene_document(_scene())
    document["buffers"] = [{"uri": "model.bin", "byteLength": len(binary)}]
    text = json.dumps(document).encode()
    assert "glTF's two-file form" in _reason(text)
    # The same buffer in another file, named from a binary file.
    assert "buffers[0] is in another file" in _reason(pack_glb(document, binary))


def test_a_file_cut_short_is_refused():
    data = write_glb(_scene())
    assert "the file is cut short" in _reason(data[:-8])


def test_a_node_tree_that_is_not_a_tree_is_refused():
    def two_parents(document, binary):
        document["nodes"][1]["children"] = [1]

    assert "not a tree" in _reason(_edited(two_parents))


# What a file means by its parts


def _spec(**parts: int) -> ModelSpec:
    return ModelSpec(
        "model.glb", 1.0, tuple(ModelPartSpec(n, i) for n, i in parts.items()), ()
    )


def _model_reason(data: bytes, spec: ModelSpec) -> str:
    error = refused("model.unreadable", lambda: read_model(data, spec, "a model"))
    assert error.detail["asset"] == "a model"
    assert error.detail["file"] == "model.glb"
    return error.detail["reason"]


def test_a_named_part_with_no_geometry_under_it_is_refused():
    def empty(document, binary):
        del document["nodes"][1]["mesh"]

    data = _edited(empty)
    assert read_model(data, _spec(root=0), "a model") is not None
    reason = _model_reason(data, _spec(root=0, child=1))
    assert "the part child is the node 1, which has no triangle under it" in reason
    reason = _model_reason(write_glb(_scene()), _spec(root=0, ghost=5))
    assert "the part ghost is the node 5, and the file has 2 nodes" in reason


def test_a_skin_on_a_named_part_is_refused():
    def skinned(node: int):
        def edit(document, binary):
            document["skins"] = [{"joints": [0]}]
            document["nodes"][node]["skin"] = 0

        return edit

    reason = _model_reason(_edited(skinned(1)), _spec(child=1))
    assert "the part child holds a skinned mesh (node 1)" in reason
    # A skin on geometry no part holds touches no part.
    assert read_model(_edited(skinned(0)), _spec(child=1), "a model") is not None


def test_an_animation_that_moves_a_named_part_is_refused():
    def animated(document, binary):
        document["animations"] = [
            {"channels": [{"sampler": 0, "target": {"node": 0, "path": "rotation"}}]}
        ]

    data = _edited(animated)
    # The root carries the child: moving it moves the part.
    reason = _model_reason(data, _spec(child=1))
    assert "an animation moves the node 0, which carries the part child" in reason


def test_a_part_takes_its_descendants_that_are_not_parts():
    from arachne.assets.gltf import part_nodes

    scene = read_glb(write_glb(_scene()))
    assert part_nodes(scene, {"root": 0}) == {"root": (0, 1)}
    assert part_nodes(scene, {"root": 0, "child": 1}) == {"root": (0,), "child": (1,)}


def test_a_readable_model_reads_to_its_scene():
    scene = read_model(write_glb(_scene()), _spec(root=0, child=1), "a model")
    assert isinstance(scene, GltfScene)
    with pytest.raises(RaisedFinding):
        read_model(b"", _spec(root=0), "a model")
