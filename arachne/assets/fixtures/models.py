"""The engine's model fixtures, generated: a model's file is binary, so none
is committed, and each is written by :func:`build` when it is needed.

:func:`build` gives a fixture's files by relative path: its ``.glb``, made
by the engine's glTF writer (:func:`~arachne.assets.gltf.write_glb`), and
its ``manifest.json``, with the admission record the admission tool's model
checks find (:func:`~arachne.assets.admission.model_results`) at the
fixture's digest. Every number is a sum of powers of two, so the bytes are
the same on every run and every machine; :data:`DIGESTS` holds each
fixture's digest, and a test builds each twice and holds both to it.
:func:`provision` writes a fixture into a directory of the process's own,
removed when the process ends, and gives the directory; the asset reader
calls it for ``fixture:<name>``, and then loads the asset as any other.

- ``nested-box``: a shell, a box 2 metres on each side open at the top; a
  lid closing it, hinged along the shell's back edge (its node's origin is
  the hinge); and inside, a core, a unit cube whose top and bottom are one
  material and whose sides another, two primitives of one mesh. The lid and
  the core are children of the shell. Two anchors: ``core-top``, the middle
  of the core's top, and ``lid-edge``, the middle of the lid's free edge.

Five more each carry one defect; the first four fail admission
(:data:`DEFECTS`):

- ``truncated-model``: ``nested-box``'s file cut short (``model_reads``,
  the other two unmeasured);
- ``two-file-model``: ``nested-box`` in glTF's two-file form, a ``.gltf``
  text and its ``.bin`` (likewise);
- ``missing-part``: ``nested-box`` whose lid node lost its mesh
  (``model_reads`` and ``parts_found``);
- ``stray-anchor``: ``nested-box`` whose ``core-top`` floats above the core
  (``anchor_off_part``);
- ``shiny-box``: a unit cube whose one material carries metallic,
  roughness, emissive and an extension's data, which the engine does not
  draw: it is admitted, and reported ``model.material_unused`` when loaded.
"""

from __future__ import annotations

__all__ = ["DEFECTS", "DIGESTS", "NAMES", "build", "provision"]

import atexit
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from arachne.assets.gltf import (
    GltfScene,
    Material,
    Mesh,
    Node,
    Primitive,
    pack_glb,
    scene_document,
    write_glb,
)
from arachne.assets.manifest import MANIFEST, MODEL_VERSION, digest, parse_manifest

#: Every model fixture, by name.
NAMES = (
    "nested-box",
    "truncated-model",
    "two-file-model",
    "missing-part",
    "stray-anchor",
    "shiny-box",
)
#: The model fixtures that carry a defect admission finds, and the checks it
#: fails: a file that cannot be parsed leaves the other two unmeasured, and
#: a part with no geometry is unreadable (``model_reads``) as well as not
#: found (``parts_found``).
DEFECTS = {
    "truncated-model": ("model_reads", "parts_found", "anchor_off_part"),
    "two-file-model": ("model_reads", "parts_found", "anchor_off_part"),
    "missing-part": ("model_reads", "parts_found"),
    "stray-anchor": ("anchor_off_part",),
}
#: Each fixture's digest, as its admission record attests it.
DIGESTS = {
    "nested-box": (
        "sha256:180ab02f5298e49729c74225a672d2764041b91d6a32f777ab66b8f35944a3ea"
    ),
    "truncated-model": (
        "sha256:8249b0abc0176c8601c6a885e548d387969df3ed8665247de229be328117f8cb"
    ),
    "two-file-model": (
        "sha256:a6092a6327ff42404d5e9b92c622e7a28b80a0f6e675cbbf72cb72efcdfcad74"
    ),
    "missing-part": (
        "sha256:a7e3a041816e3d577dda10e5826a31eeacb0286bc9f788acbcd481e5dc6d0f29"
    ),
    "stray-anchor": (
        "sha256:6be1b020ae9d28ea43568fb3dfefde2d5164443e7f1019201de9cb7f69a37ac5"
    ),
    "shiny-box": (
        "sha256:02d6c0610b24d59ef90d3f9ad188787b99095f4f367ffe744eef6fd40080a036"
    ),
}
_PROVENANCE = {
    "source_url": None,
    "author": "the engine's fixture generator",
    "license": "none",
    "credit_line": None,
    "retrieved_at": None,
}


def _quad(
    origin: tuple[float, ...], u: tuple[float, ...], v: tuple[float, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The four corners, the two triangles and the normals of the
    rectangle with corner ``origin`` and sides ``u`` and ``v``, its front
    on the side of ``u`` x ``v``.
    """
    o, a, b = (np.array(x, dtype=np.float64) for x in (origin, u, v))
    corners = np.array([o, o + a, o + a + b, o + b])
    normal = np.cross(a, b)
    normal = normal / np.abs(normal).max()
    return corners, np.array([[0, 1, 2], [0, 2, 3]]), np.tile(normal, (4, 1))


def _faces(low: float, high: float, faces: list[str]) -> tuple[np.ndarray, ...]:
    """The faces ``faces`` (``+x``, ``-y`` and so on) of the cube from
    ``low`` to ``high`` on each axis, as one primitive's corners, triangles
    and normals, each face's front outwards.
    """
    side = high - low
    corners: list[np.ndarray] = []
    triangles: list[np.ndarray] = []
    normals: list[np.ndarray] = []
    for face in faces:
        axis = "xyz".index(face[1])
        u_axis, v_axis = (axis + 1) % 3, (axis + 2) % 3
        if face[0] == "-":
            u_axis, v_axis = v_axis, u_axis
        origin = [low] * 3
        origin[axis] = high if face[0] == "+" else low
        u, v = [0.0] * 3, [0.0] * 3
        u[u_axis], v[v_axis] = side, side
        c, t, n = _quad(tuple(origin), tuple(u), tuple(v))
        triangles.append(t + 4 * len(corners))
        corners.append(c)
        normals.append(n)
    return np.concatenate(corners), np.concatenate(triangles), np.concatenate(normals)


def _primitive(faces: tuple[np.ndarray, ...], material: int) -> Primitive:
    corners, triangles, normals = faces
    return Primitive(corners, triangles, normals, material)


def _moved_by(x: float, y: float, z: float) -> tuple[float, ...]:
    """A translation, as a node's matrix: 16 numbers, column-major."""
    return (1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, x, y, z, 1.0)


def _nested_box(lid_mesh: bool = True) -> GltfScene:
    lid = _quad((-1.0, 0.0, 0.0), (0.0, 0.0, 2.0), (2.0, 0.0, 0.0))
    return GltfScene(
        nodes=(
            Node("Shell", 0, (1, 2)),
            Node("Lid", 1 if lid_mesh else None, (), _moved_by(0.0, 1.0, -1.0)),
            Node("Core", 2, (), _moved_by(0.0, -0.25, 0.0)),
        ),
        meshes=(
            Mesh(
                "Shell", (_primitive(_faces(-1, 1, ["+x", "-x", "-y", "+z", "-z"]), 0),)
            ),
            Mesh("Lid", (_primitive(lid, 1),)),
            Mesh(
                "Core",
                (
                    _primitive(_faces(-0.5, 0.5, ["+y", "-y"]), 2),
                    _primitive(_faces(-0.5, 0.5, ["+x", "-x", "+z", "-z"]), 3),
                ),
            ),
        ),
        materials=(
            Material("Shell", (0.5, 0.25, 0.125, 1.0)),
            Material("Lid", (0.25, 0.5, 0.125, 1.0)),
            Material("Cap", (0.75, 0.125, 0.125, 1.0)),
            Material("Side", (0.125, 0.25, 0.75, 1.0)),
        ),
        roots=(0,),
    )


_NESTED_PARTS = [
    {"name": "shell", "node": 0},
    {"name": "lid", "node": 1},
    {"name": "core", "node": 2},
]


def _nested_anchors(core_top: float = 0.5) -> list[dict[str, Any]]:
    return [
        {"name": "core-top", "part": "core", "at": [0.0, core_top, 0.0]},
        {"name": "lid-edge", "part": "lid", "at": [0.0, 0.0, 2.0]},
    ]


def _shiny_box() -> bytes:
    scene = GltfScene(
        nodes=(Node("Box", 0),),
        meshes=(
            Mesh(
                "Box",
                (
                    _primitive(
                        _faces(-0.5, 0.5, ["+x", "-x", "+y", "-y", "+z", "-z"]), 0
                    ),
                ),
            ),
        ),
        materials=(Material("Shiny", (0.75, 0.75, 0.5, 1.0)),),
        roots=(0,),
    )
    document, binary = scene_document(scene)
    material = document["materials"][0]
    material["pbrMetallicRoughness"].update(metallicFactor=0.875, roughnessFactor=0.25)
    material["emissiveFactor"] = [0.5, 0.5, 0.0]
    material["extensions"] = {"KHR_materials_clearcoat": {"clearcoatFactor": 1.0}}
    document["extensionsUsed"] = ["KHR_materials_clearcoat"]
    return pack_glb(document, binary)


def _two_file(scene: GltfScene, stem: str) -> dict[str, bytes]:
    document, binary = scene_document(scene)
    document["buffers"] = [{"uri": f"{stem}.bin", "byteLength": len(binary)}]
    text = json.dumps(document, indent=2, sort_keys=True) + "\n"
    return {f"{stem}.gltf": text.encode("utf-8"), f"{stem}.bin": binary}


def _model(
    name: str,
    file: str,
    size: float,
    parts: list[dict[str, Any]],
    anchors: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "manifest_version": MODEL_VERSION,
        "name": name,
        "version": 1,
        "kind": "model",
        "requires": [],
        "size": {"width": size, "height": size, "depth": size},
        "model": {"file": file, "scale": 1.0, "parts": parts, "anchors": anchors},
        "provenance": _PROVENANCE,
    }


def _files(name: str) -> tuple[dict[str, Any], dict[str, bytes]]:
    """The manifest of the fixture ``name``, without its checks, and its
    files.
    """
    if name == "shiny-box":
        file = f"{name}.glb"
        return _model(name, file, 1.0, [{"name": "box", "node": 0}], []), {
            file: _shiny_box()
        }
    if name == "two-file-model":
        files = _two_file(_nested_box(), name)
        return _model(
            name, f"{name}.gltf", 2.0, _NESTED_PARTS, _nested_anchors()
        ), files
    file = f"{name}.glb"
    data = write_glb(_nested_box(lid_mesh=name != "missing-part"))
    if name == "truncated-model":
        data = data[: len(data) // 2]
    anchors = _nested_anchors(0.875 if name == "stray-anchor" else 0.5)
    return _model(name, file, 2.0, _NESTED_PARTS, anchors), {file: data}


def build(name: str) -> dict[str, bytes]:
    """The files of the model fixture ``name`` by relative path: its model
    file (two, for ``two-file-model``) and its ``manifest.json`` with the
    admission record the tool finds. A name that is no fixture is a
    ``KeyError``.
    """
    if name not in NAMES:
        raise KeyError(f"{name!r} is not a model fixture; they are {', '.join(NAMES)}")
    from arachne.assets.admission import AdmissionReport, model_results

    document, files = _files(name)
    manifest = parse_manifest(document, f"fixture:{name}")
    assert manifest.model is not None
    named = manifest.model.file
    report = AdmissionReport(
        manifest.name,
        manifest.version,
        manifest.kind,
        digest(document, {named: files[named]}),
        model_results(manifest, files[named]),
    )
    written = {key: value for key, value in document.items() if key != "provenance"}
    written.update(checks=report.checks(), provenance=document["provenance"])
    text = json.dumps(written, indent=2, ensure_ascii=False) + "\n"
    return {**files, MANIFEST: text.encode("utf-8")}


#: The directory this process writes model fixtures into, made when the
#: first is asked for, and the process that made it.
_ROOT: tuple[Path, int] | None = None


def provision(name: str) -> Path:
    """The directory holding the model fixture ``name``, written there now
    (:func:`build`): one directory per fixture in a directory of the
    process's own, removed when the process ends.
    """
    global _ROOT
    if _ROOT is None or _ROOT[1] != os.getpid():
        _ROOT = (Path(tempfile.mkdtemp(prefix="arachne-model-fixtures-")), os.getpid())
        atexit.register(_remove, *_ROOT)
    directory = _ROOT[0] / name
    directory.mkdir(exist_ok=True)
    for path, data in build(name).items():
        (directory / path).write_bytes(data)
    return directory


def _remove(root: Path, process: int) -> None:
    if os.getpid() == process:
        shutil.rmtree(root, ignore_errors=True)
