"""Models in glTF 2.0's single-file binary form (``.glb``): the subset the
engine reads, and a writer of that same subset.

:func:`read_glb` reads a file's bytes into a :class:`GltfScene`: its node
tree with each node's transform, its meshes, each a list of triangle
primitives (positions, optional normals, triangles, a material), and each
material's base colour factor. It reads with NumPy and the standard library
alone. Everything else a file may hold is either ignored, because it does
not change what is drawn (cameras, texture coordinates, tangents, names), or
listed in :attr:`GltfScene.unused` as appearance data the engine does not
draw (:data:`UNUSED_FIELDS`), or refused, as ``model.unreadable`` with the
reason, when drawing without it would draw the model wrong:

- a file that is not glTF 2.0's binary form, or is cut short or overlong
  (the two-file form, a ``.gltf`` text file with its buffers beside it, is
  named as such: it is converted when the asset is prepared);
- an extension the file requires (``extensionsRequired``);
- a buffer that is not the file's own binary chunk (a ``uri``);
- a primitive that is not triangles (``mode`` other than 4), or that has
  morph targets;
- an accessor that is sparse, has no buffer view, or reaches past its buffer
  view or its buffer; a component type or element type other than the one
  its use takes (positions and normals ``VEC3`` floats; indices unsigned
  bytes, shorts or ints); an index past the primitive's vertices; a position
  or normal that is not finite;
- a node tree that is not a tree, an index to nothing, and a node transform
  that cannot be inverted (or is not affine, or gives both ``matrix`` and a
  translation, rotation or scale).

What a file means by a part and what moves one (a skin or an animation that
touches a named part, a named part with no geometry under it) is asked with
the manifest's parts in hand: :func:`part_problems`.

Coordinates in a :class:`GltfScene` are the file's own: glTF's metres, +Y
up, +Z towards the viewer. :data:`SCENE_AXES` is the one fixed rule that
maps them to the scene's axes (the file's +Y to the scene's +Z, its +Z to
the scene's -Y, +X kept), applied with the manifest's ``scale`` by
:func:`scene_matrix`. A material's base colour factor is linear, as glTF
defines it: :meth:`Material.display_rgb` is the colour a picture shows,
through the sRGB transfer function.

:func:`write_glb` writes a :class:`GltfScene` as a ``.glb`` of the subset
read, deterministically: the same scene gives the same bytes on every run
and every machine, and :func:`read_glb` reads them back to an equal scene
(but :attr:`~GltfScene.unused`, :attr:`~GltfScene.skins` and
:attr:`~GltfScene.animated`, which it does not write).
:func:`scene_document` and :func:`pack_glb` are its two halves, the JSON
document with its binary chunk and the container, for a writer that adds
what the subset does not hold.
"""

from __future__ import annotations

__all__ = [
    "SCENE_AXES",
    "UNUSED_FIELDS",
    "GltfScene",
    "Material",
    "Mesh",
    "Node",
    "Primitive",
    "Unreadable",
    "distance_to_triangles",
    "pack_glb",
    "parse_glb",
    "empty_parts",
    "moved_parts",
    "part_geometry",
    "part_nodes",
    "part_primitives",
    "part_problems",
    "read_glb",
    "scene_document",
    "scene_matrix",
    "write_glb",
]

import json
import math
import struct
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, NoReturn

import numpy as np

from .manifest import read_json, refuse

#: The file's axes in the scene's: column ``i`` is where the file's axis
#: ``i`` goes. The file's +X stays +X, its +Y (up) is the scene's +Z, its +Z
#: (towards the viewer) the scene's -Y. A rotation: lengths and handedness
#: are kept.
SCENE_AXES = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
SCENE_AXES.setflags(write=False)
#: What a file may carry that changes a picture and that the engine does
#: not draw: it is listed in :attr:`GltfScene.unused`, and the model is drawn
#: in each material's base colour alone.
UNUSED_FIELDS = (
    "metallicFactor",
    "roughnessFactor",
    "metallicRoughnessTexture",
    "baseColorTexture",
    "emissiveFactor",
    "emissiveTexture",
    "normalTexture",
    "occlusionTexture",
    "alphaMode",
    "COLOR_n",
    "extensions",
)

_MAGIC = b"glTF"
_JSON = 0x4E4F534A
_BIN = 0x004E4942
_HEADER = struct.Struct("<4sII")
_CHUNK = struct.Struct("<II")
#: A component type's NumPy type, little-endian.
_COMPONENTS = {
    5120: np.dtype("i1"),
    5121: np.dtype("u1"),
    5122: np.dtype("<i2"),
    5123: np.dtype("<u2"),
    5125: np.dtype("<u4"),
    5126: np.dtype("<f4"),
}
_WIDTHS = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT2": 4,
    "MAT3": 9,
    "MAT4": 16,
}
#: A matrix type's columns, each as many rows long.
_COLUMNS = {"MAT2": 2, "MAT3": 3, "MAT4": 4}
_INDEX_TYPES = (5121, 5123, 5125)
_TRIANGLES = 4
_IDENTITY = (
    1.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
    0.0,
    0.0,
    0.0,
    0.0,
    1.0,
)
#: How far below its largest a linear part's smallest singular value may
#: be before the transform counts as one that cannot be inverted.
_SINGULAR = 1e-12


class Unreadable(Exception):
    """A file that is not a model of the subset read, and why."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _no(reason: str) -> NoReturn:
    raise Unreadable(reason)


def _frozen(array: np.ndarray) -> np.ndarray:
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False)
class Primitive:
    """One triangle primitive: ``positions`` (``n`` by 3, the file's
    floats), ``triangles`` (``m`` by 3 indices into them, counter-clockwise
    seen from the front, as glTF has it), ``normals`` (``n`` by 3, or
    ``None`` where the file gives none) and its ``material``'s index, or
    ``None`` for glTF's default material. Its arrays are read-only.
    """

    positions: np.ndarray
    triangles: np.ndarray
    normals: np.ndarray | None = None
    material: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "positions", _frozen(np.array(self.positions, dtype=np.float64))
        )
        object.__setattr__(
            self, "triangles", _frozen(np.array(self.triangles, dtype=np.uint32))
        )
        if self.normals is not None:
            object.__setattr__(
                self, "normals", _frozen(np.array(self.normals, dtype=np.float64))
            )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Primitive):
            return NotImplemented
        normals = (
            other.normals is None
            if self.normals is None
            else other.normals is not None
            and np.array_equal(self.normals, other.normals)
        )
        return (
            self.material == other.material
            and np.array_equal(self.positions, other.positions)
            and np.array_equal(self.triangles, other.triangles)
            and normals
        )

    __hash__ = None  # type: ignore[assignment]


@dataclass(frozen=True)
class Mesh:
    """A mesh: its ``name`` in the file (never an interface) and its
    ``primitives``.
    """

    name: str | None
    primitives: tuple[Primitive, ...]


@dataclass(frozen=True)
class Material:
    """A material: its ``name`` in the file and its base colour factor,
    linear red, green, blue and alpha, as glTF defines it.
    """

    name: str | None
    base_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_color", tuple(float(c) for c in self.base_color))

    def display_rgb(self) -> tuple[float, float, float]:
        """The base colour's red, green and blue as a picture shows them:
        each linear value through the sRGB transfer function.
        """
        return tuple(_srgb(c) for c in self.base_color[:3])  # type: ignore[return-value]


def _srgb(linear: float) -> float:
    if linear <= 0.0031308:
        return 12.92 * linear
    return float(1.055 * linear ** (1 / 2.4) - 0.055)


@dataclass(frozen=True)
class Node:
    """A node: its ``name`` in the file, its ``mesh``'s index or ``None``,
    its ``children`` and its transform, ``matrix``, 16 numbers in glTF's
    column-major order; ``skin``, the index of the skin its mesh is bound to.
    """

    name: str | None = None
    mesh: int | None = None
    children: tuple[int, ...] = ()
    matrix: tuple[float, ...] = _IDENTITY
    skin: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "matrix", tuple(float(v) for v in self.matrix))

    def transform(self) -> np.ndarray:
        """Its transform as a 4 by 4 matrix acting on columns."""
        return np.array(self.matrix, dtype=np.float64).reshape(4, 4).T


@dataclass(frozen=True)
class GltfScene:
    """A model as read: its ``nodes``, ``meshes`` and ``materials``, by
    index, and ``roots``, the nodes of the file's default scene. ``skins``
    holds each skin's joint nodes and ``animated`` every node an animation
    moves, for :func:`part_problems`; ``unused``, each piece of appearance
    data the engine does not draw, as ``(material, field)``: ``material``
    the index of the material that carries it, or ``None`` for the file
    itself (an extension it uses, vertex colours under glTF's default
    material).
    """

    nodes: tuple[Node, ...]
    meshes: tuple[Mesh, ...]
    materials: tuple[Material, ...]
    roots: tuple[int, ...]
    skins: tuple[tuple[int, ...], ...] = ()
    animated: tuple[int, ...] = ()
    unused: tuple[tuple[int | None, str], ...] = field(default=())

    def parents(self) -> dict[int, int]:
        """Each node that has a parent, and its parent."""
        return {
            child: index
            for index, node in enumerate(self.nodes)
            for child in node.children
        }

    def world(self, index: int) -> np.ndarray:
        """The node ``index``'s transform from its own coordinates to the
        file's, through every ancestor.
        """
        parents = self.parents()
        matrix = self.nodes[index].transform()
        while index in parents:
            index = parents[index]
            matrix = self.nodes[index].transform() @ matrix
        return matrix

    def in_model(self) -> tuple[int, ...]:
        """Every node of the default scene: the roots and their descendants,
        each once, depth first.
        """
        found: list[int] = []
        stack = list(reversed(self.roots))
        while stack:
            index = stack.pop()
            found.append(index)
            stack.extend(reversed(self.nodes[index].children))
        return tuple(found)

    def box(self) -> tuple[np.ndarray, np.ndarray] | None:
        """The lowest and highest corner of every triangle's corners in the
        default scene, in the file's coordinates (a vertex no triangle uses
        is not drawn, and widens nothing); ``None`` for a model with no
        triangle.
        """
        corners = [
            _moved(
                self.world(index),
                primitive.positions[np.unique(primitive.triangles)],
            )
            for index in self.in_model()
            for primitive in self._primitives(index)
        ]
        corners = [c for c in corners if len(c)]
        if not corners:
            return None
        stacked = np.concatenate(corners)
        return stacked.min(axis=0), stacked.max(axis=0)

    def _primitives(self, index: int) -> tuple[Primitive, ...]:
        mesh = self.nodes[index].mesh
        return () if mesh is None else self.meshes[mesh].primitives


def _moved(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def scene_matrix(scale: float) -> np.ndarray:
    """The 4 by 4 matrix from the file's coordinates to the scene's: the
    axes mapped by :data:`SCENE_AXES`, each metre ``scale`` scene units.
    """
    matrix = np.eye(4)
    matrix[:3, :3] = scale * SCENE_AXES
    return matrix


# Reading


def read_glb(data: bytes) -> GltfScene:
    """The model ``data`` holds, a ``.glb`` of the subset the module
    describes; raises ``model.unreadable``, with the reason, for anything
    else.
    """
    try:
        return parse_glb(data)
    except Unreadable as error:
        refuse(
            "model.unreadable",
            f"the model cannot be read: {error.reason}",
            reason=error.reason,
        )


def parse_glb(data: bytes) -> GltfScene:
    """As :func:`read_glb`, raising :class:`Unreadable` instead. A file is
    checked member by member, each refusal with its reason; the last net
    names any other way a file's members fail to fit together as unreadable
    too, never an error of the reader's own.
    """
    document, binary = _container(data)
    try:
        return _Document(document, binary).scene()
    except Unreadable:
        raise
    except (TypeError, ValueError, KeyError, IndexError, AttributeError) as error:
        _no(f"its members do not fit together ({type(error).__name__}: {error})")


def _container(data: bytes) -> tuple[Mapping[str, Any], bytes | None]:
    """The JSON document and the binary chunk (``None`` where there is
    none) of the ``.glb`` ``data``.
    """
    if data[:64].lstrip()[:1] == b"{":
        _no(
            "it is glTF's two-file form, a JSON text with its buffers in other"
            " files, not the single binary file the engine reads: convert it to"
            " one .glb when the asset is prepared"
        )
    if len(data) < _HEADER.size or data[:4] != _MAGIC:
        _no("it is not a binary glTF file (it does not begin with glTF's header)")
    _, version, length = _HEADER.unpack_from(data)
    if version != 2:
        _no(f"it is binary glTF version {version}, and the engine reads version 2")
    if length > len(data):
        _no(
            f"it ends after {len(data)} bytes, and its header says it holds"
            f" {length}: the file is cut short"
        )
    if length < len(data):
        _no(f"it holds {len(data)} bytes, and its header says {length}")
    chunks: list[tuple[int, bytes]] = []
    at = _HEADER.size
    while at < length:
        if at + _CHUNK.size > length:
            _no("its last chunk's header is cut short")
        size, kind = _CHUNK.unpack_from(data, at)
        at += _CHUNK.size
        if at + size > length:
            _no(f"a chunk says it holds {size} bytes, past the file's end")
        chunks.append((kind, data[at : at + size]))
        at += size
    if not chunks or chunks[0][0] != _JSON:
        _no("its first chunk is not its JSON document")
    try:
        document = read_json(chunks[0][1])
    except ValueError as error:
        _no(f"its JSON document cannot be read ({error})")
    if not isinstance(document, dict):
        _no("its JSON document is not an object")
    binary = chunks[1][1] if len(chunks) > 1 and chunks[1][0] == _BIN else None
    return document, binary


def _extent(size: int, kind: str) -> tuple[int, int]:
    """An element's packed length in bytes, and where its last byte ends,
    for components of ``size`` bytes and the element type ``kind``: glTF
    starts each column of a matrix on a multiple of 4 bytes, so a matrix
    of 1- or 2-byte components has padded columns, and its last column
    ends before its padding.
    """
    if kind not in _COLUMNS:
        return size * _WIDTHS[kind], size * _WIDTHS[kind]
    rows = _COLUMNS[kind]
    column = rows * size
    padded = -(-column // 4) * 4
    return padded * rows, padded * (rows - 1) + column


@dataclass(frozen=True)
class _Layout:
    """Where an accessor's values lie: its ``component`` and element
    ``kind``, ``count`` elements from byte ``offset`` of the buffer, each
    ``stride`` bytes after the last; ``strided``, whether its view gives a
    stride.
    """

    component: int
    kind: str
    count: int
    offset: int
    stride: int
    strided: bool


class _Document:
    """Reads one glTF document with its binary chunk into a scene."""

    def __init__(self, document: Mapping[str, Any], binary: bytes | None) -> None:
        self.document = document
        self.binary = binary
        #: The file's one buffer, once read.
        self.buffer = b""
        self.unused: dict[tuple[int | None, str], None] = {}
        #: Every accessor's layout, checked before any is read.
        self.layouts: list[_Layout] = []

    # Values

    def array(self, holder: Mapping[str, Any], name: str, at: str) -> list[Any]:
        value = holder.get(name, [])
        if not isinstance(value, list):
            _no(f"{at}.{name} is not a list")
        return value

    def objects(self, name: str) -> list[Mapping[str, Any]]:
        found = self.array(self.document, name, "the document")
        for i, item in enumerate(found):
            if not isinstance(item, dict):
                _no(f"{name}[{i}] is not an object")
        return found

    def index(self, value: Any, count: int, at: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            _no(f"{at} is not an index")
        if not 0 <= value < count:
            _no(f"{at} is {value}, and there are {count}")
        return value

    def count(self, value: Any, at: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            _no(f"{at} is not a count")
        return value

    def numbers(self, value: Any, size: int, at: str) -> tuple[float, ...]:
        if not isinstance(value, list) or len(value) != size:
            _no(f"{at} is not {size} numbers")
        for item in value:
            if isinstance(item, bool) or not isinstance(item, (int, float)):
                _no(f"{at} is not {size} numbers")
        return tuple(float(item) for item in value)

    # The document

    def scene(self) -> GltfScene:
        document = self.document
        self.version()
        required = self.array(document, "extensionsRequired", "the document")
        if required:
            names = ", ".join(str(name) for name in required)
            _no(f"it requires the extensions {names}, which the engine does not read")
        for name in self.array(document, "extensionsUsed", "the document"):
            self.unused[(None, f"extension {name}")] = None
        self.buffer = self.buffers()
        self.layouts = [
            self.layout(a, i) for i, a in enumerate(self.objects("accessors"))
        ]
        materials = tuple(
            self.material(m, i) for i, m in enumerate(self.objects("materials"))
        )
        meshes = tuple(
            self.mesh(m, i, len(materials))
            for i, m in enumerate(self.objects("meshes"))
        )
        listed = [self.skin(s, i) for i, s in enumerate(self.objects("skins"))]
        nodes = tuple(
            self.node(n, i, len(meshes), len(listed))
            for i, n in enumerate(self.objects("nodes"))
        )
        skins = tuple(
            tuple(self.index(j, len(nodes), f"skins[{i}].joints") for j in joints)
            for i, joints in enumerate(listed)
        )
        roots = self.roots(nodes)
        animated = self.animated(len(nodes))
        return GltfScene(
            nodes=nodes,
            meshes=meshes,
            materials=materials,
            roots=roots,
            skins=skins,
            animated=animated,
            unused=tuple(self.unused),
        )

    def version(self) -> None:
        asset = self.document.get("asset")
        if not isinstance(asset, dict) or not isinstance(asset.get("version"), str):
            _no("its document has no asset.version")
        for member in ("version", "minVersion"):
            value = asset.get(member)
            if value is None:
                continue
            major, _, minor = str(value).partition(".")
            if member == "version" and major != "2":
                _no(f"it is glTF {value}, and the engine reads glTF 2")
            if member == "minVersion" and (major, minor) != ("2", "0"):
                _no(f"it needs a reader of glTF {value}, and the engine reads 2.0")

    def buffers(self) -> bytes:
        """The file's one buffer: its binary chunk, as long as ``buffers[0]``
        says; a buffer in another file is refused.
        """
        buffers = self.objects("buffers")
        for i, buffer in enumerate(buffers):
            if "uri" in buffer:
                _no(
                    f"buffers[{i}] is in another file or a data address, and the"
                    " engine reads one binary file whose buffer is its own binary"
                    " chunk: convert it to one .glb when the asset is prepared"
                )
        if len(buffers) > 1:
            _no("it has more than one buffer, and a .glb holds one")
        if not buffers:
            return b""
        length = self.count(buffers[0].get("byteLength"), "buffers[0].byteLength")
        if self.binary is None or length > len(self.binary):
            _no(f"buffers[0] holds {length} bytes, past the file's binary chunk")
        return self.binary[:length]

    def material(self, value: Mapping[str, Any], i: int) -> Material:
        name = value.get("name") if isinstance(value.get("name"), str) else None
        label = i
        pbr = value.get("pbrMetallicRoughness", {})
        if not isinstance(pbr, dict):
            _no(f"materials[{i}].pbrMetallicRoughness is not an object")
        color = (1.0, 1.0, 1.0, 1.0)
        if "baseColorFactor" in pbr:
            color = self.numbers(
                pbr["baseColorFactor"], 4, f"materials[{i}].baseColorFactor"
            )  # type: ignore[assignment]
            if not all(0 <= c <= 1 for c in color):
                _no(f"materials[{i}].baseColorFactor is not four numbers from 0 to 1")
        for member in (
            "metallicFactor",
            "roughnessFactor",
            "metallicRoughnessTexture",
            "baseColorTexture",
        ):
            if member in pbr:
                self.unused[(label, member)] = None
        emissive = value.get("emissiveFactor", [0, 0, 0])
        if not isinstance(emissive, list) or any(c != 0 for c in emissive):
            self.unused[(label, "emissiveFactor")] = None
        for member in ("emissiveTexture", "normalTexture", "occlusionTexture"):
            if member in value:
                self.unused[(label, member)] = None
        if value.get("alphaMode", "OPAQUE") != "OPAQUE":
            self.unused[(label, "alphaMode")] = None
        extensions = value.get("extensions", {})
        for extension in extensions if isinstance(extensions, dict) else ():
            self.unused[(label, f"extension {extension}")] = None
        return Material(name, color)

    def mesh(self, value: Mapping[str, Any], i: int, materials: int) -> Mesh:
        if "weights" in value:
            _no(f"meshes[{i}] has morph target weights, which the engine does not draw")
        primitives = self.array(value, "primitives", f"meshes[{i}]")
        name = value.get("name") if isinstance(value.get("name"), str) else None
        return Mesh(
            name,
            tuple(
                self.primitive(p, f"meshes[{i}].primitives[{j}]", materials)
                for j, p in enumerate(primitives)
            ),
        )

    def primitive(self, value: Any, at: str, materials: int) -> Primitive:
        if not isinstance(value, dict):
            _no(f"{at} is not an object")
        mode = value.get("mode", _TRIANGLES)
        if mode != _TRIANGLES:
            _no(
                f"{at} is drawn in mode {mode}, and the engine draws triangles"
                " (mode 4) alone"
            )
        if "targets" in value:
            _no(f"{at} has morph targets, which the engine does not draw")
        attributes = value.get("attributes")
        if not isinstance(attributes, dict) or "POSITION" not in attributes:
            _no(f"{at} has no POSITION attribute")
        material = None
        if "material" in value:
            material = self.index(value["material"], materials, f"{at}.material")
        positions = self.vec3(attributes["POSITION"], f"{at}.attributes.POSITION")
        normals = None
        if "NORMAL" in attributes:
            normals = self.vec3(attributes["NORMAL"], f"{at}.attributes.NORMAL")
            if len(normals) != len(positions):
                _no(f"{at} has {len(normals)} normals for {len(positions)} positions")
        for name in attributes:
            if isinstance(name, str) and name.startswith("COLOR_"):
                self.unused[(material, name)] = None
        if "indices" in value:
            indices = self.accessor(value["indices"], f"{at}.indices", "indices")
            indices = indices.reshape(-1)
            if len(indices) and int(indices.max()) >= len(positions):
                _no(
                    f"{at}.indices names vertex {int(indices.max())}, and the"
                    f" primitive has {len(positions)}"
                )
        else:
            indices = np.arange(len(positions), dtype=np.uint32)
        if len(indices) % 3:
            _no(f"{at} has {len(indices)} indices, which is not whole triangles")
        return Primitive(positions, indices.reshape(-1, 3), normals, material)

    def vec3(self, index: Any, at: str) -> np.ndarray:
        values = self.accessor(index, at, "vec3")
        if not np.isfinite(values).all():
            _no(f"{at} holds a number that is not finite")
        return values

    def layout(self, accessor: Mapping[str, Any], i: int) -> _Layout:
        """Where the accessor ``accessors[i]`` lies in the file's buffer,
        checked whether or not anything reads it: not sparse, with a buffer
        view, of a component and element type glTF has, and inside its
        buffer view and the buffer.
        """
        name = f"accessors[{i}]"
        if "sparse" in accessor:
            _no(f"{name} is sparse, which the engine does not read")
        if "bufferView" not in accessor:
            _no(f"{name} has no buffer view, so no data of its own")
        component = accessor.get("componentType")
        if (
            isinstance(component, bool)
            or not isinstance(component, int)
            or component not in _COMPONENTS
        ):
            _no(f"{name}.componentType is {component!r}, not a component type of glTF")
        kind = accessor.get("type")
        if not isinstance(kind, str) or kind not in _WIDTHS:
            _no(f"{name}.type is {kind!r}, not an element type of glTF")
        dtype = _COMPONENTS[component]
        count = self.count(accessor.get("count"), f"{name}.count")
        views = self.objects("bufferViews")
        view = views[
            self.index(accessor["bufferView"], len(views), f"{name}.bufferView")
        ]
        start = self.count(view.get("byteOffset", 0), f"{name}'s view byteOffset")
        length = self.count(view.get("byteLength"), f"{name}'s view byteLength")
        if view.get("buffer") != 0 or start + length > len(self.buffer):
            _no(f"{name}'s buffer view reaches past the file's buffer")
        element, end = _extent(dtype.itemsize, kind)
        stride = view.get("byteStride", element)
        if isinstance(stride, bool) or not isinstance(stride, int) or stride < element:
            _no(f"{name}'s buffer view has a byteStride shorter than its elements")
        offset = self.count(accessor.get("byteOffset", 0), f"{name}.byteOffset")
        if count and offset + stride * (count - 1) + end > length:
            _no(f"{name} reaches past its buffer view")
        return _Layout(
            component, kind, count, start + offset, stride, "byteStride" in view
        )

    def accessor(self, index: Any, at: str, use: str) -> np.ndarray:
        """The values of the accessor ``index``, read as ``use`` (``vec3``,
        three floats each; ``indices``, one unsigned integer each) takes.
        """
        i = self.index(index, len(self.layouts), at)
        layout = self.layouts[i]
        name = f"accessors[{i}]"
        if use == "vec3" and (layout.component, layout.kind) != (5126, "VEC3"):
            _no(f"{name}, read at {at}, is not of three floats each")
        if use == "indices":
            if layout.component not in _INDEX_TYPES or layout.kind != "SCALAR":
                _no(f"{name}, read at {at}, is not of unsigned integer indices")
            if layout.strided:
                _no(f"{name}'s buffer view has a byteStride, which indices never have")
        dtype, width = _COMPONENTS[layout.component], _WIDTHS[layout.kind]
        if not layout.count:
            return np.zeros((0, width), dtype=dtype)
        values = np.ndarray(
            shape=(layout.count, width),
            dtype=dtype,
            buffer=self.buffer,
            offset=layout.offset,
            strides=(layout.stride, dtype.itemsize),
        )
        return np.array(values)

    def skin(self, value: Mapping[str, Any], i: int) -> list[Any]:
        return self.array(value, "joints", f"skins[{i}]")

    def node(self, value: Mapping[str, Any], i: int, meshes: int, skins: int) -> Node:
        at = f"nodes[{i}]"
        mesh = (
            None
            if "mesh" not in value
            else self.index(value["mesh"], meshes, f"{at}.mesh")
        )
        skin = (
            None
            if "skin" not in value
            else self.index(value["skin"], skins, f"{at}.skin")
        )
        if "weights" in value:
            _no(f"{at} has morph target weights, which the engine does not draw")
        children = tuple(self.array(value, "children", at))
        name = value.get("name") if isinstance(value.get("name"), str) else None
        return Node(name, mesh, children, self.matrix(value, at), skin)

    def matrix(self, value: Mapping[str, Any], at: str) -> tuple[float, ...]:
        trs = [m for m in ("translation", "rotation", "scale") if m in value]
        if "matrix" in value:
            if trs:
                _no(f"{at} gives both a matrix and {', '.join(trs)}")
            matrix = np.array(self.numbers(value["matrix"], 16, f"{at}.matrix"))
            matrix = matrix.reshape(4, 4).T
            if not np.array_equal(matrix[3], [0.0, 0.0, 0.0, 1.0]):
                _no(f"{at}.matrix is not affine (its last row is not 0, 0, 0, 1)")
        else:
            matrix = np.eye(4)
            if "scale" in value:
                matrix[:3, :3] = np.diag(self.numbers(value["scale"], 3, f"{at}.scale"))
            if "rotation" in value:
                matrix = (
                    _rotation(self.numbers(value["rotation"], 4, f"{at}.rotation"), at)
                    @ matrix
                )
            if "translation" in value:
                matrix[:3, 3] = self.numbers(
                    value["translation"], 3, f"{at}.translation"
                )
        if not np.isfinite(matrix).all():
            _no(f"{at}'s transform holds a number that is not finite")
        singular = np.linalg.svd(matrix[:3, :3], compute_uv=False)
        if not singular[0] > 0 or singular[-1] <= _SINGULAR * singular[0]:
            _no(f"{at}'s transform cannot be inverted (it flattens space)")
        return tuple(float(v) for v in matrix.T.reshape(-1))

    def roots(self, nodes: tuple[Node, ...]) -> tuple[int, ...]:
        parents: dict[int, int] = {}
        for i, node in enumerate(nodes):
            for child in node.children:
                self.index(child, len(nodes), f"nodes[{i}].children")
                if child in parents or child == i:
                    _no(f"node {child} has two parents: the node tree is not a tree")
                parents[child] = i
        for i in range(len(nodes)):
            seen = {i}
            at = i
            while at in parents:
                at = parents[at]
                if at in seen:
                    _no("the node tree has a loop: it is not a tree")
                seen.add(at)
        scenes = self.objects("scenes")
        if not scenes:
            return tuple(i for i in range(len(nodes)) if i not in parents)
        chosen = self.index(self.document.get("scene", 0), len(scenes), "scene")
        roots = tuple(
            self.index(n, len(nodes), f"scenes[{chosen}].nodes")
            for n in self.array(scenes[chosen], "nodes", f"scenes[{chosen}]")
        )
        for root in roots:
            if root in parents:
                _no(f"scenes[{chosen}] names node {root}, which is not a root")
        return roots

    def animated(self, nodes: int) -> tuple[int, ...]:
        found: dict[int, None] = {}
        for i, animation in enumerate(self.objects("animations")):
            for j, channel in enumerate(
                self.array(animation, "channels", f"animations[{i}]")
            ):
                target = channel.get("target") if isinstance(channel, dict) else None
                if isinstance(target, dict) and "node" in target:
                    at = f"animations[{i}].channels[{j}].target.node"
                    found[self.index(target["node"], nodes, at)] = None
        return tuple(sorted(found))


def _rotation(quaternion: tuple[float, ...], at: str) -> np.ndarray:
    """The rotation of the quaternion ``x, y, z, w``, made unit."""
    x, y, z, w = quaternion
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if not norm > 0:
        _no(f"{at}.rotation is zero, which is no rotation")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    matrix = np.eye(4)
    matrix[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    return matrix


# Parts


def part_nodes(
    scene: GltfScene, parts: Mapping[str, int]
) -> dict[str, tuple[int, ...]]:
    """The nodes whose meshes make each part of ``parts`` (a part's name and
    the node it is): its own node and its descendants that are not parts
    themselves, nor below one. A part whose node is not in the file's
    default scene has none.
    """
    named = set(parts.values())
    model = set(scene.in_model())
    found: dict[str, tuple[int, ...]] = {}
    for name, node in parts.items():
        if node not in model:
            found[name] = ()
            continue
        members: list[int] = []
        stack = [node]
        while stack:
            index = stack.pop()
            members.append(index)
            stack.extend(
                child
                for child in reversed(scene.nodes[index].children)
                if child not in named
            )
        found[name] = tuple(members)
    return found


def part_problems(scene: GltfScene, parts: Mapping[str, int]) -> list[str]:
    """What makes ``scene`` unreadable as a model with ``parts`` (a part's
    name and the node it is), each a reason: those of :func:`moved_parts`,
    then those of :func:`empty_parts`.
    """
    return moved_parts(scene, parts) + empty_parts(scene, parts)


def empty_parts(scene: GltfScene, parts: Mapping[str, int]) -> list[str]:
    """Each part of ``parts`` with no geometry under it, with why: its node
    is not in the file, is not in the file's default scene, or has no
    triangle under it (:func:`part_nodes`).
    """
    problems: list[str] = []
    members = part_nodes(scene, parts)
    for name, node in parts.items():
        if not 0 <= node < len(scene.nodes):
            problems.append(
                f"the part {name} is the node {node}, and the file has"
                f" {len(scene.nodes)} nodes: a named part with no geometry under it"
            )
        elif not sum(
            len(p.triangles) for _, p in part_primitives(scene, members[name])
        ):
            problems.append(
                f"the part {name} is the node {node}, which has no triangle under"
                " it in the file's scene: a named part with no geometry under it"
            )
    return problems


def moved_parts(scene: GltfScene, parts: Mapping[str, int]) -> list[str]:
    """Each part of ``parts`` that a skin or an animation touches, with
    why: a skin bound to a mesh of the part, or an animation that moves the
    part's node, one of its nodes, or an ancestor of it.
    """
    problems: list[str] = []
    members = part_nodes(scene, parts)
    parents = scene.parents()
    for name, node in parts.items():
        skinned = [i for i in members[name] if scene.nodes[i].skin is not None]
        if skinned:
            problems.append(
                f"the part {name} holds a skinned mesh (node {skinned[0]}), whose"
                " skeleton the engine does not draw"
            )
        ancestors = []
        at = node
        while at in parents:
            at = parents[at]
            ancestors.append(at)
        moved = sorted(set(scene.animated) & {*members[name], *ancestors})
        if moved:
            problems.append(
                f"an animation moves the node {moved[0]}, which carries the part"
                f" {name}; the engine does not play a model's own animation"
            )
    return problems


def part_primitives(
    scene: GltfScene, members: Sequence[int]
) -> list[tuple[int, Primitive]]:
    """Every primitive of the nodes ``members``, with its node."""
    return [(index, p) for index in members for p in scene._primitives(index)]


def part_geometry(
    scene: GltfScene, members: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    """The corners and triangles of every primitive of the nodes
    ``members`` (a part's, :func:`part_nodes`), in the file's coordinates.
    """
    corners: list[np.ndarray] = [np.zeros((0, 3))]
    triangles: list[np.ndarray] = [np.zeros((0, 3), dtype=np.int64)]
    count = 0
    for index, primitive in part_primitives(scene, members):
        corners.append(_moved(scene.world(index), primitive.positions))
        triangles.append(primitive.triangles.astype(np.int64) + count)
        count += len(primitive.positions)
    return np.concatenate(corners), np.concatenate(triangles)


def distance_to_triangles(
    point: Sequence[float], corners: np.ndarray, triangles: np.ndarray
) -> float:
    """How far ``point`` is from the nearest of ``triangles`` (``m`` by 3
    indices into ``corners``); infinite where there are none.
    """
    if not len(triangles):
        return math.inf
    p = np.asarray(point, dtype=np.float64)
    a, b, c = (corners[triangles[:, k]] for k in range(3))
    best = np.full(len(triangles), np.inf)
    for start, end in ((a, b), (b, c), (c, a)):
        edge = end - start
        span = np.einsum("ij,ij->i", edge, edge)
        along = np.einsum("ij,ij->i", p - start, edge)
        t = np.clip(
            np.divide(along, span, out=np.zeros_like(along), where=span > 0), 0, 1
        )
        nearest = start + t[:, None] * edge
        best = np.minimum(best, np.linalg.norm(p - nearest, axis=1))
    normal = np.cross(b - a, c - a)
    area = np.linalg.norm(normal, axis=1)
    flat = area > 0
    if flat.any():
        unit = normal[flat] / area[flat, None]
        height = np.einsum("ij,ij->i", p - a[flat], unit)
        foot = p - height[:, None] * unit
        inside = np.ones(int(flat.sum()), dtype=bool)
        for start, end in ((a, b), (b, c), (c, a)):
            side = np.cross(end[flat] - start[flat], foot - start[flat])
            inside &= np.einsum("ij,ij->i", side, unit) >= 0
        plane = np.where(inside, np.abs(height), np.inf)
        best[flat] = np.minimum(best[flat], plane)
    return float(best.min())


# Writing


def write_glb(scene: GltfScene) -> bytes:
    """``scene`` as a ``.glb`` of the subset read (see the module)."""
    return pack_glb(*scene_document(scene))


def scene_document(scene: GltfScene) -> tuple[dict[str, Any], bytes]:
    """The glTF document of ``scene`` and its binary chunk: positions and
    normals as floats, triangles as unsigned ints, each array in a buffer
    view of its own, in the order of the meshes and their primitives.
    """
    binary = bytearray()
    views: list[dict[str, Any]] = []
    accessors: list[dict[str, Any]] = []

    def put(values: np.ndarray, component: int, kind: str, target: int) -> int:
        data = values.astype(_COMPONENTS[component]).tobytes()
        views.append(
            {
                "buffer": 0,
                "byteOffset": len(binary),
                "byteLength": len(data),
                "target": target,
            }
        )
        binary.extend(data)
        binary.extend(b"\0" * (-len(binary) % 4))
        accessor: dict[str, Any] = {
            "bufferView": len(views) - 1,
            "componentType": component,
            "count": len(values),
            "type": kind,
        }
        if kind == "VEC3" and len(values):
            accessor["min"] = [float(v) for v in values.min(axis=0).astype(np.float32)]
            accessor["max"] = [float(v) for v in values.max(axis=0).astype(np.float32)]
        accessors.append(accessor)
        return len(accessors) - 1

    meshes = []
    for mesh in scene.meshes:
        primitives = []
        for primitive in mesh.primitives:
            attributes = {"POSITION": put(primitive.positions, 5126, "VEC3", 34962)}
            if primitive.normals is not None:
                attributes["NORMAL"] = put(primitive.normals, 5126, "VEC3", 34962)
            written: dict[str, Any] = {
                "attributes": attributes,
                "indices": put(primitive.triangles.reshape(-1), 5125, "SCALAR", 34963),
            }
            if primitive.material is not None:
                written["material"] = primitive.material
            primitives.append(written)
        meshes.append(_named({"primitives": primitives}, mesh.name))
    nodes = []
    for node in scene.nodes:
        written = _named({}, node.name)
        if node.mesh is not None:
            written["mesh"] = node.mesh
        if node.children:
            written["children"] = list(node.children)
        if node.matrix != _IDENTITY:
            written["matrix"] = list(node.matrix)
        nodes.append(written)
    materials = [
        _named(
            {"pbrMetallicRoughness": {"baseColorFactor": list(m.base_color)}},
            m.name,
        )
        for m in scene.materials
    ]
    document: dict[str, Any] = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": list(scene.roots)} if scene.roots else {}],
    }
    arrays = {
        "nodes": nodes,
        "meshes": meshes,
        "materials": materials,
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(binary)}] if binary else [],
    }
    # glTF's arrays, where present, hold one item or more.
    document.update({key: items for key, items in arrays.items() if items})
    return document, bytes(binary)


def _named(written: dict[str, Any], name: str | None) -> dict[str, Any]:
    if name is not None:
        written["name"] = name
    return written


def pack_glb(document: Mapping[str, Any], binary: bytes = b"") -> bytes:
    """The ``.glb`` of the JSON ``document`` and the binary chunk
    ``binary`` (left out when empty): the JSON with sorted keys and no
    insignificant white space, padded with spaces, the binary with zeros,
    each to a multiple of 4 bytes.
    """
    text = json.dumps(
        document,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    text += b" " * (-len(text) % 4)
    chunks = _CHUNK.pack(len(text), _JSON) + text
    if binary:
        padded = bytes(binary) + b"\0" * (-len(binary) % 4)
        chunks += _CHUNK.pack(len(padded), _BIN) + padded
    return _HEADER.pack(_MAGIC, 2, _HEADER.size + len(chunks)) + chunks
