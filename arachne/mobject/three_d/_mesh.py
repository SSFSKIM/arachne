"""A mesh: one object of triangles over shared vertices.

A surface of tens of thousands of triangles is one :class:`Mesh`, not one
mobject a face: its points are its vertices, so every transformation moves
it and its box is theirs, and a rigid move (``shift``, ``scale``,
``rotate``) composes a placement of its vertices as made, at any count, so
the shape a frame uploads stays the same and only its placement changes.
Its triangles are a read-only array of indices that never changes.

Only the core draws a mesh. This module is private, and the class is
exported under no name, until the Frame IR's writer places one: until then
every capture of a frame holding a mesh is refused by the camera, with
``render.core_only``, whatever path the frame takes.
"""

from __future__ import annotations

__all__ = ["Mesh", "core_only"]

import hashlib
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from ...utils.bezier import interpolate
from ...utils.color import BLUE_D, ManimColor, ParsableManimColor, interpolate_color
from ..mobject import Mobject, morph_refusal
from ..values import FrozenArray, FrozenPoints, freeze

if TYPE_CHECKING:
    from typing import Self


class FrozenTriangles(FrozenArray):
    value_name = "A mesh's triangles array"
    replacement = "a mesh's triangles never change: make a new Mesh"


class FrozenNormals(FrozenArray):
    value_name = "A mesh's normals array"
    replacement = "make a new Mesh with the normals it is to have"


class FrozenVertexColors(FrozenArray):
    value_name = "A mesh's vertex colours array"
    replacement = "make a new Mesh with the vertex colours it is to have"


def _array(value: Any, name: str, columns: int, rows: int | None = None) -> np.ndarray:
    array = np.array(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != columns:
        raise ValueError(f"{name} must be of shape (n, {columns}), not {array.shape}")
    if rows is not None and len(array) != rows:
        raise ValueError(
            f"{name} must have one row per vertex ({rows}), not {len(array)}"
        )
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _triangles(value: Any, count: int) -> np.ndarray:
    given = np.asarray(value)
    if given.ndim != 2 or given.shape[1] != 3:
        raise ValueError(f"triangles must be of shape (t, 3), not {given.shape}")
    whole = given.dtype.kind in "iu" or (
        given.dtype.kind == "f" and bool((given == np.round(given)).all())
    )
    if not whole:
        raise ValueError("triangles must be whole vertex indices")
    if len(given) and (given.min() < 0 or given.max() >= count):
        raise ValueError(
            f"triangles must index vertices 0 to {count - 1}: one names"
            f" vertex {int(given.min() if given.min() < 0 else given.max())}"
        )
    return given.astype(np.uint32)


def _opacity(value: float) -> float:
    opacity = float(value)
    if not 0.0 <= opacity <= 1.0:
        raise ValueError(f"opacity must be from 0 to 1, not {value}")
    return opacity


def core_only(mobject: Mobject) -> bool:
    """Whether ``mobject`` is an object only the core draws (a mesh, with
    points or without): the one test the camera and the flattening of a
    frame's families ask.
    """
    return isinstance(mobject, Mesh)


class Mesh(Mobject):
    """One object of triangles: ``vertices``, shape ``(v, 3)``, and
    ``triangles``, shape ``(t, 3)``, indices of the vertices each triangle
    has, in the order whose right-hand normal faces out.

    Its style is ``color`` and ``opacity``, or a colour per vertex
    (``vertex_colors``, shape ``(v, 4)``, each ``(r, g, b, a)`` from 0 to
    1), and whether the light shades it (``shade_in_3d``). It has no
    stroke. Its normals are derived from its triangles unless ``normals``
    (shape ``(v, 3)``) gives them: given normals belong to the vertices as
    given, follow every rigid move of them, and give way to derived ones
    once the points change in any other way.
    """

    #: The words a refused morph uses of the kind of object this is.
    _morph_rule: ClassVar[str] = "a mesh morphs only into a mesh of its own triangles"

    def __init__(
        self,
        vertices: Any,
        triangles: Any,
        *,
        color: ParsableManimColor = BLUE_D,
        opacity: float = 1.0,
        shade_in_3d: bool = True,
        vertex_colors: Any = None,
        normals: Any = None,
        **kwargs: Any,
    ) -> None:
        points = _array(vertices, "vertices", 3)
        count = len(points)
        self._triangles = freeze(_triangles(triangles, count), FrozenTriangles)
        self._opacity = _opacity(opacity)
        self.shade_in_3d = bool(shade_in_3d)
        self._vertex_colors: FrozenVertexColors | None = None
        if vertex_colors is not None:
            colors = _array(vertex_colors, "vertex_colors", 4, count)
            if colors.min() < 0 or colors.max() > 1:
                raise ValueError("vertex_colors must be from 0 to 1")
            self._vertex_colors = freeze(colors, FrozenVertexColors)
        given = None if normals is None else _array(normals, "normals", 3, count)
        super().__init__(color=color, **kwargs)
        self.points = points
        #: The given normals, and the vertices they belong to: the points'
        #: shape when they were given (:meth:`_shape_normals`).
        self._normals: FrozenNormals | None = None
        self._normals_shape: FrozenPoints | None = None
        if given is not None:
            self._normals = freeze(given, FrozenNormals)
            self._normals_shape = self._shape()[0]

    @property
    def triangles(self) -> FrozenTriangles:
        """The triangles, ``(t, 3)`` indices of the vertices, read-only."""
        return self._triangles

    @property
    def opacity(self) -> float:
        """How opaque the mesh is, from 0 to 1."""
        return self._opacity

    @property
    def vertex_colors(self) -> FrozenVertexColors | None:
        """The colour of each vertex, ``(v, 4)``, or ``None`` for one colour."""
        return self._vertex_colors

    def set_opacity(self, opacity: float, family: bool = True) -> Self:
        """Set :attr:`opacity`, of the family's meshes too unless ``family``
        is false.
        """
        self._opacity = _opacity(opacity)
        if family:
            for mob in self.submobjects:
                setter = getattr(mob, "set_opacity", None)
                if setter is not None:
                    setter(opacity)
        return self

    def fade(self, darkness: float = 0.5, family: bool = True) -> Self:
        self._opacity = _opacity(self._opacity * (1.0 - darkness))
        super().fade(darkness, family)
        return self

    def interpolate_color(
        self, mobject1: Mobject, mobject2: Mobject, alpha: float
    ) -> Self:
        """The style between ``mobject1``'s and ``mobject2``'s, meshes of this
        mesh's triangles.
        """
        start, end = self._same_triangles(mobject1), self._same_triangles(mobject2)
        self.color = interpolate_color(start.color, end.color, alpha)
        self._opacity = float(interpolate(start._opacity, end._opacity, alpha))
        if start._vertex_colors is None and end._vertex_colors is None:
            self._vertex_colors = None
        else:
            rgbas = interpolate(start._rgbas(), end._rgbas(), alpha)
            self._vertex_colors = freeze(np.clip(rgbas, 0, 1), FrozenVertexColors)
        return self

    def _rgbas(self) -> np.ndarray:
        """Each vertex's colour, its own or the mesh's."""
        if self._vertex_colors is not None:
            return np.asarray(self._vertex_colors)
        return np.tile(ManimColor(self.color).to_rgba(), (self._point_count(), 1))

    def _same_triangles(self, other: Mobject) -> Mesh:
        """``other``, a mesh of this mesh's triangles; anything else is
        refused as alignment refuses it.
        """
        if isinstance(other, Mesh) and other._morph_key() == self._morph_key():
            return other
        raise morph_refusal(self, other)

    def _morph_key(self) -> str:
        """Its triangles and its number of vertices: a mesh aligns, and so is
        transformed, only with a mesh of the same.
        """
        digest = hashlib.blake2b(digest_size=16)
        digest.update(self._point_count().to_bytes(8, "big"))
        digest.update(np.ascontiguousarray(self._triangles).tobytes())
        return f"mesh {digest.hexdigest()}"

    def align_points_with_larger(self, larger_mobject: Mobject) -> Self:
        # Meshes that align have as many vertices (_morph_key).
        raise morph_refusal(self, larger_mobject)

    def apply_matrix(
        self,
        matrix: Any,
        *,
        about_point: Any = None,
        about_edge: Any = None,
    ) -> Self:
        """As :meth:`Mobject.apply_matrix`, but placed: the matrix is a
        linear map, so it composes the placement of the vertices as made
        (their shape, and any normals given with them, are kept).
        """
        if about_point is None and about_edge is None:
            about_point = np.zeros(self.dim)
        full = np.identity(self.dim)
        given = np.array(matrix, dtype=np.float64)
        full[: given.shape[0], : given.shape[1]] = given
        linear = np.array(full.T)
        linear.flags.writeable = False
        self._map_about_point(
            lambda points: np.dot(points, full.T), linear, about_point, about_edge
        )
        return self

    def _placeable(self) -> bool:
        # Placed at any count: the shape a frame uploads stays the same.
        return self._places_points and self._point_count() > 0

    def _shape(self) -> tuple[FrozenPoints, np.ndarray]:
        """The vertices as a shape and a placement of it: ``(shape, affine)``,
        the points being ``shape @ affine[:, :3].T + affine[:, 3]``.
        """
        placement = self._current_placement()
        affine = np.zeros((3, 4))
        if placement is None:
            affine[:, :3] = np.eye(3)
            return self._points, affine
        linear = placement.linear
        if linear is None:
            affine[:, :3] = np.eye(3)
        elif linear.ndim == 1:
            affine[:, :3] = np.diag(linear)
        else:
            affine[:, :3] = linear.T
        affine[:, 3] = placement.offset
        return placement.shape, affine

    def _shape_normals(self) -> FrozenNormals | None:
        """The given normals, of the vertices of :meth:`_shape`'s shape, while
        that shape is the one they were given with; ``None`` once the points
        changed other than by a rigid move, or when none were given.
        """
        given, owner = self._normals, self._normals_shape
        if given is None or owner is None:
            return None
        shape = self._shape()[0]
        if shape is owner or (
            shape.shape == owner.shape and np.array_equal(shape, owner)
        ):
            return given
        return None
