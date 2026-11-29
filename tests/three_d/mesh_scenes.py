"""Scenes holding a mesh, for the refusals of a frame no drawer of it draws."""

from __future__ import annotations

import numpy as np

from arachne import *
from arachne.mobject.three_d._mesh import Mesh

#: A tetrahedron: four vertices, four triangles facing outwards.
CORNERS = np.array([[1.0, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]])
FACES = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])


def tetrahedron() -> Mesh:
    return Mesh(CORNERS, FACES)


class Holding(ThreeDScene):
    """A mesh among a curve and a square, under the engine's 3D camera."""

    def construct(self):
        self.set_camera_orientation(phi=60 * DEGREES, theta=30 * DEGREES)
        mesh = Mesh(CORNERS, FACES)  # @mesh
        self.add(Square(), mesh, Circle())
        self.wait(0.25)


class HoldingInAGroup(Scene):
    """A mesh inside a group, in a 2D scene."""

    def construct(self):
        self.add(Group(Square(), Mesh(CORNERS, FACES).scale(0.5)))
        self.wait(0.25)
