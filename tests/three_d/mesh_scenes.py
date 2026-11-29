"""Scenes holding a mesh, for the refusals of a frame no drawer of it draws."""

from __future__ import annotations

import numpy as np

from arachne import *
from arachne.mobject.three_d._mesh import Mesh
from arachne.mobject.three_d.meshers import marching_cubes

#: A tetrahedron: four vertices, four triangles facing outwards.
CORNERS = np.array([[1.0, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]])
FACES = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])


#: Samples no level of 1 crosses: a mesh of them has no vertex at all.
NO_CROSSING = np.zeros((3, 3, 3))


def tetrahedron() -> Mesh:
    return Mesh(CORNERS, FACES)


def crossing_nothing() -> tuple[np.ndarray, np.ndarray]:
    """The vertices and triangles of a level no sample crosses: none."""
    return marching_cubes(NO_CROSSING, 1.0, origin=ORIGIN, spacing=1.0)


def no_crossing() -> Mesh:
    return Mesh(*crossing_nothing())


class Holding(ThreeDScene):
    """A mesh among a curve and a square, under the engine's 3D camera."""

    def construct(self):
        self.set_camera_orientation(phi=60 * DEGREES, theta=30 * DEGREES)
        mesh = Mesh(CORNERS, FACES)  # @mesh
        self.add(Square(), mesh, Circle())
        self.wait(0.25)


class HoldingNothing(ThreeDScene):
    """A mesh of no vertex (a level that crosses nothing), held as above."""

    def construct(self):
        self.set_camera_orientation(phi=60 * DEGREES, theta=30 * DEGREES)
        mesh = Mesh(*crossing_nothing())  # @empty
        self.add(Square(), mesh, Circle())
        self.wait(0.25)


class HoldingInAGroup(Scene):
    """A mesh inside a group, in a 2D scene."""

    def construct(self):
        self.add(Group(Square(), Mesh(CORNERS, FACES).scale(0.5)))
        self.wait(0.25)


class HoldingNothingInAGroup(Scene):
    """A mesh of no vertex inside a group, in a 2D scene."""

    def construct(self):
        self.add(Group(Square(), no_crossing()))
        self.wait(0.25)


class AfterAPlay(ThreeDScene):
    """An ordinary play drawn first, then a mesh held: the refusal comes
    after a play whose segment a render would keep.
    """

    def construct(self):
        self.play(FadeIn(Square()), run_time=0.2)
        self.add(Mesh(CORNERS, FACES))  # @after
        self.wait(0.2)
