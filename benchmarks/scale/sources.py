"""The scale scenes as scene sources both engines run (stub)."""

from __future__ import annotations

PHI = 1.05
SPHERE_RADIUS = 0.06


class Source:
    pass


def orbit_theta(frame):
    raise NotImplementedError


def sphere_placements(n, frame, scale=0.06):
    raise NotImplementedError


def build(lib, name, n):
    raise NotImplementedError
