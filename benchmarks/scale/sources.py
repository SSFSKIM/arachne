"""The scale scenes as scene sources both engines run.

``lib`` is the engine's module: ``arachne``, or ``manim`` (CE 0.20.1) in its
own environment. Every call made here is the same in both APIs, so one
source is the same scene on both. NumPy is the only other import.

- ``arrows``: an ``ArrowVectorField`` of about ``n`` arrows, a 3D camera
  turning about it (:func:`orbit_theta`).
- ``arrows_flat``: the same field under a still 2D camera: a stationary field,
  the same every frame. After the first frame its timing is a stationary
  field's frame on a warm stream, and says nothing of arrows that move under
  a flat camera.
- ``points``: a ``PMobject`` of ``n`` points under the turning camera.
- ``spheres``: ``n`` ``Sphere`` surfaces of the prototype's resolution (8
  bands pole to pole by 16 around), filled and never stroked, as the core
  draws a mesh's instances, each moved along its orbit every frame
  (:func:`sphere_placements`) under a still 3D camera: CE's side of the
  sphere row. Arachne's side is the authored ``instances`` record
  (``scenes.SphereRecord``), since no scene source reaches the instanced path.

A source's :meth:`Source.set_state` brings it to a frame id's state directly,
whatever state it held before. The pixel size is the caller's to set
(``lib.tempconfig``) before :func:`build`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: The turning camera's polar angle, its azimuth at frame 0 and its turn a frame.
PHI = 1.05
THETA0 = -np.pi / 2
TURN = 0.01
#: The sphere field's still camera.
SPHERE_VIEW = {"phi": 1.05, "theta": -1.2}
#: A sphere's radius, the placements' uniform scale of the unit sphere.
SPHERE_RADIUS = 0.06
#: CE's ``(u, v)`` resolution of a ``Sphere``: 16 around by 8 pole to pole.
SPHERE_RESOLUTION = (16, 8)
#: The spheres' fills, by index modulo three.
PALETTE = ((0.36, 0.58, 0.92), (0.95, 0.55, 0.25), (0.45, 0.8, 0.5))


def orbit_theta(frame: int) -> float:
    """The turning camera's azimuth at ``frame``."""
    return THETA0 + TURN * frame


def _orbits(n: int, seed: int = 7) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    radius = 0.6 + 3.2 * np.sqrt(rng.random(n))
    angle = rng.random(n) * 2.0 * np.pi
    height = rng.normal(0.0, 0.25, n)
    speed = 0.35 / np.sqrt(radius)
    return radius, angle, height, speed


def sphere_placements(n: int, frame: int, scale: float = SPHERE_RADIUS) -> np.ndarray:
    """Each sphere's placement at ``frame`` (15 per second of orbit)."""
    radius, angle, height, speed = _orbits(n)
    turned = angle + speed * frame / 15.0
    placements = np.zeros((n, 3, 4))
    placements[:, 0, 0] = placements[:, 1, 1] = placements[:, 2, 2] = scale
    placements[:, 0, 3] = radius * np.cos(turned)
    placements[:, 1, 3] = radius * np.sin(turned)
    placements[:, 2, 3] = height
    return placements


def _hex(rgb: tuple[float, ...]) -> str:
    return "#" + "".join(f"{round(255 * c):02X}" for c in rgb)


@dataclass
class Source:
    """A scene: its camera, the mobjects it captures and how many marks."""

    name: str
    count: int
    camera: Any
    mobjects: list[Any]
    #: Whether the camera turns with the frame id.
    turns: bool
    _move: Callable[[int], None] | None = field(default=None, repr=False)

    def set_state(self, frame: int) -> None:
        """Bring the scene to ``frame``'s state, without the frames before."""
        if self.turns:
            self.camera.set_theta(orbit_theta(frame))
        if self._move is not None:
            self._move(frame)


def arrow_field(lib: Any, n: int) -> Any:
    """The arrow field, ``round(sqrt(n))`` arrows a side."""
    side = max(2, round(np.sqrt(n)))
    return lib.ArrowVectorField(
        lambda p: np.array([np.sin(p[1]) + 0.3, np.cos(p[0]), 0.0]) * 0.5,
        x_range=[-6.5, 6.5, 13.0 / (side - 1)],
        y_range=[-3.6, 3.6, 7.2 / (side - 1)],
    )


def point_cloud(lib: Any, n: int) -> Any:
    """``n`` points, coloured by where they sit."""
    rng = np.random.default_rng(11)
    cloud = lib.PMobject(stroke_width=2)
    at = rng.normal(0.0, 1.0, (n, 3)) * np.array([2.2, 1.4, 0.8])
    rgbas = np.ones((n, 4))
    rgbas[:, :3] = 0.5 + 0.5 * np.tanh(at / 2.0)
    cloud.add_points(at, rgbas=rgbas)
    return cloud


def _sphere_field(lib: Any, n: int) -> Source:
    at = sphere_placements(n, 0)[:, :, 3]
    spheres = []
    for i in range(n):
        colour = _hex(PALETTE[i % len(PALETTE)])
        spheres.append(
            lib.Sphere(
                center=at[i],
                radius=SPHERE_RADIUS,
                resolution=SPHERE_RESOLUTION,
                checkerboard_colors=False,
                fill_color=colour,
                stroke_width=0,
            )
        )
    held = {"at": at}

    def move(frame: int) -> None:
        to = sphere_placements(n, frame)[:, :, 3]
        for sphere, step in zip(spheres, to - held["at"], strict=True):
            sphere.shift(step)
        held["at"] = to

    camera = lib.ThreeDCamera(**SPHERE_VIEW)
    return Source("spheres", n, camera, spheres, turns=False, _move=move)


def build(lib: Any, name: str, n: int) -> Source:
    """The scene ``name`` of about ``n`` marks, at frame 0, in ``lib``."""
    if name == "spheres":
        return _sphere_field(lib, n)
    if name in ("arrows", "arrows_flat"):
        mobject = arrow_field(lib, n)
        count = len(mobject.submobjects)
    elif name == "points":
        mobject = point_cloud(lib, n)
        count = n
    else:
        raise ValueError(f"no scale scene {name!r}")
    if name == "arrows_flat":
        return Source(name, count, lib.Camera(), [mobject], turns=False)
    camera = lib.ThreeDCamera(phi=PHI, theta=orbit_theta(0))
    return Source(name, count, camera, [mobject], turns=True)
