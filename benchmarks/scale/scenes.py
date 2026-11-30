"""The scale scenes: one shape at many placements, each a stream of frames
the core draws.

Each scene is the XF of its frames, built before anything is timed: a list of
encoded deltas, the first setting the scene up and each later one moving it.

- ``spheres``: shaded spheres orbiting a centre, engine-authored XF: one
  sphere mesh at ``n`` placements in one ``instances`` record, each frame
  moving every sphere along its orbit (:class:`SphereRecord`).
- ``arrows``: an :class:`~arachne.ArrowVectorField` of ``n`` arrows, extracted
  as the core path extracts a scene (its arrows factored and batched,
  :mod:`arachne.frame_ir.instancing`; its geometry snapped,
  :mod:`arachne.frame_ir.canonical`), the 3D camera turning about it.
- ``points``: a :class:`~arachne.PMobject` of ``n`` points, one ``points``
  record, extracted the same way, the camera turning about it.

The arrows, points and placements are :mod:`sources`', the scenes CE runs
too. Only the arrows and points scenes need Arachne's extraction; every scene
needs ``arachne_core`` to encode its frames, except where ``encode`` is
False (a smoke run without the core: the arrows and points scenes are then
the batched deltas themselves, the spheres scene its placements).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

import numpy as np
from sources import (
    PALETTE,
    PHI,
    SPHERE_VIEW,
    arrow_field,
    orbit_theta,
    point_cloud,
    sphere_placements,
)

#: The frame's extent in scene units (CE's default at 16:9).
FRAME = {"frame_width": 14.222222222222221, "frame_height": 8.0}

#: The light models a scene can be drawn under, as the view names them.
LIGHTS: dict[str, Any] = {"ce": "ce", "soft": (1, [0.35, 0.4])}


@dataclass
class Built:
    """A scene's frames and what they hold."""

    name: str
    count: int
    frames: list[Any] = field(default_factory=list)
    #: Records and ``instances`` records the first frame sets.
    records: int = 0
    instances: int = 0
    #: Leaves whose shape was factored (arrows).
    factored: int = 0


def _sphere(lat: int = 8, lon: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A unit UV sphere: positions, triangles, normals."""
    polar = np.linspace(0.0, np.pi, lat + 1)
    azimuth = np.linspace(0.0, 2.0 * np.pi, lon + 1)[:-1]
    p, a = np.meshgrid(polar, azimuth, indexing="ij")
    positions = np.stack(
        [np.sin(p) * np.cos(a), np.sin(p) * np.sin(a), np.cos(p)], axis=-1
    ).reshape(-1, 3)
    triangles = []
    for i in range(lat):
        for j in range(lon):
            a0, a1 = i * lon + j, i * lon + (j + 1) % lon
            b0, b1 = a0 + lon, a1 + lon
            if i > 0:
                triangles.append((a0, b0, a1))
            if i < lat - 1:
                triangles.append((a1, b0, b1))
    return positions, np.array(triangles, dtype=np.uint32), positions.copy()


class SphereRecord:
    """The sphere field as the core is handed it: one sphere mesh at ``n``
    placements in one ``instances`` record. :meth:`delta` is a frame id's
    delta, made from :func:`~sources.sphere_placements` alone: the first one
    made also states the view and uploads the mesh and the fills.
    """

    def __init__(self, n: int, *, size: tuple[int, int], light: str) -> None:
        self.n = n
        self.size = size
        self.light = light
        self.mesh: Any = None
        self.fill: Any = None
        self.made = 0

    def delta(self, frame: int) -> Any:
        """Frame id ``frame``'s delta, a ``FrameDelta``."""
        import arachne_core as ac

        n = self.n
        delta = ac.FrameDelta(t=(frame, 15), seq=self.made)
        first = self.made == 0
        if first:
            delta.set_view(
                pixel_width=self.size[0],
                pixel_height=self.size[1],
                camera="three_d",
                phi=SPHERE_VIEW["phi"],
                theta=SPHERE_VIEW["theta"],
                zoom=1.0,
                background=(0.0, 0.0, 0.0, 1.0),
                light_model=LIGHTS[self.light],
                **FRAME,
            )
            positions, triangles, normals = _sphere()
            self.mesh = delta.upload_mesh(positions, triangles, normals=normals)
            palette = np.array([[*rgb, 1.0] for rgb in PALETTE])
            self.fill = delta.upload_paint(palette[np.arange(n) % len(palette)])
        delta.set_record(
            "instances",
            1,
            1,
            shape=self.mesh,
            placements=sphere_placements(n, frame),
            instance_fill=self.fill,
            instance_stroke=self.fill,
            objects=np.arange(1, n + 1, dtype=np.uint32),
            fill=(1.0, 1.0, 1.0, 1.0),
            space="world",
            shade_in_3d=True,
        )
        if first:
            delta.set_order([("moving", 1, 0)])
        self.made += 1
        return delta


def spheres(
    n: int, frames: int, *, size: tuple[int, int], light: str, encode: bool = True
) -> Built:
    built = Built("spheres", n, records=1, instances=1)
    if not encode:
        built.frames = [sphere_placements(n, k) for k in range(frames)]
        return built
    record = SphereRecord(n, size=size, light=light)
    built.frames = [record.delta(k).to_bytes() for k in range(frames)]
    return built


def _extracted(
    name: str,
    mobject: Any,
    count: int,
    frames: int,
    *,
    size: tuple[int, int],
    light: str,
    encode: bool,
    flat: bool = False,
) -> Built:
    """``mobject``'s frames as the core path extracts them, a 3D camera
    turning about it, or ``flat``, a 2D camera still before it.
    """
    from arachne import tempconfig
    from arachne.camera.camera import Camera
    from arachne.camera.three_d_camera import ThreeDCamera
    from arachne.frame_ir.canonical import Canonical, canonical_order, frame_grid
    from arachne.frame_ir.extract import FrameStream, batching
    from arachne.frame_ir.instancing import Instancing

    built = Built(name, count)
    # Arrows and points are not shaded: ``light`` does not reach them.
    del light
    with tempconfig({"pixel_width": size[0], "pixel_height": size[1]}):
        camera = Camera() if flat else ThreeDCamera(phi=PHI, theta=orbit_theta(0))
        stream, batches, canonical = FrameStream(), Instancing(), Canonical()
        groups = [("moving", [mobject])]
        with batching() as tally:
            for k in range(frames):
                if not flat:
                    camera.set_theta(orbit_theta(k))
                grid = frame_grid(camera)
                with canonical_order(camera, grid):
                    made = stream.frame(camera, groups, t=Fraction(k, 15))
                canonical.frame_grid = grid
                sent = batches(made, grid)
                if k == 0:
                    built.records = len(sent.set)
                    built.instances = sum(r.kind == "instances" for _, r in sent.set)
                if encode:
                    sent = canonical(sent).to_core().to_bytes()
                built.frames.append(sent)
        built.factored = tally["factored"]
    return built


def arrows(
    n: int,
    frames: int,
    *,
    size: tuple[int, int],
    light: str,
    encode: bool = True,
    flat: bool = False,
) -> Built:
    import arachne

    field_ = arrow_field(arachne, n)
    return _extracted(
        "arrows_flat" if flat else "arrows",
        field_,
        len(field_.submobjects),
        frames,
        size=size,
        light=light,
        encode=encode,
        flat=flat,
    )


def arrows_flat(
    n: int, frames: int, *, size: tuple[int, int], light: str, encode: bool = True
) -> Built:
    """The arrow field under a 2D camera, still."""
    return arrows(n, frames, size=size, light=light, encode=encode, flat=True)


def points(
    n: int, frames: int, *, size: tuple[int, int], light: str, encode: bool = True
) -> Built:
    import arachne

    cloud = point_cloud(arachne, n)
    return _extracted("points", cloud, n, frames, size=size, light=light, encode=encode)


SCENES = {
    "spheres": spheres,
    "arrows": arrows,
    "arrows_flat": arrows_flat,
    "points": points,
}

#: Each scene's count as the benchmark states it.
COUNTS = {"spheres": 10_000, "arrows": 10_000, "arrows_flat": 10_000, "points": 100_000}
