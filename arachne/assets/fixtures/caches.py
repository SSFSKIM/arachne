"""The engine's cache fixtures, generated: a cache's files are binary data, so
none is committed, and each is written from a closed form when it is first
asked for in a process (:func:`provision`), then admitted by the engine's own
admission tool, whose record its manifest carries.

- ``moving-bump``: a Gaussian bump in the plane moving along x at a
  declared speed (:data:`BUMP`), sampled on a grid 0.1 apart over x from -7
  to 7 and y from -1.5 to 1.5, at 61 steps 1/15 s apart (4 s of cache time).
  Two channels: ``density`` (unit ``1``), the bump; and ``flux`` (unit
  ``u/s``), the vector ``(speed, speed * y) * density``, stored with two
  components. Each states as its tolerance a bound on how far a value read
  between samples and steps may lie from the closed form: the linear
  interpolation's error along each axis and in time, from the bump's
  largest second derivatives, and the 32-bit floats' rounding.
- ``moving-blob``: :data:`BLOB`, the same bump in space, over a grid 0.25
  apart, 25 by 13 by 13 samples, at 31 steps 1/15 s apart; ``density`` and
  ``flux``, the vector ``(speed, 0, 0) * density``, with three components.

Three more carry one defect each, on a small bump of 8 by 6 samples and 5
steps, and fail admission (:data:`DEFECTS`):

- ``truncated-cache``: its file cut short (``cache_reads``; the other two
  unmeasured);
- ``misshapen-cache``: its array laid out y before x (``cache_shapes``);
- ``nonfinite-cache``: one value not a number (``cache_finite``).

Values are computed in 64-bit floats and stored as 32-bit, so the bytes are
the same on every run of one machine; a platform's own exponential may
round otherwise, so no digest is pinned across machines.
"""

from __future__ import annotations

__all__ = ["BLOB", "BUMP", "DEFECTS", "NAMES", "Bump", "provision", "tolerance"]

import atexit
import io
import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from arachne.assets.manifest import CACHE_VERSION, MANIFEST

#: Every cache fixture, by name.
NAMES = (
    "moving-bump",
    "moving-blob",
    "truncated-cache",
    "misshapen-cache",
    "nonfinite-cache",
)
#: The cache fixtures that carry a defect admission finds, and the checks
#: it fails.
DEFECTS = {
    "truncated-cache": ("cache_reads", "cache_shapes", "cache_finite"),
    "misshapen-cache": ("cache_shapes",),
    "nonfinite-cache": ("cache_finite",),
}
_PROVENANCE = {
    "source_url": None,
    "author": "the engine's fixture generator",
    "license": "none",
    "credit_line": None,
    "retrieved_at": None,
}


@dataclass(frozen=True)
class Bump:
    """A Gaussian bump of ``amplitude`` and width ``sigma`` whose centre
    starts at ``start`` and moves at ``speed`` along x: the closed form a
    moving fixture samples.
    """

    amplitude: float
    sigma: float
    speed: float
    start: tuple[float, ...]

    def centre(self, t: float) -> np.ndarray:
        """Where the bump's centre is at cache time ``t``."""
        found = np.array(self.start, dtype=np.float64)
        found[0] += self.speed * t
        return found

    def density(self, points: np.ndarray, t: float) -> np.ndarray:
        """The bump at ``points`` (rows of as many coordinates as it has
        axes) at cache time ``t``.
        """
        offset = np.asarray(points, dtype=np.float64) - self.centre(t)
        return self.amplitude * np.exp(
            -np.sum(offset**2, axis=-1) / (2 * self.sigma**2)
        )

    def flux(self, points: np.ndarray, t: float) -> np.ndarray:
        """The ``flux`` channel at ``points`` and ``t``: ``(speed, speed * y)``
        times the bump in the plane, ``(speed, 0, 0)`` times it in space.
        """
        points = np.asarray(points, dtype=np.float64)
        density = self.density(points, t)
        found = np.zeros(points.shape)
        found[..., 0] = self.speed * density
        if points.shape[-1] == 2:
            found[..., 1] = self.speed * points[..., 1] * density
        return found


#: The plane fixture's bump: 0.5 wide, moving at 2 units a second from -4.
BUMP = Bump(amplitude=1.0, sigma=0.5, speed=2.0, start=(-4.0, 0.0))
#: The space fixture's bump: 0.6 wide, moving at 1 unit a second from -1.
BLOB = Bump(amplitude=1.0, sigma=0.6, speed=1.0, start=(-1.0, 0.0, 0.0))
#: The defect fixtures' bump.
_SMALL = Bump(amplitude=1.0, sigma=0.5, speed=1.0, start=(-0.5, 0.0))


@dataclass(frozen=True)
class _Layout:
    shape: tuple[int, ...]
    origin: tuple[float, ...]
    spacing: float
    steps: int
    step: tuple[int, int]

    def points(self) -> np.ndarray:
        """Every sample's position, in the grid's layout, coordinates last."""
        axes = [
            o + self.spacing * np.arange(n)
            for o, n in zip(self.origin, self.shape, strict=True)
        ]
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)

    def times(self) -> np.ndarray:
        return np.arange(self.steps) * self.step[0] / self.step[1]


_PLANE = _Layout((141, 31), (-7.0, -1.5), 0.1, 61, (1, 15))
_SPACE = _Layout((25, 13, 13), (-3.0, -1.5, -1.5), 0.25, 31, (1, 15))
_TINY = _Layout((8, 6), (-1.75, -1.25), 0.5, 5, (1, 4))


def tolerance(bump: Bump, layout: Any, vector: bool = False) -> float:
    """How far a value of ``bump``'s fixture read linearly between samples
    and between steps may lie from the closed form. Linear reading along an
    axis misses by at most an eighth of the spacing's square times the
    largest second derivative along it; the bump's is its amplitude over
    its width squared, and in time the speed's square times that. The
    flux in the plane carries a factor up to the largest ``|y|`` and, along
    y, twice the bump's largest slope. The 32-bit floats' rounding adds
    less than a millionth.
    """
    amplitude, sigma, speed = bump.amplitude, bump.sigma, abs(bump.speed)
    dt = layout.step[0] / layout.step[1]
    square = layout.spacing**2
    axes = len(layout.shape)
    bound = amplitude / sigma**2 * (axes * square + (speed * dt) ** 2) / 8
    if vector and axes == 2:
        low = layout.origin[1]
        high = low + (layout.shape[1] - 1) * layout.spacing
        slope = amplitude / (sigma * math.sqrt(math.e))
        bound = speed * (max(1.0, abs(low), abs(high)) * bound + square * slope / 4)
    elif vector:
        bound = speed * bound
    return float(bound + 1e-6)


def _npy(array: np.ndarray) -> bytes:
    found = io.BytesIO()
    np.save(found, np.ascontiguousarray(array, dtype="<f4"), allow_pickle=False)
    return found.getvalue()


def _channels(bump: Bump, layout: _Layout) -> dict[str, np.ndarray]:
    points = layout.points()
    density = np.stack([bump.density(points, t) for t in layout.times()])
    flux = np.stack([bump.flux(points, t) for t in layout.times()])
    return {"density": density, "flux": flux}


def _files(name: str) -> tuple[dict[str, Any], dict[str, bytes]]:
    """The manifest of the fixture ``name``, without its checks, and its
    files.
    """
    import hashlib

    if name == "moving-bump":
        bump, layout = BUMP, _PLANE
    elif name == "moving-blob":
        bump, layout = BLOB, _SPACE
    else:
        bump, layout = _SMALL, _TINY
    arrays = _channels(bump, layout)
    if name != "moving-bump" and name != "moving-blob":
        arrays = {"density": arrays["density"]}
    data = {channel: _npy(array) for channel, array in arrays.items()}
    if name == "truncated-cache":
        data["density"] = data["density"][: len(data["density"]) // 2]
    elif name == "misshapen-cache":
        data["density"] = _npy(np.swapaxes(arrays["density"], 1, 2))
    elif name == "nonfinite-cache":
        broken = np.array(arrays["density"])
        broken[2, 3, 2] = np.nan
        data["density"] = _npy(broken)
    units = {"density": "1", "flux": "u/s"}
    channels = [
        {
            "name": channel,
            "rank": "vector" if channel == "flux" else "scalar",
            "unit": units[channel],
            "file": f"{channel}.npy",
            "digest": "sha256:" + hashlib.sha256(data[channel]).hexdigest(),
            "tolerance": tolerance(bump, layout, vector=channel == "flux"),
        }
        for channel in arrays
    ]
    names = ("width", "height", "depth")
    document = {
        "manifest_version": CACHE_VERSION,
        "name": name,
        "version": 1,
        "kind": "cache",
        "requires": [],
        "size": {
            axis: n * layout.spacing
            for axis, n in zip(names, layout.shape, strict=False)
        },
        "cache": {
            "grid": {
                "shape": list(layout.shape),
                "origin": list(layout.origin),
                "spacing": [layout.spacing] * len(layout.shape),
            },
            "time": {"step": list(layout.step), "steps": layout.steps},
            "channels": channels,
        },
        "provenance": _PROVENANCE,
    }
    return document, {f"{channel}.npy": data[channel] for channel in data}


#: The directory this process writes cache fixtures into, made when the
#: first is asked for, and the process that made it; and the fixtures it
#: holds.
_ROOT: tuple[Path, int] | None = None
_WRITTEN: dict[str, Path] = {}


def provision(name: str) -> Path:
    """The directory holding the cache fixture ``name``, admitted: written
    the first time this process asks for it, into a directory of the
    process's own removed when the process ends, and never written again
    while it may be mapped. A name that is no fixture is a ``KeyError``.
    """
    global _ROOT
    if name not in NAMES:
        raise KeyError(f"{name!r} is not a cache fixture; they are {', '.join(NAMES)}")
    if _ROOT is None or _ROOT[1] != os.getpid():
        _ROOT = (Path(tempfile.mkdtemp(prefix="arachne-cache-fixtures-")), os.getpid())
        _WRITTEN.clear()
        atexit.register(_remove, *_ROOT)
    found = _WRITTEN.get(name)
    if found is not None:
        return found
    from arachne.assets.admission import admit, write_checks

    directory = _ROOT[0] / name
    directory.mkdir()
    document, files = _files(name)
    for path, data in files.items():
        (directory / path).write_bytes(data)
    text = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
    (directory / MANIFEST).write_text(text, encoding="utf-8")
    write_checks(directory, admit(directory))
    _WRITTEN[name] = directory
    return directory


def _remove(root: Path, process: int) -> None:
    if os.getpid() == process:
        shutil.rmtree(root, ignore_errors=True)
