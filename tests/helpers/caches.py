"""Caches written for a test: any arrays as an asset of the kind ``cache``,
admitted by the engine's own tool unless asked not to be.
"""

from __future__ import annotations

import hashlib
import io
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from arachne.assets.admission import admit, write_checks
from arachne.assets.manifest import CACHE_VERSION, MANIFEST

PROVENANCE = {
    "source_url": None,
    "author": "a test",
    "license": "none",
    "credit_line": None,
    "retrieved_at": None,
}


def npy(array: np.ndarray, dtype: str = "<f4") -> bytes:
    """``array`` as a ``.npy`` file's bytes, its values of ``dtype``."""
    found = io.BytesIO()
    np.save(found, np.ascontiguousarray(array, dtype=dtype), allow_pickle=False)
    return found.getvalue()


def cache_document(
    files: Mapping[str, bytes],
    *,
    shape: tuple[int, ...],
    origin: tuple[float, ...],
    spacing: tuple[float, ...],
    step: tuple[int, int],
    steps: int,
    ranks: Mapping[str, str] | None = None,
    units: Mapping[str, str] | None = None,
    name: str = "test-cache",
    **cache: Any,
) -> dict[str, Any]:
    """The manifest of a cache of the channels ``files`` (each file's bytes,
    by its channel's name; each named ``<channel>.npy``).
    """
    ranks = dict(ranks or {})
    units = dict(units or {})
    axes = ("width", "height", "depth")
    return {
        "manifest_version": CACHE_VERSION,
        "name": name,
        "version": 1,
        "kind": "cache",
        "requires": [],
        "size": {axis: n * s for axis, n, s in zip(axes, shape, spacing, strict=False)},
        "cache": {
            "grid": {
                "shape": list(shape),
                "origin": list(origin),
                "spacing": list(spacing),
            },
            "time": {"step": list(step), "steps": steps},
            **cache,
            "channels": [
                {
                    "name": channel,
                    "rank": ranks.get(channel, "scalar"),
                    "unit": units.get(channel, "1"),
                    "file": f"{channel}.npy",
                    "digest": "sha256:" + hashlib.sha256(data).hexdigest(),
                }
                for channel, data in files.items()
            ],
        },
        "provenance": PROVENANCE,
    }


def write_cache(
    directory: Path,
    arrays: Mapping[str, np.ndarray],
    *,
    origin: tuple[float, ...],
    spacing: tuple[float, ...],
    step: tuple[int, int],
    ranks: Mapping[str, str] | None = None,
    units: Mapping[str, str] | None = None,
    admitted: bool = True,
    dtype: str = "<f4",
    **cache: Any,
) -> Path:
    """``arrays`` (each steps first, in the grid's layout) written into
    ``directory`` as a cache, admitted unless ``admitted`` is false.
    """
    ranks = dict(ranks or {})
    first = next(iter(arrays.values()))
    rank = ranks.get(next(iter(arrays)), "scalar")
    shape = tuple(first.shape[1:-1] if rank == "vector" else first.shape[1:])
    directory.mkdir(parents=True, exist_ok=True)
    files = {channel: npy(array, dtype) for channel, array in arrays.items()}
    for channel, data in files.items():
        (directory / f"{channel}.npy").write_bytes(data)
    document = cache_document(
        files,
        shape=shape,
        origin=origin,
        spacing=spacing,
        step=step,
        steps=len(first),
        ranks=ranks,
        units=units,
        **cache,
    )
    (directory / MANIFEST).write_text(json.dumps(document, indent=2), "utf-8")
    if admitted:
        write_checks(directory, admit(directory))
    return directory
