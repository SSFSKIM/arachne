"""Reading a picture where it shows: which of its pixels lies under a point
on the screen (:func:`pixel_at`), sampled across a box (:func:`grid`), and
whether it paints anything over a set of boxes (:func:`paints_over`).

A picture is an image leaf (:class:`~arachne.lint.parts.Leaf`) whose
corners, on the screen, are its top-left, top-right and bottom-left first;
its pixels are its :class:`~arachne.lint.framed.Picture`'s, rows from the
top. The nearest pixel is read.
"""

from __future__ import annotations

__all__ = ["SAMPLES", "grid", "paints_over", "pixel_at"]

from collections.abc import Iterable

import numpy as np

from ..parts import Box, Leaf

#: Points read across a box, per side.
SAMPLES = 12


def grid(box: Box) -> np.ndarray:
    """``SAMPLES`` by ``SAMPLES`` points at the centres of a grid over ``box``."""
    x0, y0, x1, y1 = box
    u = (np.arange(SAMPLES) + 0.5) / SAMPLES
    xs, ys = np.meshgrid(x0 + u * (x1 - x0), y0 + u * (y1 - y0))
    return np.stack([xs.ravel(), ys.ravel()], axis=1)


def pixel_at(
    corners: np.ndarray, shape: tuple[int, ...], points: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The row and column of the pixel a picture with ``corners`` shows at
    each of ``points``, and which of them it covers; ``None`` for a picture
    drawn flat to a line.
    """
    origin = corners[0, :2]
    across = corners[1, :2] - origin
    down = corners[2, :2] - origin
    basis = np.column_stack([across, down])
    if abs(np.linalg.det(basis)) < 1e-12:
        return None
    s, t = np.linalg.solve(basis, (points - origin).T)
    keep = (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    height, width = shape[0], shape[1]
    cols = np.clip((s * width).astype(int), 0, width - 1)
    rows = np.clip((t * height).astype(int), 0, height - 1)
    return rows, cols, keep


def paints_over(picture: Leaf, boxes: Iterable[Box]) -> bool:
    """Whether ``picture`` lays any paint over ``boxes``: a pixel not wholly
    transparent under a point of one. A picture whose pixels cannot be read
    (none, or refused) is not measured, and paints nothing here.
    """
    shown = picture.picture
    pixels = shown.pixels() if shown is not None else None
    if pixels is None or len(picture.points) < 3:
        return False
    for box in boxes:
        at = pixel_at(picture.points, pixels.shape, grid(box))
        if at is None:
            return False
        rows, cols, keep = at
        if not keep.any():
            continue
        if pixels.shape[2] < 4 or bool((pixels[rows[keep], cols[keep], 3] > 0).any()):
            return True
    return False
