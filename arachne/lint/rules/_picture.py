"""Reading pictures and fills where they show, at points on the screen.

A picture is an image leaf (:class:`~arachne.lint.parts.Leaf`) whose
corners, on the screen, are its top-left, top-right, bottom-left and
bottom-right, mapped to its pixels by the perspective map they make, as the
camera draws it; its pixels are its :class:`~arachne.lint.framed.Picture`'s
raster, rows from the top, read at the nearest pixel. A fill is a path leaf read by its
outline (even-odd). A :class:`Sampler` keeps each picture's map and each
fill's outline for the frame it reads, so glyphs that share them do not
rebuild them.

:meth:`Sampler.behind` lays every picture and plain fill under a point in
paint order over the background, and says where that is not known: under
a layer whose colour there is not read (a picture without pixels, a
gradient), unless something opaque known lies over it.
:meth:`Sampler.paints_over` says whether a picture lays paint over a
glyph's paint (its fill, or its stroke), not merely its box.
"""

from __future__ import annotations

__all__ = ["SAMPLES", "Behind", "Sampler", "grid"]

from collections.abc import Container, Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from ..parts import Box, Leaf

#: Points read across a box, per side.
SAMPLES = 12
#: Points read across a glyph's box, per side, to find its ink.
INK_SAMPLES = 24
#: Points per curve an outline is traced with: enough to hold a point
#: inside a glyph or a panel, few enough to bound the work.
OUTLINE_SAMPLES = 9


def grid(box: Box, n: int = SAMPLES) -> np.ndarray:
    """``n`` by ``n`` points at the centres of a grid over ``box``."""
    x0, y0, x1, y1 = box
    u = (np.arange(n) + 0.5) / n
    xs, ys = np.meshgrid(x0 + u * (x1 - x0), y0 + u * (y1 - y0))
    return np.stack([xs.ravel(), ys.ravel()], axis=1)


@dataclass(frozen=True)
class Behind:
    """What is laid behind each of a set of points: its ``colour`` (RGB, 0
    to 1), whether it is ``known``, whether a picture shows there
    (``pictured``), and the index (into the layers given) of the topmost
    picture that does, -1 where none.
    """

    colour: np.ndarray
    known: np.ndarray
    pictured: np.ndarray
    top: np.ndarray


class Sampler:
    """Pictures and fills read at points, each map and outline built once."""

    def __init__(self) -> None:
        self._maps: dict[int, tuple[np.ndarray, np.ndarray] | None] = {}
        self._edges: dict[int, tuple[np.ndarray, np.ndarray] | None] = {}

    def pixel_at(
        self, picture: Leaf, shape: tuple[int, ...], points: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The row and column of the pixel ``picture`` shows at each of
        ``points``, and which of them it covers, through the perspective map
        its four corners make, as the camera draws it.
        """
        found = self._maps.get(id(picture), ...)
        if found is ...:
            found = self._maps[id(picture)] = _map(picture.points)
        if found is None or not len(points):
            none = np.zeros(len(points), dtype=bool)
            return none.astype(int), none.astype(int), none
        matrix, origin = found
        local = points - origin
        mapped = matrix @ np.column_stack([local, np.ones(len(local))]).T
        w = mapped[2]
        with np.errstate(divide="ignore", invalid="ignore"):
            s, t = mapped[0] / w, mapped[1] / w
        keep = (w > 0) & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
        s, t = np.where(keep, s, 0.0), np.where(keep, t, 0.0)
        height, width = shape[0], shape[1]
        cols = np.clip((s * width).astype(int), 0, width - 1)
        rows = np.clip((t * height).astype(int), 0, height - 1)
        return rows, cols, keep

    def covers(self, picture: Leaf, points: np.ndarray) -> np.ndarray:
        """Which of ``points`` lie inside ``picture``'s corners."""
        return self.pixel_at(picture, (1, 1), points)[2]

    def _outline(self, leaf: Leaf) -> tuple[np.ndarray, np.ndarray] | None:
        """``leaf``'s outline as segments (starts, ends); ``None`` for none."""
        found = self._edges.get(id(leaf), ...)
        if found is ...:
            outline = leaf.outline(OUTLINE_SAMPLES)
            found = None
            if outline is not None:
                found = (
                    outline[:, :-1].reshape(-1, 2),
                    outline[:, 1:].reshape(-1, 2),
                )
            self._edges[id(leaf)] = found
        return found

    def _along(self, leaf: Leaf) -> np.ndarray:
        """Points along ``leaf``'s outline, no further apart than the cells
        of the grid :meth:`paints_over` lays across its ink box.
        """
        found = self._outline(leaf)
        if found is None or not len(found[0]):
            return np.empty((0, 2))
        starts, ends = found
        x0, y0, x1, y1 = leaf.ink_box
        step = max(min(x1 - x0, y1 - y0) / INK_SAMPLES, 1e-9)
        lengths = np.hypot(*(ends - starts).T)
        pieces = np.maximum(np.ceil(lengths / step).astype(int), 1)
        at = np.concatenate([np.arange(n) / n for n in pieces])
        index = np.repeat(np.arange(len(starts)), pieces)
        return starts[index] + at[:, None] * (ends - starts)[index]

    def near(self, leaf: Leaf, points: np.ndarray, reach: float) -> np.ndarray:
        """Which of ``points`` lie within ``reach`` of ``leaf``'s outline."""
        found = self._outline(leaf)
        if found is None or not len(points) or reach <= 0:
            return np.zeros(len(points), dtype=bool)
        starts, ends = found
        along = ends - starts
        length = np.maximum((along**2).sum(axis=1), 1e-24)
        offset = points[:, None, :] - starts[None]
        t = np.clip((offset * along[None]).sum(axis=2) / length[None], 0.0, 1.0)
        gap = offset - t[..., None] * along[None]
        return np.asarray(((gap**2).sum(axis=2) <= reach**2).any(axis=1))

    def holds(self, leaf: Leaf, points: np.ndarray) -> np.ndarray:
        """Which of ``points`` the filled path ``leaf`` covers (even-odd)."""
        found = self._outline(leaf)
        if found is None or not len(points):
            return np.zeros(len(points), dtype=bool)
        starts, ends = found
        x, y = points[:, 0:1], points[:, 1:2]
        ax, ay = starts[:, 0][None], starts[:, 1][None]
        bx, by = ends[:, 0][None], ends[:, 1][None]
        straddles = (ay > y) != (by > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            cross = ax + (y - ay) * (bx - ax) / (by - ay)
        return np.sum(straddles & (x < cross), axis=1) % 2 == 1

    def behind(
        self,
        points: np.ndarray,
        layers: Sequence[Leaf],
        ground: tuple[float, float, float],
        asked: Container[int] = (),
    ) -> Behind:
        """What ``layers`` (pictures and fills, in paint order) lay at each
        of ``points`` over a background of ``ground``. Only a picture whose
        id is in ``asked`` marks a point ``pictured`` or ``top``; any other
        backs the points it lays paint at.
        """
        n = len(points)
        colour = np.tile(np.asarray(ground, dtype=float), (n, 1))
        known = np.ones(n, dtype=bool)
        pictured = np.zeros(n, dtype=bool)
        top = np.full(n, -1)
        for index, layer in enumerate(layers):
            if layer.draw == "image":
                raster = layer.picture.raster if layer.picture is not None else None
                if raster is None:
                    # A picture whose pixels are not read: what it lays there
                    # is not known (a zoomed display, a clip past its clip).
                    known &= ~self.covers(layer, points)
                    continue
                rows, cols, at = self.pixel_at(layer, raster.shape, points)
                if not at.any():
                    continue
                pixel = raster[rows[at], cols[at]].astype(float) / 255.0
                alpha = pixel[:, 3] if raster.shape[2] == 4 else np.ones(len(pixel))
                here = colour[at]
                colour[at] = pixel[:, :3] * alpha[:, None] + here * (1 - alpha[:, None])
                opaque = np.zeros(n, dtype=bool)
                opaque[at] = alpha >= 1
                known |= opaque
                if id(layer) in asked:
                    shows = np.zeros(n, dtype=bool)
                    shows[at] = alpha > 0
                    pictured |= shows
                    top[shows] = index
                continue
            held = self.holds(layer, points)
            if not held.any():
                continue
            if layer.fill_color is None:
                known &= ~held
                continue
            alpha = layer.fill_opacity
            colour[held] = np.asarray(layer.fill_color) * alpha + colour[held] * (
                1 - alpha
            )
            if alpha >= 1:
                known |= held
        return Behind(colour, known, pictured, top)

    def paints_over(self, picture: Leaf, glyphs: Iterable[Leaf]) -> bool:
        """Whether ``picture`` lays any paint over a glyph's paint: a pixel
        not wholly transparent at a point where the glyph paints, inside its
        outline where its fill paints, within half its stroke of the outline
        where its stroke paints. A picture whose pixels are not read, and a
        glyph whose outline is not, are not measured: nothing is covered.
        """
        raster = picture.picture.raster if picture.picture is not None else None
        if raster is None:
            return False
        for glyph in glyphs:
            if self._outline(glyph) is None:
                continue
            points = grid(glyph.ink_box, INK_SAMPLES)
            inked = np.zeros(len(points), dtype=bool)
            if glyph.fill_opacity > 0:
                inked |= self.holds(glyph, points)
            stroked = glyph.stroke_opacity > 0 and glyph.line_width > 0
            if stroked:
                inked |= self.near(glyph, points, glyph.line_width / 2)
            points = points[inked]
            if stroked:
                # A stroke narrower than the grid's cells can lie between all
                # its points: its centre line is read as well.
                points = np.concatenate([points, self._along(glyph)])
            if not len(points):
                continue
            rows, cols, at = self.pixel_at(picture, raster.shape, points)
            if not at.any():
                continue
            if raster.shape[2] < 4 or bool((raster[rows[at], cols[at], 3] > 0).any()):
                return True
        return False


def _map(corners: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The homography that takes a screen point, less the returned origin,
    to where it lies across and down a picture with ``corners`` (top-left,
    top-right, bottom-left, bottom-right), as the camera's perspective draw
    maps them; ``None`` for a picture drawn flat to a line.

    The map is solved about the corners' mean, a point of the picture, as
    the camera solves it in the picture's own coordinates: its last row then
    reads 1 there and keeps one sign across the whole picture, so a point
    the picture covers is one it maps into the unit square with that row
    above 0, wherever on the screen the picture lies.
    """
    if len(corners) < 4:
        return None
    origin = corners[:4, :2].mean(axis=0)
    unit = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
    rows = []
    for (x, y), (u, v) in zip(corners[:4, :2] - origin, unit, strict=True):
        rows.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        rows.append([0, 0, 0, x, y, 1, -v * x, -v * y])
    try:
        h = np.linalg.solve(np.array(rows, dtype=float), np.array(unit).ravel())
    except np.linalg.LinAlgError:
        return None
    return np.append(h, 1.0).reshape(3, 3), origin
