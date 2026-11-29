"""Level curves, regions and bands of a function of two variables over a box.

The plots that draw them (:mod:`.plots`) place what these return; nothing here
knows a mobject. Every curve and loop is an ``(n, 2)`` array in the plot's own
coordinates.

Level curves come from ``isosurfaces``, which stops a curve that leaves the
box inside the last cell it crosses; such a curve is moved onto the side of
the box it is nearest, measured in units of the box's own width and height, so
that a box far wider than it is tall puts each end on the side it reaches.

A region is the part of the box where the function is at or above a level,
bounded by loops with the region on their left (outer loops counterclockwise,
holes clockwise), so that the nonzero rule fills it. Where a level curve
leaves the box, the region's boundary follows the box from that curve's end to
the next curve's start. A band is the part between two levels: the region at
or above the lower, less the region at or above the upper.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence

import numpy as np
from isosurfaces import plot_isoline

#: The quadtree ``isosurfaces`` refines a level curve on: ``4**MIN_DEPTH``
#: cells at least, at most ``MAX_QUADS``, as :class:`~.ImplicitFunction`'s.
MIN_DEPTH = 5
MAX_QUADS = 1500

#: How many points a side the box's boundary is sampled at, to tell whether a
#: region holds it where no level curve crosses it.
BOUNDARY_SAMPLES = 16

Box = tuple[float, float, float, float]
Func = Callable[[float, float], float]


def box_loop(box: Box) -> np.ndarray:
    """The box's boundary, counterclockwise from its lower left corner."""
    x0, x1, y0, y1 = box
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]], dtype=float)


def level_curves(
    func: Func, x_range: tuple[float, float], y_range: tuple[float, float], level: float
) -> list[np.ndarray]:
    """The curves where ``func`` equals ``level`` inside the box, each an
    ``(n, 2)`` polyline; a closed one ends on its first point, an open one
    ends on the box at both ends.
    """
    box = (*x_range, *y_range)
    found = plot_isoline(
        fn=lambda u: func(float(u[0]), float(u[1])) - level,
        pmin=np.array([x_range[0], y_range[0]], dtype=float),
        pmax=np.array([x_range[1], y_range[1]], dtype=float),
        min_depth=MIN_DEPTH,
        max_quads=MAX_QUADS,
    )
    curves = []
    for curve in found:
        points = np.array(curve, dtype=float).reshape(-1, 2)
        if len(points) < 2:
            continue
        if not closed(points):
            points[0] = onto_box(points[0], box)
            points[-1] = onto_box(points[-1], box)
        curves.append(points)
    return curves


def closed(curve: np.ndarray) -> bool:
    return len(curve) > 2 and bool(np.array_equal(curve[0], curve[-1]))


def onto_box(point: np.ndarray, box: Box) -> np.ndarray:
    """``point`` moved straight onto the side of the box it is nearest, the
    distances measured as fractions of the box's width and height.
    """
    x0, x1, y0, y1 = box
    w, h = x1 - x0, y1 - y0
    gaps = (
        abs(point[0] - x0) / w,
        abs(point[0] - x1) / w,
        abs(point[1] - y0) / h,
        abs(point[1] - y1) / h,
    )
    side = int(np.argmin(gaps))
    moved = point.copy()
    moved[side // 2] = box[side]
    moved[0] = min(max(moved[0], x0), x1)
    moved[1] = min(max(moved[1], y0), y1)
    return moved


def around(point: np.ndarray, box: Box) -> float:
    """How far round the box's boundary ``point`` (on it) lies,
    counterclockwise from its lower left corner.
    """
    x0, x1, y0, y1 = box
    w, h = x1 - x0, y1 - y0
    x, y = float(point[0]), float(point[1])
    if y == y0 and x < x1:
        return x - x0
    if x == x1 and y < y1:
        return w + (y - y0)
    if y == y1 and x > x0:
        return w + h + (x1 - x)
    return 2 * w + h + (y1 - y)


def higher_on_left(func: Func, curve: np.ndarray, step: float) -> bool:
    """Whether ``func`` grows to the left of ``curve`` as it runs: a vote of
    its longest segments, each comparing the function a ``step`` to either side.
    """
    segments = np.diff(curve, axis=0)
    lengths = np.hypot(segments[:, 0], segments[:, 1])
    votes = 0
    for i in np.argsort(-lengths, kind="stable")[:9]:
        if lengths[i] == 0:
            continue
        middle = (curve[i] + curve[i + 1]) / 2
        left = np.array([-segments[i, 1], segments[i, 0]]) / lengths[i] * step
        ahead = func(*(float(v) for v in middle + left))
        behind = func(*(float(v) for v in middle - left))
        votes += 1 if ahead > behind else -1 if ahead < behind else 0
    return votes >= 0


def holds_boundary(
    func: Func, box: Box, level: float, contours: Sequence[np.ndarray] = ()
) -> bool:
    """Whether the region at or above ``level`` holds the whole box, where no
    level curve crosses it and ``contours`` are the closed ones inside: the
    side most of the boundary's samples take, a sample at the level itself
    taking neither. Where every boundary sample is at the level, the samples
    at the centres of a grid inside the box and outside every contour (the
    part of the box its boundary reaches) decide the same way; with none
    there, the region does not hold it; at the level everywhere, it does.
    """
    loop = box_loop(box)
    t = np.arange(BOUNDARY_SAMPLES) / BOUNDARY_SAMPLES
    points = [
        a + s * (b - a) for a, b in zip(loop[:-1], loop[1:], strict=True) for s in t
    ]
    above, below = _votes(func, points, level)
    if above == below == 0:
        x0, x1, y0, y1 = box
        centres = (np.arange(BOUNDARY_SAMPLES) + 0.5) / BOUNDARY_SAMPLES
        grid = np.array(
            [(x0 + u * (x1 - x0), y0 + v * (y1 - y0)) for u in centres for v in centres]
        )
        outside = np.ones(len(grid), dtype=bool)
        for contour in contours:
            outside &= ~_encloses(contour, grid)
        if not outside.any():
            return False
        above, below = _votes(func, grid[outside], level)
    return above >= below


def _encloses(loop: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Which of ``points`` the closed polyline ``loop`` encloses (even-odd)."""
    a, b = loop[:-1], loop[1:]
    x, y = points[:, :1], points[:, 1:]
    straddles = (a[:, 1] > y) != (b[:, 1] > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = a[:, 0] + (y - a[:, 1]) * (b[:, 0] - a[:, 0]) / (b[:, 1] - a[:, 1])
    return np.count_nonzero(straddles & (x < cross), axis=1) % 2 == 1


def _votes(
    func: Func, points: Iterable[Sequence[float]], level: float
) -> tuple[int, int]:
    """How many of ``points`` ``func`` puts above ``level``, and how many below."""
    values = [func(float(x), float(y)) for x, y in points]
    return sum(v > level for v in values), sum(v < level for v in values)


def region_loops(
    func: Func,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    level: float = 0.0,
) -> list[np.ndarray]:
    """The boundary of the part of the box where ``func`` is at or above
    ``level``, as closed ``(n, 2)`` loops with the region on their left.

    Raises ``ValueError`` where the level curves that leave the box do not
    join into loops along it (each end followed by a start of its own).
    """
    box = (*x_range, *y_range)
    x0, x1, y0, y1 = box
    w, h = x1 - x0, y1 - y0
    step = min(w, h) * 2.0 ** -(MIN_DEPTH + 4)
    loops: list[np.ndarray] = []
    pieces: list[np.ndarray] = []
    for curve in level_curves(func, x_range, y_range, level):
        if not higher_on_left(func, curve, step):
            curve = curve[::-1]
        (loops if closed(curve) else pieces).append(curve)
    if not pieces:
        if holds_boundary(func, box, level, loops):
            loops.append(box_loop(box))
        return loops
    total = 2 * (w + h)
    corners = [
        (w, (x1, y0)),
        (w + h, (x1, y1)),
        (2 * w + h, (x0, y1)),
        (total, (x0, y0)),
    ]
    corners += [(s + total, corner) for s, corner in corners]
    starts = [around(piece[0], box) for piece in pieces]
    ends = [around(piece[-1], box) for piece in pieces]
    following = [
        int(np.lexsort((np.arange(len(starts)), (np.array(starts) - end) % total))[0])
        for end in ends
    ]
    if sorted(following) != list(range(len(pieces))):
        raise ValueError(
            f"The level curves at {level} that leave the box do not join into loops "
            f"along it: their ends at {sorted(ends)} and starts at {sorted(starts)} "
            "do not alternate round the box."
        )
    unused = set(range(len(pieces)))
    while unused:
        first = current = min(unused)
        parts = []
        while True:
            unused.discard(current)
            parts.append(pieces[current])
            end = ends[current]
            nxt = following[current]
            gap = (starts[nxt] - end) % total
            parts.extend(
                np.array([corner]) for s, corner in corners if end < s < end + gap
            )
            if nxt == first:
                break
            current = nxt
        loop = np.concatenate(parts)
        loops.append(np.concatenate([loop, loop[:1]]))
    return loops


def band_loops(
    func: Func,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    low: float | None,
    high: float | None,
) -> list[np.ndarray]:
    """The boundary of the part of the box where ``low <= func < high``
    (``None`` leaving that side open), its loops with the band on their left:
    the region at or above ``low``, and the region at or above ``high``
    reversed, so that the nonzero rule fills the one less the other.
    """
    box = (*x_range, *y_range)
    loops = (
        [box_loop(box)] if low is None else region_loops(func, x_range, y_range, low)
    )
    if high is not None:
        loops += [loop[::-1] for loop in region_loops(func, x_range, y_range, high)]
    return loops


def signed_area(loops: list[np.ndarray]) -> float:
    """The area the loops enclose under the nonzero rule, as each loop's
    signed area summed: what a region's or a band's loops cover.
    """
    total = 0.0
    for loop in loops:
        x, y = loop[:, 0], loop[:, 1]
        total += 0.5 * float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))
    return total
