"""Meshers: pure functions from samples to the vertices and triangles of a mesh.

Each takes arrays and returns ``(vertices, triangles)``: the vertices a
``float64`` array of shape ``(v, 3)``, the triangles a ``uint32`` array of
shape ``(t, 3)`` of indices into them. Each welds: one vertex per grid point
or per cut edge, so the triangles that meet at a point share its vertex and
a surface whose vertices are shared is lit smoothly. A closed parameter
direction welds its seam, and a row of grid points that are one point (a
sphere's pole) is one vertex, so a closed surface comes out closed: every
edge is the side of two triangles, once in each direction. A mesher that
wants a crease gives the two sides their own vertices.

A triangle's corners are ordered so that its normal, by the right-hand rule,
is ``d/du x d/dv`` on a grid and points towards greater values on a level
set.
"""

from __future__ import annotations

__all__ = ["grid_mesh", "marching_cubes", "revolve"]

from collections.abc import Sequence
from typing import Any

import numpy as np

#: How near two points of a grid are to be one point, in units of roundoff
#: at the grid's largest coordinate on each axis: a seam or a pole computed
#: as the same point differs by roundoff only, and anything farther apart
#: is geometry.
_WELD = 64 * float(np.finfo(np.float64).eps)


def _finite(value: Any, name: str) -> np.ndarray:
    array = np.array(value, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must be finite")
    return array


def _vector(value: Any, name: str) -> np.ndarray:
    array = _finite(value, name)
    if array.shape != (3,):
        raise ValueError(f"{name} must be three numbers, not of shape {array.shape}")
    return array


def _empty() -> tuple[np.ndarray, np.ndarray]:
    return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint32)


def _labels(count: int, pairs: Sequence[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """For ``count`` points joined by ``pairs`` (two arrays of indices, each
    ``a[i]`` one point with ``b[i]``), each point's label: the least index
    of the points it is one with.
    """
    labels = np.arange(count)
    changed = bool(pairs)
    while changed:
        changed = False
        for a, b in pairs:
            least = np.minimum(labels[a], labels[b])
            if (labels[a] != least).any() or (labels[b] != least).any():
                np.minimum.at(labels, a, least)
                np.minimum.at(labels, b, least)
                changed = True
        while True:
            jumped = labels[labels]
            if np.array_equal(jumped, labels):
                break
            labels = jumped
    return labels


def _compact(
    points: np.ndarray, triangles: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``triangles`` with every degenerate one dropped, over the points they
    use, numbered in their order in ``points``.
    """
    a, b, c = triangles.T
    triangles = triangles[(a != b) & (b != c) & (c != a)]
    if not len(triangles):
        return _empty()
    used, numbered = np.unique(triangles, return_inverse=True)
    vertices = np.ascontiguousarray(points[used], dtype=np.float64)
    return vertices, numbered.reshape(-1, 3).astype(np.uint32)


def grid_mesh(
    points: Any, *, closed: tuple[bool, bool] = (False, False)
) -> tuple[np.ndarray, np.ndarray]:
    """The mesh of a grid of points, shape ``(nu, nv, 3)``: two triangles a
    cell, over one vertex per grid point.

    ``closed`` says, for ``u`` and for ``v``, that the grid wraps: its last
    row in that direction repeats its first (as samples over a whole period,
    ends included, do), and the two are welded; a wrapping direction takes
    at least four rows, three of them apart. A row of either direction
    whose points are one point, a pole, is one vertex, and the triangles it
    collapses are dropped. Points are one point when they are equal up to
    roundoff.
    """
    grid = _finite(points, "points")
    if grid.ndim != 3 or grid.shape[2] != 3 or min(grid.shape[:2]) < 2:
        raise ValueError(
            f"points must be a grid of shape (nu, nv, 3) with nu, nv >= 2,"
            f" not {grid.shape}"
        )
    nu, nv = grid.shape[:2]
    flat = grid.reshape(-1, 3)
    # Per axis: a large coordinate on one axis is no roundoff on another.
    near = _WELD * np.abs(flat).max(axis=0)
    index = np.arange(nu * nv).reshape(nu, nv)
    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    for axis, wraps in enumerate(closed):
        if not wraps:
            continue
        if grid.shape[axis] < 4:
            raise ValueError(
                f"points closed in {'uv'[axis]} must have at least 4 rows in"
                f" {'uv'[axis]} (the last repeating the first), not"
                f" {grid.shape[axis]}: fewer close on nothing"
            )
        first, last = np.take(grid, 0, axis=axis), np.take(grid, -1, axis=axis)
        if (np.abs(first - last) > near).any():
            raise ValueError(
                f"points are closed in {'uv'[axis]}, but their last row in"
                f" {'uv'[axis]} is not their first"
            )
        pairs.append((np.take(index, 0, axis=axis), np.take(index, -1, axis=axis)))
    for axis in (0, 1):
        # A row along the other direction: its points at one index of this.
        rows = np.moveaxis(grid, axis, 0)
        spread = np.abs(rows - rows[:, :1]).max(axis=1)
        for row in np.flatnonzero((spread <= near).all(axis=1)):
            members = np.take(index, row, axis=axis)
            pairs.append((members[1:], np.full(len(members) - 1, members[0])))
    labels = _labels(nu * nv, pairs).reshape(nu, nv)
    a, b = labels[:-1, :-1], labels[1:, :-1]
    c, d = labels[1:, 1:], labels[:-1, 1:]
    triangles = np.stack(
        [np.stack([a, b, c], axis=-1), np.stack([a, c, d], axis=-1)], axis=2
    ).reshape(-1, 3)
    return _compact(flat, triangles)


def revolve(
    profile: Any, *, axis: Any, angle: float, segments: int
) -> tuple[np.ndarray, np.ndarray]:
    """The mesh of the curve ``profile`` (points, shape ``(n, 3)``) turned by
    ``angle`` about the line through the origin along ``axis``, in
    ``segments`` steps, counterclockwise looking down ``axis``.

    A whole turn closes on itself, welding its seam, and takes at least
    three segments; a point of the curve on
    the axis is one vertex. The normal points away from the axis where the
    curve runs along it.
    """
    curve = _finite(profile, "profile")
    if curve.ndim != 2 or curve.shape[1] != 3 or len(curve) < 2:
        raise ValueError(
            f"profile must be at least two points, shape (n, 3), not {curve.shape}"
        )
    direction = _vector(axis, "axis")
    length = float(np.linalg.norm(direction))
    if length == 0:
        raise ValueError("axis must not be zero")
    k = direction / length
    turn = float(angle)
    whole = bool(np.isclose(abs(turn), 2 * np.pi, rtol=0, atol=1e-12))
    if not np.isfinite(turn) or turn == 0 or (abs(turn) > 2 * np.pi and not whole):
        raise ValueError(f"angle must be nonzero and at most a whole turn, not {angle}")
    least = 3 if whole else 1
    if int(segments) != segments or segments < least:
        raise ValueError(
            f"segments must be a whole number of at least {least}"
            f"{' for a whole turn' if whole else ''}, not {segments}"
        )
    theta = np.linspace(0.0, turn, int(segments) + 1)[:, None, None]
    along = (curve @ k)[None, :, None] * k
    grid = (
        curve[None] * np.cos(theta)
        + np.cross(k, curve)[None] * np.sin(theta)
        + along * (1 - np.cos(theta))
    )
    if whole:
        grid[-1] = grid[0]
    return grid_mesh(grid, closed=(whole, False))


# ── marching cubes ───────────────────────────────────────────────────────────
#
# A cell's corners and edges are numbered as is usual for the method: corner
# c at the offsets _CORNERS[c]; edge e between the corners _EDGES[e]. A cell
# is one of 256 cases by which of its corners are above the level. Its
# surface is found face by face: on each face the cut edges are joined in
# pairs by segments, and the segments of the six faces close into loops,
# each a polygon the surface's triangles fan over (or, where every fan would
# give a side to four triangles, a polygon fanned from a vertex at its
# centre: twelve loops of the table, all around ambiguous faces). A face with four cut
# edges (its corners above and below in turn) is ambiguous; the asymptotic
# decider settles it, from the face's four values alone, so the two cells
# that share the face join its edges alike and the surface is closed across
# it. The table holds each case under each settling of its ambiguous faces.

_CORNERS = (
    (0, 0, 0),
    (1, 0, 0),
    (1, 1, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 0, 1),
    (1, 1, 1),
    (0, 1, 1),
)
_EDGES = (
    (0, 1),
    (1, 2),
    (3, 2),
    (0, 3),
    (4, 5),
    (5, 6),
    (7, 6),
    (4, 7),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)
#: Each face as its corners in turn and its outward normal, in the order
#: z = 0, z = 1, y = 0, y = 1, x = 0, x = 1.
_FACES = (
    ((0, 1, 2, 3), (0, 0, -1)),
    ((4, 5, 6, 7), (0, 0, 1)),
    ((0, 1, 5, 4), (0, -1, 0)),
    ((3, 2, 6, 7), (0, 1, 0)),
    ((0, 3, 7, 4), (-1, 0, 0)),
    ((1, 2, 6, 5), (1, 0, 0)),
)


def _face_edges(cycle: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(
        next(e for e, ends in enumerate(_EDGES) if set(ends) == {p, q})
        for p, q in zip(cycle, cycle[1:] + cycle[:1], strict=True)
    )


_FACE_EDGES = tuple(_face_edges(cycle) for cycle, _ in _FACES)
#: Each edge's middle, in a cell of side one.
_MIDDLES = tuple(
    tuple((a + b) / 2 for a, b in zip(_CORNERS[p], _CORNERS[q], strict=True))
    for p, q in _EDGES
)
#: The faces each edge lies on.
_EDGE_FACES = tuple(
    frozenset(f for f, edges in enumerate(_FACE_EDGES) if e in edges)
    for e in range(len(_EDGES))
)


#: The faces of a cell across which the cell below or behind lies (z = 0,
#: y = 0, x = 0): a diagonal of a loop joining two edges of one of these is
#: refused, so of two cells sharing a face at most one, the lower, joins two
#: of its edges by a diagonal, and no triangle side is had by four triangles.
_LOWER_FACES = frozenset({0, 2, 4})


def _cross(u: Sequence[float], v: Sequence[float]) -> tuple[float, float, float]:
    return (
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    )


def _crosses_lower_face(p: int, q: int) -> bool:
    return bool(_EDGE_FACES[p] & _EDGE_FACES[q] & _LOWER_FACES)


def _loops(case: int, connected: int) -> list[list[int]]:
    """The loops of edges the surface of a cell runs through, each in the
    order that faces it towards the corners above the level: the cell whose
    corners above are the bits of ``case``, bit ``f`` of ``connected``
    saying that on ambiguous face ``f`` the corners above are joined across
    it.
    """
    high = [(case >> c) & 1 for c in range(8)]
    following: dict[int, int] = {}
    for f, (cycle, normal) in enumerate(_FACES):
        cut = [e for e in _FACE_EDGES[f] if high[_EDGES[e][0]] != high[_EDGES[e][1]]]
        if len(cut) == 2:
            pairs = [(cut[0], cut[1])]
        elif len(cut) == 4:
            # Each corner of the kind not joined across the face is cut off.
            alone = 0 if (connected >> f) & 1 else 1
            pairs = [
                (p, q)
                for c in cycle
                if high[c] == alone
                for p, q in [tuple(e for e in cut if c in _EDGES[e])]
            ]
        else:
            continue
        for p, q in pairs:
            shared = set(_EDGES[p]) & set(_EDGES[q])
            if shared:
                (c,) = shared
                # The cut-off corner's side, or the corner across from it.
                reference = c if high[c] else cycle[(cycle.index(c) + 2) % 4]
            else:
                reference = next(c for c in cycle if high[c])
            mp, mq = _MIDDLES[p], _MIDDLES[q]
            left = _cross(normal, tuple(b - a for a, b in zip(mp, mq, strict=True)))
            above = tuple(
                r - (a + b) / 2
                for r, a, b in zip(_CORNERS[reference], mp, mq, strict=True)
            )
            # Seen from outside, the corners above lie to the left.
            inner = sum(x * y for x, y in zip(left, above, strict=True))
            start, end = (p, q) if inner > 0 else (q, p)
            following[start] = end
    loops: list[list[int]] = []
    left_over = set(following)
    while left_over:
        loop = [min(left_over)]
        while following[loop[-1]] != loop[0]:
            loop.append(following[loop[-1]])
        left_over -= set(loop)
        loops.append(loop)
    return loops


def _cell(case: int, connected: int) -> tuple[list[tuple[int, ...]], list[list[int]]]:
    """A cell's triangles, each a triple of its slots, and its centres. Slots
    0 to 11 are its edges' vertices; slot ``12 + m`` is the vertex at the
    centre of the loop ``centres[m]``, which a loop of edges takes when no
    fan over its own corners keeps clear of the lower faces
    (:data:`_LOWER_FACES`).
    """
    triangles: list[tuple[int, ...]] = []
    centres: list[list[int]] = []
    for loop in _loops(case, connected):
        n = len(loop)
        apex = next(
            (
                a
                for a in range(n)
                if not any(
                    _crosses_lower_face(loop[a], loop[(a + i) % n])
                    for i in range(2, n - 1)
                )
            ),
            None,
        )
        if apex is not None:
            triangles.extend(
                (loop[apex], loop[(apex + i) % n], loop[(apex + i + 1) % n])
                for i in range(1, n - 1)
            )
            continue
        centre = 12 + len(centres)
        centres.append(loop)
        triangles.extend((centre, loop[i], loop[(i + 1) % n]) for i in range(n))
    return triangles, centres


def _ambiguous_faces(case: int) -> list[int]:
    high = [(case >> c) & 1 for c in range(8)]
    return [
        f
        for f, (cycle, _) in enumerate(_FACES)
        if high[cycle[0]] == high[cycle[2]] != high[cycle[1]] == high[cycle[3]]
    ]


class _Table:
    """Every cell's triangles and centres by its key, ``case * 64 +
    connected``: for key ``k``, ``triangles[k]`` an array of slot triples
    and ``centres[k]`` one row a centre, the share of each edge's vertex in
    it (:func:`_cell`). Built once, by the first mesh made (:func:`_table`).
    """

    def __init__(self) -> None:
        self.triangles: dict[int, np.ndarray] = {}
        self.centres: dict[int, np.ndarray] = {}
        for case in range(1, 255):
            faces = _ambiguous_faces(case)
            for settling in range(1 << len(faces)):
                connected = sum(
                    1 << f for i, f in enumerate(faces) if (settling >> i) & 1
                )
                key = case * 64 + connected
                triangles, centres = _cell(case, connected)
                self.triangles[key] = np.array(triangles, dtype=np.int64)
                shares = np.zeros((len(centres), 12))
                for row, loop in enumerate(centres):
                    shares[row, loop] = 1 / len(loop)
                self.centres[key] = shares


_TABLE: _Table | None = None


def _table() -> _Table:
    global _TABLE
    if _TABLE is None:
        _TABLE = _Table()
    return _TABLE


def _joined(g: np.ndarray, axis: int) -> np.ndarray:
    """For each face of the grid of values ``g`` (the samples less the
    level) across ``axis``: whether it is ambiguous and its corners above
    are joined across it, by the asymptotic decider. Each face is decided
    once, from its corners in one order, for both cells it bounds.
    """
    a, b = [k for k in range(3) if k != axis]

    def corner(da: int, db: int) -> np.ndarray:
        index: list[slice] = [slice(None)] * 3
        index[a] = slice(da, g.shape[a] - 1 + da)
        index[b] = slice(db, g.shape[b] - 1 + db)
        return g[tuple(index)]

    g0, g1, g2, g3 = corner(0, 0), corner(1, 0), corner(1, 1), corner(0, 1)
    h0, h1, h2, h3 = g0 > 0, g1 > 0, g2 > 0, g3 > 0
    ambiguous = (h0 == h2) & (h1 == h3) & (h0 != h1)
    # The bilinear saddle's value, g0 g2 - g1 g3 over g0 + g2 - g1 - g3,
    # whose denominator's sign is that of g0 on an ambiguous face.
    saddle = g0 * g2 - g1 * g3
    return ambiguous & np.where(h0, saddle > 0, saddle < 0)


def marching_cubes(
    samples: Any, level: float, *, origin: Any, spacing: Any
) -> tuple[np.ndarray, np.ndarray]:
    """The mesh of the surface where the samples take the value ``level``.

    ``samples`` is a grid of values, shape ``(nx, ny, nz)``, sample
    ``[i, j, k]`` taken at ``origin + (i, j, k) * spacing`` (``spacing`` one
    number or three). A sample above the level is inside; one vertex sits on
    each grid edge whose ends are on two sides, where the level crosses the
    line between them, the vertices in the order of their edges: along x,
    then y, then z, each in the grid's order. A cell whose surface runs
    through ambiguous faces in a loop that no fan over the loop's own
    vertices closes against its neighbours adds one vertex at the loop's
    centre, after all of those, so not every vertex is on a grid edge: a
    second field shown on the surface (a colour by value) is sampled at the
    vertex positions, not read off the grid's edges. Where the level passes
    exactly through a sample, the crossings of the edges that meet there are
    one vertex, at the sample; the triangles that collapse onto it go, and
    the rest keep their order. A level set that does not reach the grid's
    border gives a closed mesh. Triangles face towards greater values.
    """
    values = _finite(samples, "samples")
    if values.ndim != 3 or min(values.shape) < 2:
        raise ValueError(
            f"samples must be a grid of shape (nx, ny, nz), each at least 2,"
            f" not {values.shape}"
        )
    start = _vector(origin, "origin")
    step = np.broadcast_to(_finite(spacing, "spacing"), (3,)).astype(np.float64)
    if not (step > 0).all():
        raise ValueError(f"spacing must be positive, not {spacing}")
    g = values - float(level)
    if not np.isfinite(g).all():
        raise ValueError("level must be finite")
    high = g > 0
    nx, ny, nz = g.shape

    # One vertex per cut edge: those along x, then y, then z, each in order.
    ids: list[np.ndarray] = []
    places: list[np.ndarray] = []
    total = 0
    at_sample = False
    for axis in range(3):
        ahead: list[slice] = [slice(None)] * 3
        behind: list[slice] = [slice(None)] * 3
        ahead[axis], behind[axis] = slice(None, -1), slice(1, None)
        ga, gb = g[tuple(ahead)], g[tuple(behind)]
        cut = high[tuple(ahead)] != high[tuple(behind)]
        number = np.full(cut.shape, -1, dtype=np.int64)
        count = int(cut.sum())
        number[cut] = np.arange(total, total + count)
        total += count
        ids.append(number)
        at = np.argwhere(cut).astype(np.float64)
        t = ga[cut] / (ga[cut] - gb[cut])
        at_sample = at_sample or bool(((t == 0) | (t == 1)).any())
        at[:, axis] += t
        places.append(start + at * step)
    if total == 0:
        return _empty()
    vertices = np.concatenate(places)

    case = np.zeros((nx - 1, ny - 1, nz - 1), dtype=np.int64)
    for c, (dx, dy, dz) in enumerate(_CORNERS):
        case |= (
            high[dx : nx - 1 + dx, dy : ny - 1 + dy, dz : nz - 1 + dz].astype(np.int64)
            << c
        )
    active = (case != 0) & (case != 255)
    cells = np.argwhere(active)
    i, j, k = cells.T

    ztie, ytie, xtie = _joined(g, 2), _joined(g, 1), _joined(g, 0)
    connected = (
        ztie[i, j, k].astype(np.int64)
        | ztie[i, j, k + 1] << 1
        | ytie[i, j, k] << 2
        | ytie[i, j + 1, k] << 3
        | xtie[i, j, k] << 4
        | xtie[i + 1, j, k] << 5
    )
    keys = case[active] * 64 + connected

    ex, ey, ez = ids
    edges = np.stack(
        [
            ex[i, j, k],
            ey[i + 1, j, k],
            ex[i, j + 1, k],
            ey[i, j, k],
            ex[i, j, k + 1],
            ey[i + 1, j, k + 1],
            ex[i, j + 1, k + 1],
            ey[i, j, k + 1],
            ez[i, j, k],
            ez[i + 1, j, k],
            ez[i + 1, j + 1, k],
            ez[i, j + 1, k],
        ],
        axis=1,
    )
    table = _table()
    order = np.argsort(keys, kind="stable")
    distinct, starts = np.unique(keys[order], return_index=True)
    ends = np.append(starts[1:], len(order))
    made: list[np.ndarray] = []
    made_cells: list[np.ndarray] = []
    added: list[np.ndarray] = []
    for key, s, e in zip(distinct.tolist(), starts, ends, strict=True):
        local, shares = table.triangles[key], table.centres[key]
        these = order[s:e]
        slots = edges[these]
        if len(shares):
            # A centre's vertex: the mean of its loop's, one per cell.
            numbers = total + np.arange(len(these) * len(shares))
            total += len(numbers)
            added.append(
                np.einsum("ce,nek->nck", shares, vertices[slots]).reshape(-1, 3)
            )
            slots = np.concatenate([slots, numbers.reshape(len(these), -1)], axis=1)
        made.append(slots[:, local].reshape(-1, 3))
        made_cells.append(np.repeat(these, len(local)))
    if added:
        vertices = np.concatenate([vertices, *added])
    triangles = np.concatenate(made)
    # In the order of the cells, each cell's triangles as the table lists them.
    triangles = triangles[np.argsort(np.concatenate(made_cells), kind="stable")]
    if at_sample:
        return _welded(vertices, triangles)
    return vertices, triangles.astype(np.uint32)


def _welded(
    vertices: np.ndarray, triangles: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The surface of marching cubes where the level passes exactly through
    samples: the crossings on the edges that meet at such a sample are one
    point, the sample's, and so one vertex (as is a loop's centre that falls
    on it); the triangles that collapse are dropped, as are two that come to
    span the same three vertices facing apart (a fold of no area).
    """
    _, first, inverse = np.unique(
        vertices, axis=0, return_index=True, return_inverse=True
    )
    triangles = first[inverse.reshape(-1)][triangles]
    a, b, c = triangles.T
    triangles = triangles[(a != b) & (b != c) & (c != a)]
    # Each triangle turned to start at its least vertex: a triangle and its
    # reverse are then one row read forwards and one with its last two
    # swapped.
    shift = (np.argmin(triangles, axis=1)[:, None] + np.arange(3)) % 3
    turned = triangles[np.arange(len(triangles))[:, None], shift].tolist()
    open_: dict[tuple[int, ...], list[int]] = {}
    kept = np.ones(len(triangles), dtype=bool)
    for n, (p, q, r) in enumerate(turned):
        partners = open_.get((p, r, q))
        if partners:
            kept[partners.pop()] = kept[n] = False
        else:
            open_.setdefault((p, q, r), []).append(n)
    return _compact(vertices, triangles[kept])
