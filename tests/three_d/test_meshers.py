"""The meshers: pure functions from samples to vertices and triangles.

Each welds (one vertex per grid point, per cut edge, or per sample the
level passes exactly through), so a closed surface
comes out closed: every edge between two of its vertices is the side of
exactly two triangles, once in each direction, and its Euler characteristic
is the surface's.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from arachne.mobject.three_d.meshers import grid_mesh, marching_cubes, revolve

TAU = 2 * np.pi


def edge_uses(triangles: np.ndarray) -> Counter:
    """How many triangles each undirected edge is a side of."""
    found: Counter = Counter()
    for a, b, c in triangles.tolist():
        for p, q in ((a, b), (b, c), (c, a)):
            found[(min(p, q), max(p, q))] += 1
    return found


def directed_edges(triangles: np.ndarray) -> Counter:
    found: Counter = Counter()
    for a, b, c in triangles.tolist():
        for p, q in ((a, b), (b, c), (c, a)):
            found[(p, q)] += 1
    return found


def assert_closed(vertices: np.ndarray, triangles: np.ndarray, euler: int) -> None:
    """Closed, consistently oriented, every vertex used, of Euler
    characteristic ``euler``.
    """
    assert triangles.dtype == np.uint32
    assert triangles.shape[1:] == (3,)
    assert vertices.dtype == np.float64
    assert vertices.shape[1:] == (3,)
    uses = edge_uses(triangles)
    assert set(uses.values()) == {2}, "a closed surface has no boundary edge"
    assert set(directed_edges(triangles).values()) == {1}, "oriented alike"
    assert set(np.unique(triangles)) == set(range(len(vertices)))
    assert len(vertices) - len(uses) + len(triangles) == euler


def areas(vertices: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    return np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2


def signed_volume(vertices: np.ndarray, triangles: np.ndarray) -> float:
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def sphere_grid(nu: int, nv: int, radius: float = 1.0) -> np.ndarray:
    theta = np.linspace(0, np.pi, nu)[:, None]
    phi = np.linspace(0, TAU, nv)[None, :]
    return radius * np.stack(
        [
            np.sin(theta) * np.cos(phi),
            np.sin(theta) * np.sin(phi),
            np.cos(theta) * np.ones_like(phi),
        ],
        axis=-1,
    )


# ── grid_mesh ────────────────────────────────────────────────────────────────


def test_an_open_grid_is_two_triangles_per_cell_over_its_points():
    u, v = np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 2, 3), indexing="ij")
    points = np.stack([u, v, np.zeros_like(u)], axis=-1)
    vertices, triangles = grid_mesh(points)
    assert np.array_equal(vertices, points.reshape(-1, 3))
    assert len(triangles) == 2 * 3 * 2
    boundary = [edge for edge, n in edge_uses(triangles).items() if n == 1]
    assert len(boundary) == 2 * (3 + 2)
    assert set(directed_edges(triangles).values()) == {1}
    # Ordered so that the normal is d/du x d/dv: here +z.
    a, b, c = (vertices[triangles[:, i]] for i in range(3))
    assert (np.cross(b - a, c - a)[:, 2] > 0).all()


def test_a_torus_closed_both_ways_has_no_boundary_edge():
    u = np.linspace(0, TAU, 17)[:, None]
    v = np.linspace(0, TAU, 9)[None, :]
    points = np.stack(
        [
            (2 + np.cos(v)) * np.cos(u),
            (2 + np.cos(v)) * np.sin(u),
            np.sin(v) * np.ones_like(u),
        ],
        axis=-1,
    )
    vertices, triangles = grid_mesh(points, closed=(True, True))
    assert len(vertices) == 16 * 8
    assert_closed(vertices, triangles, euler=0)


def test_a_sphere_welds_its_seam_and_makes_each_pole_one_vertex():
    vertices, triangles = grid_mesh(sphere_grid(9, 17), closed=(False, True))
    assert len(vertices) == 7 * 16 + 2
    assert_closed(vertices, triangles, euler=2)
    # d/dtheta x d/dphi points outwards on this sphere.
    assert signed_volume(vertices, triangles) > 0
    assert np.allclose(np.linalg.norm(vertices, axis=1), 1.0)


def test_a_closed_direction_whose_ends_differ_is_refused():
    u, v = np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 1, 3), indexing="ij")
    points = np.stack([u, v, np.zeros_like(u)], axis=-1)
    with pytest.raises(ValueError, match="closed"):
        grid_mesh(points, closed=(True, False))


def test_a_closed_direction_of_too_few_rows_is_refused_by_name():
    # Three rows, the last the first: two apart, which close on nothing.
    phi = np.linspace(0, TAU, 3)
    ring = np.stack([np.cos(phi), np.sin(phi), np.zeros_like(phi)], axis=-1)
    points = np.stack([ring, ring + [0, 0, 1]], axis=1)
    with pytest.raises(ValueError, match="at least 4 rows"):
        grid_mesh(points, closed=(True, False))


@pytest.mark.parametrize("height", [0.0, 1e6], ids=["at-origin", "far-up-z"])
def test_only_roundoff_is_welded_so_a_thin_patch_keeps_its_triangles(height):
    # Far along z alone, the patch is as thin on y as it was: roundoff is
    # judged on each axis by that axis's own coordinates.
    u, v = np.meshgrid([0.0, 2.0], [0.0, 2e-10], indexing="ij")
    points = np.stack([u, v, np.full_like(u, height)], axis=-1)
    vertices, triangles = grid_mesh(points)
    assert len(vertices) == 4
    assert len(triangles) == 2
    assert (areas(vertices, triangles) > 0).all()


@pytest.mark.parametrize(
    "points",
    [np.zeros((3, 3)), np.zeros((1, 4, 3)), np.full((2, 2, 3), np.nan)],
    ids=["not-a-grid", "one-row", "not-finite"],
)
def test_a_grid_that_is_not_one_is_refused(points):
    with pytest.raises(ValueError):
        grid_mesh(points)


# ── revolve ──────────────────────────────────────────────────────────────────


def test_a_half_circle_turned_once_is_a_closed_sphere():
    t = np.linspace(-np.pi / 2, np.pi / 2, 9)
    profile = np.stack([np.cos(t), np.zeros_like(t), np.sin(t)], axis=-1)
    vertices, triangles = revolve(profile, axis=[0, 0, 1], angle=TAU, segments=16)
    assert len(vertices) == 7 * 16 + 2
    assert_closed(vertices, triangles, euler=2)
    assert signed_volume(vertices, triangles) > 0
    assert np.allclose(np.linalg.norm(vertices, axis=1), 1.0)


def test_a_line_turned_part_way_is_an_open_band_on_its_circle():
    profile = np.array([[1.0, 0, 0], [1.0, 0, 1], [1.0, 0, 2]])
    vertices, triangles = revolve(profile, axis=[0, 0, 2], angle=np.pi / 2, segments=4)
    assert len(vertices) == 5 * 3
    assert np.allclose(np.hypot(vertices[:, 0], vertices[:, 1]), 1.0)
    # The last column is the profile turned a quarter, counterclockwise
    # about +z.
    assert np.allclose(vertices[-3:], [[0, 1, 0], [0, 1, 1], [0, 1, 2]], atol=1e-12)
    assert 1 in edge_uses(triangles).values()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"axis": [0, 0, 0], "angle": TAU, "segments": 8},
        {"axis": [0, 0, 1], "angle": TAU, "segments": 0},
        {"axis": [0, 0, 1], "angle": 7.0, "segments": 8},
        {"axis": [0, 0, 1], "angle": TAU, "segments": 2},
    ],
    ids=["no-axis", "no-segments", "past-a-turn", "too-few-for-a-turn"],
)
def test_a_revolution_that_is_not_one_is_refused(kwargs):
    with pytest.raises(ValueError, match="."):
        revolve(np.array([[1.0, 0, 0], [1.0, 0, 1]]), **kwargs)


def test_a_whole_turn_of_too_few_segments_says_so():
    with pytest.raises(ValueError, match="at least 3 for a whole turn"):
        revolve(
            np.array([[1.0, 0, 0], [1.0, 0, 1]]), axis=[0, 0, 1], angle=TAU, segments=2
        )


# ── marching_cubes ───────────────────────────────────────────────────────────


def sphere_samples(n: int, radius: float, extent: float = 1.5):
    """``x^2 + y^2 + z^2`` on an ``n``-point grid per axis over
    ``[-extent, extent]``, with its origin and spacing.
    """
    axis = np.linspace(-extent, extent, n)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    spacing = axis[1] - axis[0]
    return x**2 + y**2 + z**2, np.array([-extent] * 3), spacing


def test_an_implicit_sphere_is_closed_and_every_vertex_lies_within_half_a_cell():
    radius = 1.0
    samples, origin, spacing = sphere_samples(24, radius)
    vertices, triangles = marching_cubes(
        samples, radius**2, origin=origin, spacing=spacing
    )
    assert len(triangles) > 500
    assert_closed(vertices, triangles, euler=2)
    distance = np.abs(np.linalg.norm(vertices, axis=1) - radius)
    assert distance.max() <= spacing / 2
    # Oriented towards greater values: outwards here.
    volume = signed_volume(vertices, triangles)
    assert volume == pytest.approx(4 / 3 * np.pi * radius**3, rel=0.05)


def test_a_torus_level_set_has_euler_characteristic_zero():
    axis = np.linspace(-3.2, 3.2, 33)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    samples = (np.hypot(x, y) - 2) ** 2 + z**2
    vertices, triangles = marching_cubes(
        samples, 0.5**2, origin=(-3.2, -3.2, -3.2), spacing=axis[1] - axis[0]
    )
    assert_closed(vertices, triangles, euler=0)


@pytest.mark.parametrize("seed", range(12))
def test_ambiguous_cells_close_on_both_sides_of_every_face(seed):
    """Noise inside a grid whose border is below the level: a surface with
    every ambiguous face and cell, which the shared faces' one decision
    closes whatever the cells around them hold.
    """
    rng = np.random.default_rng(seed)
    samples = rng.normal(size=(9, 8, 7))
    samples[[0, -1], :, :] = samples[:, [0, -1], :] = samples[:, :, [0, -1]] = -5.0
    vertices, triangles = marching_cubes(
        samples, 0.0, origin=(0.0, 0.0, 0.0), spacing=(1.0, 0.5, 2.0)
    )
    assert len(triangles) > 0
    uses = edge_uses(triangles)
    assert set(uses.values()) == {2}
    assert set(directed_edges(triangles).values()) == {1}
    # A vertex on each grid edge whose ends straddle the level, and one
    # inside a cell for each loop no fan over its own vertices closes.
    cells = vertices / np.array([1.0, 0.5, 2.0])
    off_grid = np.sum(np.abs(cells - np.round(cells)) > 1e-9, axis=1)
    above = samples > 0.0
    cut = sum(
        int(np.count_nonzero(np.diff(above.astype(np.int8), axis=k))) for k in range(3)
    )
    assert np.count_nonzero(off_grid <= 1) == cut
    assert (off_grid[cut:] == 3).all()


def test_one_vertex_per_cut_edge():
    samples, origin, spacing = sphere_samples(12, 1.0)
    vertices, _ = marching_cubes(samples, 1.0, origin=origin, spacing=spacing)
    inside = samples > 1.0
    cut = sum(
        int(np.count_nonzero(np.diff(inside.astype(np.int8), axis=k))) for k in range(3)
    )
    assert len(vertices) == cut
    assert len(np.unique(vertices.round(12), axis=0)) == cut


def integer_sphere(radius_squared: int, extent: int):
    """``x^2 + y^2 + z^2`` on the integer grid over ``[-extent, extent]``,
    with its origin: a level ``radius_squared`` passes exactly through
    samples.
    """
    axis = np.arange(-extent, extent + 1.0)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    return x**2 + y**2 + z**2, np.full(3, -float(extent))


@pytest.mark.parametrize(("radius_squared", "extent"), [(1, 2), (2, 2), (3, 2), (4, 3)])
@pytest.mark.parametrize("sign", [1, -1], ids=["outside-high", "inside-high"])
def test_a_level_through_samples_is_one_vertex_there_and_closed(
    radius_squared, extent, sign
):
    samples, origin = integer_sphere(radius_squared, extent)
    vertices, triangles = marching_cubes(
        sign * samples, sign * radius_squared, origin=origin, spacing=1.0
    )
    assert_closed(vertices, triangles, euler=2)
    assert (areas(vertices, triangles) > 1e-9).all()
    assert len(np.unique(vertices, axis=0)) == len(vertices)
    assert np.allclose(
        np.linalg.norm(vertices, axis=1), np.sqrt(radius_squared), atol=0.5
    )
    # Facing towards greater values: outwards where they grow outwards.
    assert sign * signed_volume(vertices, triangles) > 0
    if radius_squared == 1:
        # Only the six samples on the axes are on the level: an octahedron.
        assert len(vertices) == 6
        assert len(triangles) == 8
        assert sorted(map(tuple, np.abs(vertices).round(12).tolist())) == sorted(
            [(1.0, 0.0, 0.0)] * 2 + [(0.0, 1.0, 0.0)] * 2 + [(0.0, 0.0, 1.0)] * 2
        )


@pytest.mark.parametrize("seed", range(6))
def test_a_level_through_many_samples_leaves_no_boundary_or_collapsed_face(seed):
    """Samples of -1, 0 and 1 inside a border below the level: every
    crossing at a sample is one vertex, and no collapsed triangle or fold of
    two facing apart is left. Where two blobs touch at a sample the surface
    meets itself there, so an edge may be a side of four triangles, but
    every edge is a side as often in one direction as in the other.
    """
    rng = np.random.default_rng(seed)
    samples = -np.ones((7, 7, 7))
    samples[1:-1, 1:-1, 1:-1] = rng.integers(-1, 2, size=(5, 5, 5))
    vertices, triangles = marching_cubes(samples, 0.0, origin=(0, 0, 0), spacing=1.0)
    assert len(triangles)
    directed = directed_edges(triangles)
    assert all(directed[(q, p)] == n for (p, q), n in directed.items())
    assert (areas(vertices, triangles) > 1e-9).all()
    assert len(np.unique(vertices, axis=0)) == len(vertices)
    assert set(np.unique(triangles)) == set(range(len(vertices)))


def test_a_level_nothing_crosses_gives_an_empty_mesh():
    vertices, triangles = marching_cubes(
        np.zeros((3, 3, 3)), 1.0, origin=(0, 0, 0), spacing=1.0
    )
    assert vertices.shape == (0, 3)
    assert vertices.dtype == np.float64
    assert triangles.shape == (0, 3)
    assert triangles.dtype == np.uint32


@pytest.mark.parametrize(
    ("samples", "kwargs"),
    [
        (np.zeros((3, 3)), {"origin": (0, 0, 0), "spacing": 1.0}),
        (np.zeros((1, 3, 3)), {"origin": (0, 0, 0), "spacing": 1.0}),
        (np.full((2, 2, 2), np.nan), {"origin": (0, 0, 0), "spacing": 1.0}),
        (np.zeros((2, 2, 2)), {"origin": (0, 0), "spacing": 1.0}),
        (np.zeros((2, 2, 2)), {"origin": (0, 0, 0), "spacing": 0.0}),
    ],
    ids=["two-axes", "one-plane", "not-finite", "short-origin", "no-spacing"],
)
def test_samples_that_are_not_a_grid_are_refused(samples, kwargs):
    with pytest.raises(ValueError):
        marching_cubes(samples, 0.0, **kwargs)
