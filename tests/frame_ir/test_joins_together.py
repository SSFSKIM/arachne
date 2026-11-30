"""A view that moves decides the joins of the paths of one cubic together.

Cairo joins a path of one cubic only where it closes it (:mod:`.joins`): a
view that leaves its two ends apart once rounded decides it none, which one
array operation finds for every such path a stream holds
(:func:`.canonical.joinless`). The batching (:class:`.Instancing`) and the
snap (:class:`.Canonical`) ask the rest one by one, as they asked every path
before: each test below draws a stream both ways, the per-path pass put back
by overriding the two methods that decide (:func:`_alone`), and finds the
same deltas, byte for byte, and the same frames, with fewer paths asked.
"""

from __future__ import annotations

import contextlib
from fractions import Fraction

import numpy as np
import pytest

from arachne import (
    DOWN,
    LEFT,
    RIGHT,
    UP,
    ArrowVectorField,
    Circle,
    Line,
    Square,
    VMobject,
    tempconfig,
)
from arachne.camera.three_d_camera import ThreeDCamera
from arachne.frame_ir import canonical
from arachne.frame_ir.canonical import Canonical, path_joins
from arachne.frame_ir.extract import view_values
from arachne.frame_ir.instancing import Instancing

from .test_instancing import SMALL, _digest


def _every_leaf_alone(self):
    """The batching's per-leaf pass: each leaf (a slot's first part, read as
    one) asked for its joins on its own.
    """
    return {
        slot
        for _, slot, part in self._in.order
        if part == 0
        and self._reading(self._in.records[slot]) is not None
        and self._needs_joins(self._in.records[slot])
    }


def _every_path_alone(self, records):
    """The snap's per-path pass: each record's joins decided on its own."""
    return {slot: self._joins(record) for slot, record in records}


@contextlib.contextmanager
def _asked(alone: bool):
    """Within: every :func:`.canonical.path_joins` call, with the points it
    was handed and the view; ``alone``, with every path's joins decided on
    its own, as before they were decided together.
    """
    calls: list[tuple[np.ndarray, dict]] = []
    real = canonical.path_joins

    def counted(fields, points, view):
        calls.append((np.array(points), view))
        return real(fields, points, view)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(canonical, "path_joins", counted)
        if alone:
            patch.setattr(
                Instancing, "_joins_through", _every_leaf_alone, raising=False
            )
            patch.setattr(Canonical, "_joins_of", _every_path_alone, raising=False)
        yield calls


def _benchmark_field(side: int = 6):
    """The scale benchmark's arrow field (``benchmarks/scale/scenes.py``),
    ``side`` arrows a row.
    """
    return ArrowVectorField(
        lambda p: np.array([np.sin(p[1]) + 0.3, np.cos(p[0]), 0.0]) * 0.5,
        x_range=[-6.5, 6.5, 13.0 / (side - 1)],
        y_range=[-3.6, 3.6, 7.2 / (side - 1)],
    )


def _end_on():
    """A path of one cubic whose ends are one point seen straight down the
    camera's axis, and apart once the camera tilts: closed there, at a
    closing join that turns about 174 degrees, which Cairo's decision carries.
    """
    path = VMobject(stroke_width=7)
    path.set_points(
        np.array([[0.0, 0, 0], [1.0, 0.05, 0.2], [1.0, -0.05, 0.3], [0.0, 0, 0.5]])
    )
    return path


def _scenes():
    """Each scene: its mobjects and the camera's ``(phi, theta)``, frame by
    frame. Frames that move the camera alone are view-only.
    """
    field = _benchmark_field()
    small = _benchmark_field(4)
    lone = [Circle().shift(2 * LEFT), Square(1.5).shift(2 * RIGHT)]
    lines = [Line(LEFT, UP), Line(DOWN, 2 * RIGHT)]
    end_on = _end_on()
    turn = [-np.pi / 2 + 0.01 * k for k in range(4)]
    return {
        # The benchmark's orbit: a tilted camera turning about the field.
        "benchmark arrows": [([field], (1.05, t)) for t in turn],
        # Arrows that batch beside paths that cannot, one of one cubic whose
        # joins the view moves; the stream changes as the view moves.
        "mixed": [
            ([small, *lone, *lines, end_on], (0.0, turn[0])),
            ([small, *lone, *lines, end_on], (0.4, turn[1])),
            ([small, *lone, *lines, end_on], (0.4, turn[2])),
            ([small, *lines, end_on], (0.8, turn[3])),
        ],
        # A camera tilting back over the end-on path: its joins return.
        "view only": [([small, end_on], (phi, turn[0])) for phi in (0.6, 0.3, 0.0)],
    }


def _built(scene: str):
    """``scene``'s frames, its mobjects made once: drawn twice, the same
    mobjects are the same objects of the stream.
    """
    with tempconfig(SMALL):
        return _scenes()[scene]


def _drawn(frames, *, alone: bool, instancing: bool = True):
    """The frames the core draws of a scene's ``frames`` (:func:`_built`),
    the deltas it was handed, and the path_joins calls made; ``alone``, with
    the per-path pass.
    """
    pytest.importorskip("arachne_core")
    from arachne.frame_ir.core_painter import CorePainter

    with _asked(alone) as calls, tempconfig(SMALL):
        camera = ThreeDCamera()
        painter = CorePainter(keep=True, instancing=instancing)
        drawn = []
        for index, (mobjects, (phi, theta)) in enumerate(frames):
            camera.set_phi(phi)
            camera.set_theta(theta)
            groups = [("moving", mobjects)]
            drawn.append(painter.paint(camera, groups, t=Fraction(index, 15)).copy())
    return drawn, painter.deltas, calls


def _same(a, b):
    """Two drawings of one scene: their frames, and the bytes the core was
    handed for each (``CorePainter.draw``'s), byte for byte. Where the bytes
    differ, the deltas' fields say where first.
    """
    (frames_a, deltas_a, _), (frames_b, deltas_b, _) = a, b
    assert len(frames_a) == len(frames_b)
    for x, y in zip(frames_a, frames_b, strict=True):
        assert np.array_equal(x, y)
    assert len(deltas_a) == len(deltas_b)
    for x, y in zip(deltas_a, deltas_b, strict=True):
        if x.to_core().to_bytes() != y.to_core().to_bytes():
            assert _digest(x) == _digest(y)
        assert x.to_core().to_bytes() == y.to_core().to_bytes()


@pytest.mark.parametrize("instancing_on", [True, False], ids=["batched", "unbatched"])
def test_the_benchmark_orbit_decides_no_arrow_s_joins_alone(instancing_on):
    """Under the benchmark's orbit every arrow's joins are decided on each
    view: batched, by the batching for each leaf it may run; unbatched, by
    the snap for each path it holds. Together, none is asked alone, and the
    core is handed the same deltas and draws the same frames.
    """
    scene = _built("benchmark arrows")
    together = _drawn(scene, alone=False, instancing=instancing_on)
    alone = _drawn(scene, alone=True, instancing=instancing_on)
    _same(together, alone)
    frames = len(scene)
    leaves = 2 * len(scene[0][0][0].submobjects)
    # Before: every leaf, a shaft and a tip an arrow, asked each frame.
    assert len(alone[2]) == frames * leaves
    assert together[2] == []


def test_a_mixed_stream_asks_alone_only_the_paths_that_may_join():
    """Arrows that batch, shapes of several cubics that cannot, lines of
    one cubic, and one path of one cubic seen end-on and then not: the
    paths of several cubics are asked alone, and of the paths of one cubic
    only the end-on one, in the frame it is end-on. Its joins come and go
    as the view moves, the same either way.
    """
    scene = _built("mixed")
    together = _drawn(scene, alone=False)
    alone = _drawn(scene, alone=True)
    _same(together, alone)
    end_on = _end_on().points
    one_cubic = [points for points, _ in together[2] if len(points) == 4]
    assert one_cubic
    assert all(np.array_equal(points, end_on) for points in one_cubic)
    # The end-on path is asked in the first frame only, the one end-on.
    assert all(view["phi"] == 0.0 for points, view in together[2] if len(points) == 4)
    # Before, the lines and the arrows' shafts were asked alone too.
    assert sum(len(points) == 4 for points, _ in alone[2]) > 4 * len(one_cubic)
    assert any(len(points) > 4 for points, _ in together[2])
    # The end-on path's joins are carried, then not.
    carried = [
        "joins" in record.fields
        for delta in together[1]
        for _, record in delta.set
        if record.kind == "path" and record.fields.get("stroke_width") == 7
    ]
    assert carried[0]
    assert not carried[-1]


def test_a_view_only_frame_that_brings_a_join_back_sets_it_again_either_way():
    """The camera tilts back over the end-on path, moving the view alone:
    apart, then end-on, its joins decided together and then alone, and set
    again as the per-path pass sets them.
    """
    scene = _built("view only")
    together = _drawn(scene, alone=False)
    alone = _drawn(scene, alone=True)
    _same(together, alone)
    carried = [
        "joins" in record.fields
        for delta in together[1]
        for _, record in delta.set
        if record.kind == "path" and record.fields.get("stroke_width") == 7
    ]
    assert carried[0] is False
    assert carried[-1] is True
    # Only the end-on path is asked alone, and only in the frame it is end-on.
    assert together[2]
    assert all(len(points) == 4 for points, _ in together[2])
    assert all(view["phi"] == 0.0 for _, view in together[2])


# The bound itself.


def _view(**more):
    """A 3D view of a camera made with ``more`` (``phi``, ``theta`` and the
    rest; CE's defaults elsewhere, its turn at none).
    """
    with tempconfig(SMALL):
        camera = ThreeDCamera(**more)
        values = view_values(camera, "three_d")
    return {
        **values,
        "camera": "three_d",
        "mapping_centre": tuple(values["frame_center"]),
        "background": (0.0, 0.0, 0.0, 1.0),
    }


_FLAT = {
    "pixel_width": 192,
    "pixel_height": 108,
    "frame_width": 14.222222222222221,
    "frame_height": 8.0,
    "frame_center": (0.0, 0.0, 0.0),
    "mapping_centre": (0.0, 0.0, 0.0),
    "cairo_line_width_multiple": 0.01,
    "use_z_index": True,
    "background": (0.0, 0.0, 0.0, 1.0),
    "camera": "flat",
}

_FIELDS = {"stroke": np.ones((1, 4)), "stroke_width": 4.0, "joint": "auto"}


def _views():
    return {
        "flat": _FLAT,
        "flat, panned": dict(
            _FLAT, frame_center=(0.3, -0.2, 0.0), mapping_centre=(0.3, -0.2, 0.0)
        ),
        "top": _view(),
        "tilted": _view(phi=1.05, theta=-1.2),
        "zoomed": _view(phi=0.7, theta=0.4, gamma=0.3, zoom=3.0),
        "exponential": _view(phi=1.2, theta=2.0, exponential_projection=True),
        "close": _view(phi=0.5, theta=0.1, focal_distance=2.0),
    }


def _cubics(rng, n: int) -> np.ndarray:
    """``n`` paths of one cubic: sharp loops whose last point is their first,
    or a hair from it, or a pixel or more; some reaching past the camera.
    """
    start = rng.normal(0.0, 2.5, (n, 3))
    out = rng.normal(0.0, 1.0, (n, 3))
    side = rng.normal(0.0, 0.05, (n, 3))
    gap = rng.normal(0.0, 1.0, (n, 3))
    scale = rng.choice([0.0, 1e-9, 1e-5, 3e-4, 1e-3, 0.05, 1.0], size=(n, 1))
    end = start + gap * scale
    points = np.stack([start, start + out + side, end + out - side, end], axis=1)
    # Some far along the camera's axis: near its plane, or behind it.
    far = rng.random(n) < 0.1
    points[far, :, 2] += rng.choice([1.9, 19.9, 25.0], size=(far.sum(), 1))
    return points


@pytest.mark.parametrize("name", sorted(_views()))
def test_a_path_of_one_cubic_decided_joinless_is_decided_none_alone(name):
    """Of many paths of one cubic through a view, closed, nearly closed and
    open, flat and placed, near the camera's plane and past it: every one the
    bound decides joinless, :func:`path_joins` decides none; many loops
    whose ends lie a hair apart it decides some; and most paths whose ends
    lie apart the bound decides joinless.
    """
    from arachne.frame_ir.canonical import joinless

    view = _views()[name]
    paths = _cubics(np.random.default_rng(sum(map(ord, name))), 4000)
    together = joinless(paths[:, [0, 3]], view)
    alone = [path_joins(_FIELDS, points, view) for points in paths]
    assert not any(t and a is not None for t, a in zip(together, alone, strict=True))
    assert sum(a is not None for a in alone) > 100
    apart = np.abs(paths[:, 0] - paths[:, 3]).max(axis=1) > 0.04
    assert together[apart].mean() > 0.5


def test_the_bound_places_every_path_s_ends_in_one_call(monkeypatch):
    """One array operation over every path: the camera places the ends of
    all of them at once, and no path is handed to :func:`path_joins`.
    """
    from arachne.frame_ir.canonical import joinless

    sizes: list[int] = []
    real = ThreeDCamera.project_points

    def counted(self, points):
        sizes.append(len(points))
        return real(self, points)

    monkeypatch.setattr(ThreeDCamera, "project_points", counted)
    paths = _cubics(np.random.default_rng(3), 50)
    with _asked(alone=False) as calls:
        joinless(paths[:, [0, 3]], _view(phi=1.0))
        joinless(paths[:, [0, 3]], _FLAT)
        assert len(joinless(np.zeros((0, 2, 3)), _FLAT)) == 0
    assert sizes == [100]
    assert calls == []


def _agree(paths: np.ndarray, view) -> np.ndarray:
    """The bound on ``paths`` through ``view``, checked against
    :func:`path_joins` on each: no path it clears is decided some joins.
    """
    from arachne.frame_ir.canonical import joinless

    together = joinless(paths[:, [0, 3]], view)
    with np.errstate(all="ignore"):
        alone = [path_joins(_FIELDS, points, view) for points in paths]
    assert not any(t and a is not None for t, a in zip(together, alone, strict=True))
    return together


def test_the_bound_asks_alone_what_it_cannot_place_or_round_apart():
    """Ends not finite, a cubic whose points are one, ends at a fixed-point
    tie and a unit apart, and an end on the camera's plane or past it: none
    is cleared, each is left to :func:`path_joins`.
    """
    nan, inf = float("nan"), float("inf")
    loop = np.array([[0.0, 0, 0], [1.0, 0.05, 0], [1.0, -0.05, 0], [0.0, 0, 0]])
    # On the flat view a scene unit is 3456 fixed units, the centre at 24576.
    unit = 1 / 3456
    flat = np.stack(
        [
            np.where(np.arange(4)[:, None] == 3, [nan, 0, 0], loop),
            np.where(np.arange(4)[:, None] == 0, [inf, 0, 0], loop),
            np.zeros((4, 3)) + [0.5, 0.5, 0.0],
            # 24576.5 and 24576: one fixed point (the tie goes to even).
            loop + np.where(np.arange(4)[:, None] == 0, [0.5 * unit, 0, 0], 0),
            # A unit apart, and two.
            loop + np.where(np.arange(4)[:, None] == 3, [unit, 0, 0], 0),
            loop + np.where(np.arange(4)[:, None] == 3, [2 * unit, 0, 0], 0),
        ]
    )
    assert not _agree(flat, _FLAT).any()
    # Seen from above, focal distance 20: one end on the camera's plane, one
    # past it, the other end apart by a unit.
    view = _view()
    plane = loop + [0.0, 0.0, 0.0]
    plane[3] = [1.0, 1.0, 20.0]
    past = loop.copy()
    past[3] = [1.0, 1.0, 25.0]
    assert not _agree(np.stack([plane, past]), view).any()


def test_a_projection_scale_rounded_to_the_least_float_is_asked_alone(monkeypatch):
    """CE rounds the projection's scale, factor times zoom, before it scales
    a point: at a zoom of the least float that scale is 1 or 2 of it, and a
    depth one unit in the last place off moves an end at the factor 1.5 from
    one to the other. The bound places the ends in another array, which may
    carry that drift (modelled here): an end-on loop CE closes, at a sharp
    join, then reads apart. Such a scale is not cleared.
    """
    real = ThreeDCamera.project_points

    def drifted(self, points):
        # The ends placed together, their depth one unit in its last place
        # lower.
        if len(points) != 4:
            points = np.array(points)
            depth = self.get_focal_distance() - points[:, 2]
            points[:, 2] -= np.spacing(depth)
        return real(self, points)

    monkeypatch.setattr(ThreeDCamera, "project_points", drifted)
    # Seen from above, the rotation is the identity; the frame is sized so
    # that a scaled point lands pixels from the centre.
    view = _view(focal_distance=3 * 2.0**1021, zoom=5e-324)
    width = 192 * 2.0**-60
    view.update(frame_width=width, frame_height=width * 108 / 192)
    a = 2.0**1020
    path = np.array(
        [
            [a, 0.0, 0.0],
            [a + 2.0**1018, 2.0**1015, 0.0],
            [a + 2.0**1018, -(2.0**1015), 0.0],
            # At depth 2^1021 the factor is 1.5: the scale rounds to twice the
            # least float, which places this end on the first.
            [a / 2, 0.0, 2.0**1021],
        ]
    )
    with np.errstate(all="ignore"):
        assert path_joins(_FIELDS, path, view) is not None
    assert not _agree(path[None], view).any()
