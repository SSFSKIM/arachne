"""Level curves, field lines and displaced objects: what they take, where
their curves are, how they move, and what they report. Nothing here draws
a frame.
"""

from __future__ import annotations

import copy
import math
import warnings
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

from arachne import (
    LEFT,
    RIGHT,
    UP,
    Circle,
    Displaced,
    Dot,
    FieldContours,
    FieldLines,
    Formula,
    Line,
    Packet,
    PlaneWave,
    RadialWave,
    Square,
    T,
    VGroup,
    VMobject,
    X,
    Y,
    cos,
    sin,
    sqrt,
    vec,
)
from arachne.fields import ArraySource, Grid
from arachne.lint.raised import RaisedFinding
from arachne.mobject.fields.contours import level_lines
from arachne.mobject.fields.lines import MAX_STEPS, steps_of, trace
from arachne.quantities import PointProbe, value_at
from arachne.session import Session
from arachne.timeline import admission
from arachne.timeline.keys import value_key
from arachne.timeline.record import IDENTITY_FIELDS, STRUCTURE_FIELDS, _omitted_fields

from . import plane_scenes
from .plane_scenes import PAIR, WAVE, line, row

SCENES = Path(plane_scenes.__file__)
SMALL = {"pixel_width": 96, "pixel_height": 54}


def _open(scene: str, rate: int = 60) -> Session:
    admission.DEMOTED.clear()
    return Session.open(SCENES, scene, config={**SMALL, "frame_rate": rate})


@pytest.fixture(scope="module")
def contours():
    session = _open("Contours")
    yield session
    session.close()


@pytest.fixture(scope="module")
def rows():
    session = _open("Rows", 15)
    yield session
    session.close()


def _ids(session: Session, t=0) -> dict[str, str]:
    return {node.name: node.id for node in session.state_at(t).nodes if node.name}


def _node(session: Session, t, node_id: str):
    return next(node for node in session.state_at(t).nodes if node.id == node_id)


def _query(session: Session, t, node_id, channel, position):
    (found,) = value_at(session.record, F(t), [PointProbe(node_id, channel, position)])
    return found


def _quantities(session: Session, t, node_id: str) -> dict:
    return {q.name: (q.value, q.unit) for q in session.state_at(t).quantities[node_id]}


def _key(mob) -> tuple:
    omit = _omitted_fields(mob) | IDENTITY_FIELDS | STRUCTURE_FIELDS
    return tuple(
        (k, value_key(v)[0]) for k, v in sorted(vars(mob).items()) if k not in omit
    )


def _curves(points: np.ndarray) -> np.ndarray:
    return np.asarray(points).reshape(-1, 4, 3)


# Level curves


def test_levels_keep_their_members_and_ids_while_one_comes_and_goes(contours):
    drawing = _ids(contours)["contours"]
    members = _node(contours, 0, drawing).children
    assert len(members) == 4
    probes = [F(k, 10) for k in range(0, 41)]
    rim_drawn = rim_empty = 0
    for t in probes:
        root = _node(contours, t, drawing)
        assert root.children == members, t
        boxes = [_node(contours, t, member).scene_box for member in members]
        assert all(box is not None for box in boxes), t
        drawn = [b for b in boxes if b[0] != b[2] or b[1] != b[3]]
        empty = [b for b in boxes if b[0] == b[2] and b[1] == b[3]]
        if boxes[3] in empty:
            rim_empty += 1
        else:
            rim_drawn += 1
        union = (
            min(b[0] for b in drawn),
            min(b[1] for b in drawn),
            max(b[2] for b in drawn),
            max(b[3] for b in drawn),
        )
        assert root.scene_box == pytest.approx(union, abs=1e-9), t
        for b in empty:
            assert union[0] - 1e-9 <= b[0] <= union[2] + 1e-9, t
            assert union[1] - 1e-9 <= b[1] <= union[3] + 1e-9, t
    # The level 3.5 went empty and came back through the moves and the fade.
    assert rim_drawn
    assert rim_empty


def test_level_curves_report_their_levels_and_sampling(contours):
    drawing = _ids(contours)["contours"]
    found = _quantities(contours, 1, drawing)
    assert found["field.level"] == ((0.1, 0.5, 1.5, 3.5), "1")
    assert found["field.samples"] == ((24.0, 24.0), "1")
    assert found["field.spacing"][0] == pytest.approx((2 / 23, 2 / 23))


def test_a_level_curve_lies_where_the_samples_read_its_level():
    bowl = Formula(dimension=2, h=X * X + Y * Y)
    drawn = FieldContours(
        bowl, "h", (-2, 2), (-2, 2), levels=[1.0], resolution=(81, 81)
    )
    points = _curves(drawn.submobjects[0].points)[:, 0]
    radii = np.linalg.norm(points[:, :2], axis=1)
    # Linear reading between samples 0.05 apart is within 0.05**2 / 4 of the
    # bowl's own value, which moves the radius by under 0.001.
    assert np.abs(radii - 1).max() < 1e-3


def test_a_level_the_samples_touch_but_never_cross_is_drawn_once():
    # X squared is 0 on the column x = 0 and above it everywhere else.
    sampling = ("contours", -1.0, 1.0, -1.0, 1.0, 5, 4)
    xs = np.linspace(-1, 1, 5)
    touching = np.tile(xs**2, (4, 1))
    (curve,) = level_lines(touching, sampling, 0.0)
    assert np.array_equal(curve[:, 0], np.zeros(4))
    assert sorted(curve[:, 1]) == pytest.approx(np.linspace(-1, 1, 4))
    # A level crossed on a column of samples is drawn there once too.
    (crossed,) = level_lines(np.tile(xs, (4, 1)), sampling, 0.0)
    assert len(crossed) == 4
    assert np.array_equal(crossed[:, 0], np.zeros(4))
    # Inside a region at the level nothing is drawn but its edge.
    flat = np.zeros((4, 5))
    (edge,) = level_lines(flat, sampling, 0.0)
    assert np.allclose(np.abs(edge).max(axis=1), 1.0)
    # The level drawn by FieldContours: the same column.
    drawn = FieldContours(
        Formula(dimension=2, h=X * X),
        "h",
        (-1, 1),
        (-1, 1),
        levels=[0.0],
        resolution=(5, 4),
    )
    points = np.asarray(drawn.submobjects[0].points)
    assert np.abs(points[:, 0]).max() == 0.0
    assert np.ptp(points[:, 1]) == 2.0


def test_a_saddle_is_split_as_the_bilinear_reading_splits_it():
    # Corners 9 (lower left), -4, 1 (upper right), -4: their mean is above 0,
    # the bilinear function's saddle point (13/18, 13/18) below it, so the
    # two corners above are apart and the two below joined.
    sampling = ("contours", 0.0, 1.0, 0.0, 1.0, 2, 2)
    corners = np.array([[9.0, -4.0], [-4.0, 1.0]])
    curves = level_lines(corners, sampling, 0.0)
    assert len(curves) == 2
    ends = sorted(sorted(map(tuple, curve.tolist())) for curve in curves)
    assert np.allclose(ends[0], [(0.0, 9 / 13), (9 / 13, 0.0)])
    assert np.allclose(ends[1], [(0.8, 1.0), (1.0, 0.8)])

    def bilinear(x, y):
        return 9 * (1 - x) * (1 - y) - 4 * x * (1 - y) + x * y - 4 * (1 - x) * y

    # On the diagonal between the corners above, the function dips below 0.
    assert bilinear(13 / 18, 13 / 18) < 0


def test_halving_the_resolution_moves_the_curves_and_their_sampling():
    bowl = Formula(dimension=2, h=X * X + Y * Y)

    def made(resolution):
        return FieldContours(
            bowl, "h", (-2, 2), (-2, 2), levels=[1.0], resolution=resolution
        )

    fine, coarse = made((24, 24)), made((12, 12))
    assert (fine._field_samples, coarse._field_samples) == ((24, 24), (12, 12))
    fine_r = np.linalg.norm(_curves(fine.submobjects[0].points)[:, 0, :2], axis=1)
    coarse_r = np.linalg.norm(_curves(coarse.submobjects[0].points)[:, 0, :2], axis=1)
    # The coarser grid reads the bowl higher between its samples: its circle
    # is smaller, and visibly so (a unit at 1080 pixels is 135 pixels).
    assert coarse_r.mean() < fine_r.mean() - 0.01


def test_two_sources_nodes_are_where_the_path_differences_put_them_in_the_level_curves():
    # Two waves from points 1.2 apart, 0.4 long: on the line y = 2 the nodes
    # are where the path difference is an odd number of half wavelengths.
    lam = 0.4
    centres = (np.array([-0.6, 0.0, 0.0]), np.array([0.6, 0.0, 0.0]))
    pair = Formula(
        dimension=2,
        h=sum(RadialWave(center=c, wavelength=lam, frequency=1) for c in centres),
    )
    height = 2.0
    pixel = 1 / 50  # a pixel of a frame at 50 pixels a unit
    xs = np.linspace(-3, 3, 600001)
    gap = np.hypot(xs + 0.6, height) - np.hypot(xs - 0.6, height)
    nodes = [
        float(xs[i])
        for i in np.flatnonzero(np.diff(np.sign(np.cos(np.pi * gap / lam))))
        if abs(xs[i]) < 2.9
    ]
    assert len(nodes) == 4
    seen = set()
    for t in (F(0), F(1, 4), F(3, 5)):
        drawn = FieldContours(
            pair,
            "h",
            (-3, 3),
            (1.5, 2.5),
            levels=[0.0],
            resolution=(301, 51),
            start=-t,
        )
        crossings = _crossings(_curves(drawn.submobjects[0].points), height)
        for node in nodes:
            r1 = math.hypot(node + 0.6, height)
            r2 = math.hypot(node - 0.6, height)
            # Where the moving factor is near 0 the zero line of the travelling
            # part runs through the node too; a node is read where it is not.
            moving = math.cos(math.pi * (r1 + r2) / lam - 2 * math.pi * float(t))
            if abs(moving) < 0.5:
                continue
            nearest = min(abs(x - node) for x in crossings)
            assert nearest < pixel, (t, node, nearest)
            seen.add(node)
    assert seen == set(nodes)


def _crossings(curves: np.ndarray, y: float) -> list[float]:
    """Where the straight pieces of ``curves`` cross the line at ``y``."""
    start, end = curves[:, 0], curves[:, 3]
    found = []
    for a, b in zip(start, end, strict=True):
        if (a[1] - y) * (b[1] - y) <= 0 and a[1] != b[1]:
            share = (y - a[1]) / (b[1] - a[1])
            found.append(float(a[0] + share * (b[0] - a[0])))
    return found


def test_level_curves_refuse_what_they_cannot_draw():
    bowl = Formula(dimension=2, h=X * X + Y * Y, v=vec(-Y, X))
    with pytest.raises(ValueError, match="1 to 16 levels"):
        FieldContours(bowl, "h", (-1, 1), (-1, 1), levels=17)
    with pytest.raises(ValueError, match="1 to 16 levels"):
        FieldContours(bowl, "h", (-1, 1), (-1, 1), levels=[])
    with pytest.raises(ValueError, match="finite"):
        FieldContours(bowl, "h", (-1, 1), (-1, 1), levels=[float("nan")])
    with pytest.raises(ValueError, match="two points"):
        FieldContours(bowl, "h", (-1, 1), (-1, 1), resolution=(1, 4))
    with pytest.raises(ValueError, match="not both"):
        FieldContours(bowl, "h", (-1, 1), (-1, 1), color="#FF0000", coloring=object())
    with pytest.raises(RaisedFinding, match="field.unshowable"):
        FieldContours(bowl, "v", (-1, 1), (-1, 1))


def test_a_count_of_levels_spreads_inside_the_values_shown():
    bowl = Formula(dimension=2, h=X * X + Y * Y)
    drawn = FieldContours(bowl, "h", (0, 1), (0, 1), levels=3, resolution=(5, 5))
    assert drawn.levels == pytest.approx((0.5, 1.0, 1.5))


# Field lines


def _lines(source, seeds, **kwargs):
    given = {"length": 8.0, "step": 0.02, "smallest": 1e-6, **kwargs}
    return trace(source, "v", np.array(seeds, dtype=float), F(0), **given)


def test_a_line_between_two_opposite_point_sources_ends_on_them():
    plus, minus = np.array([-1.0, 0.0]), np.array([1.0, 0.0])
    field = Formula(
        dimension=2,
        v=vec(X + 1, Y) / ((X + 1) ** 2 + Y**2) ** 1.5
        - vec(X - 1, Y) / ((X - 1) ** 2 + Y**2) ** 1.5,
    )
    for seed in ((0.0, 0.5, 0.0), (0.0, -0.3, 0.0), (0.0, 1.5, 0.0)):
        (found,) = _lines(field, [seed])
        assert np.linalg.norm(found[0, :2] - plus) < 0.02, seed
        assert np.linalg.norm(found[-1, :2] - minus) < 0.02, seed
        # It ends there, not running on past the source and back.
        steps = np.diff(found, axis=0)
        assert (np.einsum("ij,ij->i", steps[:-1], steps[1:]) > 0).all(), seed


def test_a_line_in_a_uniform_field_ends_at_its_length_each_way():
    field = Formula(dimension=2, v=vec(0.6 + 0 * X, 0.8 + 0 * Y))
    (found,) = _lines(field, [(0.0, 0.0, 0.0)], length=3.0, step=0.07)
    assert found[0] == pytest.approx((-1.8, -2.4, 0.0), abs=1e-12)
    assert found[-1] == pytest.approx((1.8, 2.4, 0.0), abs=1e-12)


def test_a_line_around_a_centre_closes():
    field = Formula(dimension=2, v=vec(-Y, X))
    (found,) = _lines(field, [(1.0, 0.0, 0.0)])
    assert np.array_equal(found[0], found[-1])
    assert np.abs(np.linalg.norm(found[:, :2], axis=1) - 1).max() < 1e-9
    # It is traced once round, not twice and not the other way.
    assert 2 * math.pi - 0.02 < np.linalg.norm(np.diff(found, axis=0), axis=1).sum()
    assert np.linalg.norm(np.diff(found, axis=0), axis=1).sum() < 2 * math.pi + 0.02


def test_a_line_ends_at_the_domain_s_edge_and_where_the_field_fades():
    grid = Grid((5, 3), (0.0, 0.0), 0.5)
    flow = np.zeros((5, 3, 3))
    flow[..., 0] = 1.0
    held = ArraySource(grid, {"v": flow}, units={"v": "u/s"})
    (found,) = _lines(held, [(1.0, 0.5, 0.0)], step=0.03)
    assert held.contains(found).all()
    assert 0 <= found[0, 0] < 0.03
    assert 2 - 0.03 < found[-1, 0] <= 2
    fading = Formula(dimension=2, v=vec(X, 0 * Y))
    (found,) = _lines(fading, [(1.0, 0.0, 0.0)], smallest=0.1, step=0.01)
    assert 0.1 <= found[0, 0] < 0.11


def test_a_vector_of_no_length_ends_a_line_even_where_none_is_too_small():
    still = Formula(dimension=2, v=vec(0 * X, 0 * Y))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        (found,) = _lines(still, [(0.5, 0.5, 0.0)], smallest=0.0)
    assert np.array_equal(found, [[0.5, 0.5, 0.0]])


def test_a_line_takes_a_whole_number_of_steps_and_at_most_its_budget():
    field = Formula(dimension=2, v=vec(1 + 0 * X, 0 * Y))
    (found,) = _lines(field, [(0.0, 0.0, 0.0)], length=1.0, step=0.3)
    # 0.3, 0.3, 0.3 and 0.1 each way.
    assert len(found) == 9
    assert found[-1] == pytest.approx((1.0, 0.0, 0.0), abs=1e-12)
    assert steps_of(1.0, 0.3) == 4
    assert steps_of(8.0, 0.02) == 400
    assert steps_of(MAX_STEPS * 0.5, 0.5) == MAX_STEPS
    with pytest.raises(ValueError, match="at most 10000 steps") as raised:
        FieldLines(field, "v", [(0, 0)], length=100, step=0.001)
    assert "a step of 0.01 or more" in str(raised.value)
    with pytest.raises(ValueError, match="at most 10000 steps"):
        _lines(field, [(0.0, 0.0, 0.0)], length=100, step=0.001)


def test_lines_are_traced_again_when_the_shown_time_changes():
    # A uniform field that turns with its source time: its lines turn with it.
    field = Formula(dimension=2, v=vec(cos(T + 0 * X), sin(T + 0 * Y)))
    early = FieldLines(field, "v", [(0, 0)], length=1)
    late = FieldLines(field, "v", [(0, 0)], length=1, start=-1)
    assert late.time == 1
    first, last = _curves(early.points), _curves(late.points)
    assert first[-1, 3] == pytest.approx((1.0, 0.0, 0.0), abs=1e-9)
    assert last[-1, 3] == pytest.approx((math.cos(1), math.sin(1), 0.0), abs=1e-9)


def test_field_lines_refuse_what_they_cannot_trace():
    field = Formula(dimension=2, v=vec(-Y, X), h=X)
    with pytest.raises(RaisedFinding, match="field.unshowable"):
        FieldLines(field, "h", [(0, 0)])
    with pytest.raises(ValueError, match="one seed"):
        FieldLines(field, "v", [])
    with pytest.raises(ValueError, match="seed"):
        FieldLines(field, "v", [(0, float("inf"))])
    with pytest.raises(ValueError, match="step"):
        FieldLines(field, "v", [(0, 0)], step=0)
    with pytest.raises(ValueError, match="length"):
        FieldLines(field, "v", [(0, 0)], length=-1)
    held = ArraySource(
        Grid((2, 2), (0.0, 0.0), 1.0), {"v": np.zeros((2, 2, 3))}, units={"v": "u"}
    )
    with pytest.raises(RaisedFinding, match="field.outside"):
        FieldLines(held, "v", [(2, 2)])


def test_field_lines_move_and_the_query_follows():
    session = _open("Lines")
    try:
        lines = _ids(session)["lines"]
        found = _quantities(session, 1, lines)
        assert found["field.samples"] == ((2.0,), "1")
        assert found["field.spacing"] == ((0.05,), "u")
        # The move left by 1 runs from 1/2 to 3/2.
        for t, dx in ((F(1, 2), 0.0), (F(1), -0.5), (F(3, 2), -1.0)):
            value = _query(session, t, lines, "v", (1.0 + dx, 0.5))
            assert value.value == pytest.approx((-0.5, 1.0, 0.0), abs=1e-12)
            assert value.interpolation == "exact"
        left, bottom, right, top = _node(session, F(3, 2), lines).scene_box
        assert (left + right) / 2 == pytest.approx(-1.0, abs=0.01)
        assert (bottom + top) / 2 == pytest.approx(0.0, abs=0.01)
    finally:
        session.close()


# Displaced objects


def test_between_two_samples_a_line_of_plain_waves_is_within_its_bound():
    shown = Displaced(line(6.0, 60), PAIR, "h")
    bound = shown.bound
    h = 0.1
    expected = 0.5 * (1 - math.cos(math.pi * h / 2)) + 0.3 * (
        1 - math.cos(math.pi * h / 3)
    )
    assert bound == pytest.approx(expected, rel=1e-12)
    worst = 0.0
    for start in (F(0), F(1, 3), F(7, 10)):
        drawn = Displaced(line(6.0, 60), PAIR, "h", start=-start)
        curves = _curves(drawn.points)
        # Each curve's middle: Bezier parameter 1/2.
        middle = (curves[:, 0] + 3 * curves[:, 1] + 3 * curves[:, 2] + curves[:, 3]) / 8
        rest_x = middle[:, 0]
        truth = PAIR.read("h", np.column_stack([rest_x, 0 * rest_x, 0 * rest_x]), start)
        error = np.abs(middle[:, 1] - truth.values)
        # At the samples it is exact.
        anchors = curves[:, 0]
        at_samples = PAIR.read(
            "h", np.column_stack([anchors[:, 0], 0 * rest_x, 0 * rest_x]), start
        )
        assert np.abs(anchors[:, 1] - at_samples.values).max() < 1e-12
        assert error.max() <= bound + 1e-12
        worst = max(worst, float(error.max()))
    # The bound is near what is reached, not a number far above it.
    assert worst > 0.5 * bound


def test_no_bound_is_claimed_for_a_packet_whose_peak_falls_between_samples():
    # Samples 3/16 apart, the packet's peak half way between two.
    lam, amplitude, width = 2.0, 1.0, 0.4
    packet = Formula(
        dimension=2,
        h=Packet(
            wavelength=lam,
            phase_speed=1,
            group_speed=0.5,
            width=width,
            amplitude=amplitude,
            center=RIGHT * 3 / 32,
        ),
    )
    drawn = Displaced(line(6.0, 32), packet, "h")
    assert drawn.bound is None
    curves = _curves(drawn.points)
    middle = (curves[:, 0] + 3 * curves[:, 1] + 3 * curves[:, 2] + curves[:, 3]) / 8
    peak = int(np.argmin(np.abs(middle[:, 0] - 3 / 32)))
    error = abs(middle[peak, 1] - amplitude)
    # What a plain wave of that wavelength and amplitude would promise is
    # false here.
    plain = amplitude * (1 - math.cos(math.pi * 3 / 16 / lam))
    assert error > 1.5 * plain


def _segment(at: float, handles: float) -> VMobject:
    """One straight curve one unit long from ``(at, 0)``, its handles moved
    ``handles`` along it from its thirds.
    """
    start = np.array([at, 0.0, 0.0])
    shares = np.array([0.0, 1 / 3 + handles, 2 / 3 + handles, 1.0])
    segment = VMobject()
    segment.set_points(start + np.outer(shares, RIGHT))
    return segment


def _middle_error(drawn: Displaced, source: Formula) -> float:
    (curve,) = _curves(drawn.points)
    middle = (curve[0] + 3 * curve[1] + 3 * curve[2] + curve[3]) / 8
    truth = source.read("h", middle[np.newaxis] * [1, 0, 0], F(0)).values[0]
    return abs(float(middle[1]) - float(truth))


def test_handles_off_their_thirds_far_from_the_origin_state_no_bound():
    long = Formula(dimension=2, h=PlaneWave(wavelength=1000, speed=1))
    even = 1 - math.cos(math.pi / 1000)
    # A quarter wavelength past 10 million, where the wave is steepest.
    at = 1e7 + 250
    # Moved 0.005 of the curve's length: the bound of an even curve is false.
    off = Displaced(_segment(at, 0.005), long, "h")
    assert off.bound is None
    assert _middle_error(off, long) > 4 * even
    # Moved within a millionth of it: stated, with what the handles add.
    near = Displaced(_segment(at, 5e-7), long, "h")
    # (to within what 10 million's rounding moves the handles by).
    added = 0.75 * 5e-7 * 2 * math.pi / 1000
    assert near.bound - even == pytest.approx(added, rel=0.01)
    assert _middle_error(near, long) <= near.bound


def test_a_constant_states_no_bound():
    assert Displaced(line(), Formula(dimension=2, h=0.5), "h").bound is None


@pytest.mark.parametrize(
    "case",
    ["radial", "product", "no wave", "curved", "marks"],
)
def test_no_bound_is_stated_where_none_is_true(case):
    wave = PlaneWave(wavelength=2, speed=1)
    sources = {
        "radial": Formula(dimension=2, h=RadialWave(wavelength=2, speed=1)),
        "product": Formula(dimension=2, h=wave * wave),
        "no wave": Formula(dimension=2, h=sin(X)),
    }
    curved = Circle(radius=2).insert_n_curves(64)
    base = {"curved": curved, "marks": row()}.get(case, line())
    source = sources.get(case, Formula(dimension=2, h=wave + 0.5 * wave))
    assert Displaced(base, source, "h").bound is None


def test_a_sum_with_constants_and_factors_states_its_bound():
    wave = PlaneWave(wavelength=2, speed=1)
    drawn = Displaced(line(), Formula(dimension=2, h=1 + 2 * wave - wave), "h")
    assert drawn.bound == pytest.approx(3 * (1 - math.cos(math.pi * 0.05 / 2)))


def test_a_row_of_marks_moves_each_mark_whole_by_the_value_at_its_centre():
    beads = row(7, 3.0)
    moved = Displaced(beads, WAVE, "h", scale=0.5, start=-F(1, 3))
    for bead, mark in zip(beads.submobjects, moved.submobjects, strict=True):
        centre = bead.get_center()
        value = WAVE.read("h", centre[np.newaxis], F(1, 3)).values[0]
        shift = np.array([0.0, 0.5 * value, 0.0])
        assert np.allclose(
            np.asarray(mark.points), np.asarray(bead.points) + shift, atol=1e-12
        )
    # A vector moves by the vector, along no declared direction.
    swirl = Formula(dimension=2, v=vec(-Y, X + 1))
    whole = Displaced(beads, swirl, "v", scale=0.25)
    for bead, mark in zip(beads.submobjects, whole.submobjects, strict=True):
        x, y, _ = bead.get_center()
        assert np.allclose(
            mark.get_center(), bead.get_center() + 0.25 * np.array([-y, x + 1, 0])
        )


def test_a_mark_with_members_moves_as_one_and_keeps_its_style_and_structure():
    labelled = VGroup(
        VGroup(Dot(LEFT, color="#FF0000"), Square(0.2).shift(LEFT)), Dot(RIGHT)
    )
    long = Formula(dimension=2, h=PlaneWave(wavelength=8, speed=1))
    moved = Displaced(labelled, long, "h")
    first = moved.submobjects[0]
    assert isinstance(first, VGroup)
    assert len(first.submobjects) == 2
    shifts = [
        np.asarray(m.points) - np.asarray(b.points)
        for m, b in zip(
            first.submobjects, labelled.submobjects[0].submobjects, strict=True
        )
    ]
    assert np.allclose(shifts[0], shifts[0][0])
    assert np.allclose(shifts[1], shifts[0][0])
    assert (
        first.submobjects[0].get_fill_color()
        == labelled.submobjects[0][0].get_fill_color()
    )
    shown = Displaced(line().set_stroke("#00FF00", width=7), WAVE, "h")
    assert not shown.submobjects
    assert shown.get_stroke_width() == 7
    assert shown.get_stroke_color() == line().set_stroke("#00FF00").get_stroke_color()


def test_a_displaced_object_refuses_what_it_cannot_move():
    with pytest.raises(ValueError, match="neither"):
        Displaced(VGroup(), WAVE, "h")
    both = line()
    both.add(Dot())
    with pytest.raises(ValueError, match="neither"):
        Displaced(both, WAVE, "h")
    with pytest.raises(ValueError, match="direction"):
        Displaced(line(), WAVE, "h", direction=(0, 0, 0))
    with pytest.raises(ValueError, match="direction"):
        Displaced(line(), WAVE, "h", direction=(0, 0, 1))
    with pytest.raises(ValueError, match="scale"):
        Displaced(line(), WAVE, "h", scale=0)
    with pytest.raises(TypeError, match="field drawing"):
        Displaced(
            FieldLines(Formula(dimension=2, v=vec(1 + 0 * X, 0 * Y)), "v", [(0, 0)]),
            WAVE,
            "h",
        )
    with pytest.raises(RaisedFinding, match="field.undersampled"):
        Displaced(Line(LEFT * 3, RIGHT * 3), WAVE, "h")


def test_a_mark_with_points_and_members_or_an_empty_group_is_refused_by_name():
    both = Square(0.2)
    both.add(Dot())
    with pytest.raises(ValueError, match="points and submobjects both"):
        Displaced(VGroup(Dot(), both), WAVE, "h")
    with pytest.raises(ValueError, match="an empty group"):
        Displaced(VGroup(Dot(), VGroup(Dot(), VGroup())), WAVE, "h")


def test_a_value_that_is_not_finite_is_refused_before_it_is_drawn():
    root = Formula(dimension=2, h=sqrt(X))
    with pytest.raises(ValueError, match="no finite number") as raised:
        _ = Displaced(line(), root, "h").points
    assert "outside" not in str(raised.value)
    assert "(-3, 0)" in str(raised.value)
    with pytest.raises(ValueError, match="no finite number") as raised:
        _ = Displaced(row(), root, "h").submobjects[0].points
    contours = FieldContours(
        root, "h", (-1, 1), (-1, 1), levels=[0.5], resolution=(5, 5)
    )
    with pytest.raises(ValueError, match="no finite number") as raised:
        _ = contours.submobjects[0].points
    assert "outside" not in str(raised.value)


def test_a_wave_on_a_row_of_marks_reports_its_speeds_and_its_crest_moves_at_them(rows):
    beads = _ids(rows)["beads"]
    found = _quantities(rows, 1, beads)
    for name in ("phase_speed", "group_speed", "peak_speed"):
        assert found[f"field.{name}"] == (1.5, "u/s")
    assert found["field.samples"] == ((13.0,), "1")
    assert found["field.spacing"] == ((0.5,), "u")
    marks = _node(rows, 0, beads).children
    k, w = math.pi, 1.5 * math.pi
    # The row sits at y = -2 until its group's move up by 1, from 1/2 to 3/2.
    for t, lift in ((F(0), 0.0), (F(1, 3), 0.0), (F(1), 0.5), (F(2), 1.0)):
        for index, mark in enumerate(marks):
            x = -3 + 0.5 * index
            left, bottom, right, top = _node(rows, t, mark).scene_box
            centre_y = (bottom + top) / 2
            expected = -2 + lift + 0.5 * math.cos(k * x - w * float(t))
            assert centre_y == pytest.approx(expected, abs=1e-9), (t, index)
            assert (right - left) == pytest.approx(0.12, abs=1e-9)


def test_the_line_and_the_row_answer_the_query_at_their_moved_places(rows):
    ids = _ids(rows)
    for name, rest_y in (("shown", 0.0), ("beads", -2.0)):
        value = _query(
            rows, 2, ids[name], "h", (1.0, rest_y + (1.0 if name == "beads" else 0.0))
        )
        assert value.value == pytest.approx(
            0.5 * math.cos(math.pi * 1 - 3 * math.pi), abs=1e-12
        )
        assert value.interpolation == "exact"


# The content key


def test_the_key_moves_with_what_each_drawing_is_made_with():
    bowl = Formula(dimension=2, h=X * X + Y * Y)

    def levels(**kwargs):
        given = {"levels": [0.5, 1.0], "resolution": (8, 8), **kwargs}
        return FieldContours(bowl, "h", (-1, 1), (-1, 1), **given)

    assert _key(levels()) == _key(levels())
    assert _key(levels()) == _key(copy.deepcopy(levels()))
    assert _key(levels(levels=[0.5, 1.5])) != _key(levels())
    assert _key(levels(resolution=(8, 9))) != _key(levels())
    assert _key(levels().submobjects[1]) != _key(levels().submobjects[0])
    turn = Formula(dimension=2, v=vec(-Y, X))

    def traced(**kwargs):
        given = {"seeds": [(1, 0)], "length": 2.0, "step": 0.1, **kwargs}
        seeds = given.pop("seeds")
        return FieldLines(turn, "v", seeds, **given)

    assert _key(traced()) == _key(traced())
    for change in (
        {"seeds": [(1, 0.5)]},
        {"length": 3.0},
        {"step": 0.05},
        {"smallest": 0.1},
    ):
        assert _key(traced(**change)) != _key(traced()), change

    def moved(base=None, **kwargs):
        return Displaced(base if base is not None else line(), WAVE, "h", **kwargs)

    assert _key(moved()) == _key(moved())
    assert _key(moved(scale=2)) != _key(moved())
    assert _key(moved(direction=RIGHT)) != _key(moved())
    assert _key(moved(line().shift(UP))) != _key(moved())
    beads = moved(row())
    assert _key(beads.submobjects[0]) != _key(moved(row(), scale=2).submobjects[0])
    assert _key(beads.submobjects[0]) != _key(beads.submobjects[1])


# The colour difference the arrows' bands are measured by


def test_the_colour_difference_matches_published_pairs():
    from .colour_difference import ciede2000

    # Pairs and differences from Sharma, Wu and Dalal's CIEDE2000 test data.
    pairs = [
        ((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425),
        ((50, 0, 0), (50, -1, 2), 2.3669),
        ((50, 2.49, -0.001), (50, -2.49, 0.0009), 7.1792),
        ((50, 2.5, 0), (73, 25, -18), 27.1492),
        ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ]
    for first, second, expected in pairs:
        assert float(ciede2000(np.array(first), np.array(second))) == pytest.approx(
            expected, abs=1e-4
        )
