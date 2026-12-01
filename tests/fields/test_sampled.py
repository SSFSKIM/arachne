"""A scene's own function as a source: sampled once, when the source is made,
over its grid and at its instants, into the arrays an ``ArraySource`` owns;
nothing calls it again: not a read, a ``state_at`` or a point query. Nothing
here draws a frame (the frames and a render: ``test_sampled_frames.py``).
"""

from __future__ import annotations

import copy
import math
import pickle
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from arachne.fields import ArraySource, Grid, sampled
from arachne.quantities import PointProbe, value_at
from arachne.session import Session
from arachne.timeline import admission

from . import sampled_scenes
from .fixtures import PLANE, SPACE


class Counted:
    """A function of a position (and a time) that keeps every call it took,
    and refuses any once it is sealed. Each test makes its own.
    """

    def __init__(self, value):
        self.value = value
        self.calls: list[tuple] = []
        self.sealed = False

    def __call__(self, *arguments):
        if self.sealed:
            raise AssertionError(f"called after the source was made: {arguments}")
        self.calls.append(arguments)
        return self.value(*arguments)


def _level(point, t=0.0):
    """Every sample told apart: by its position on each axis, and its time."""
    return point[0] + 10 * point[1] + 100 * point[2] + 1000 * t


def _at(source, channel, *points, time=0, **kwargs):
    return source.read(channel, np.array(points, dtype=float), Fraction(time), **kwargs)


def _points(grid: Grid) -> list[tuple[float, float, float]]:
    return [grid.from_grid(index) for index in np.ndindex(grid.shape)]


def test_a_function_is_called_once_per_sample_when_the_source_is_made():
    func = Counted(_level)
    source = sampled(func, PLANE, start=Fraction(1, 2), step=Fraction(1, 4), count=3)
    assert type(source) is ArraySource
    per_step = _points(PLANE)
    assert len(func.calls) == 3 * len(per_step)
    expected = [(p, t) for t in (0.5, 0.75, 1.0) for p in per_step]
    found = [(tuple(point), t) for point, t in func.calls]
    assert found == expected
    assert all(type(t) is float for _, t in func.calls)
    assert all(
        isinstance(point, np.ndarray) and point.shape == (3,) for point, _ in func.calls
    )
    assert source.span() == (Fraction(1, 2), Fraction(1))
    assert source.channels()["value"].rank == "scalar"
    assert source.channels()["value"].unit == "1"


def test_a_field_that_holds_still_is_called_with_the_position_alone():
    func = Counted(lambda point: point[0] - point[1])
    source = sampled(func, PLANE, channel="height", unit="u")
    assert len(func.calls) == 12
    assert all(len(arguments) == 1 for arguments in func.calls)
    assert source.span() is None
    found = _at(source, "height", (0.5, 0.75), time=7)
    assert found.values[0] == 0.5 - 0.75
    assert source.channels()["height"].unit == "u"


def test_the_source_reads_the_kept_samples_and_never_calls_the_function():
    func = Counted(_level)
    source = sampled(func, PLANE, step=Fraction(1, 4), count=3)
    func.sealed = True
    point = PLANE.from_grid((2, 1))
    for k in range(3):
        t = Fraction(k, 4)
        reading = _at(source, "value", point, time=t, cells=True)
        assert reading.values[0] == _level(point, float(t))
        assert reading.how == "linear"
        assert reading.cells[0] == ((2, 1),)
    whole = source.grid_values("value", Fraction(1, 2))
    assert whole.shape == PLANE.shape
    assert whole[3, 2] == _level(PLANE.from_grid((3, 2)), 0.5)
    pickle.loads(pickle.dumps(source))
    assert copy.deepcopy(source) is source
    assert source.resolved(Fraction(1, 4), None) is source
    assert source == sampled(_level, PLANE, step=Fraction(1, 4), count=3)


@pytest.mark.parametrize(
    ("between", "at_two_fifths", "at_four_fifths"),
    [
        ("previous", (1, 0), (1, 0)),
        ("nearest", (1, 0), (0, 1)),
        ("linear", (0.6, 0.4), (0.2, 0.8)),
    ],
)
def test_between_two_steps_each_rule_reads_the_kept_samples(
    between, at_two_fifths, at_four_fifths
):
    func = Counted(_level)
    source = sampled(func, PLANE, step=Fraction(1, 4), count=2, between=between)
    func.sealed = True
    point = PLANE.from_grid((1, 2))
    first, second = _level(point, 0.0), _level(point, 0.25)
    for t, (a, b) in (
        (Fraction(1, 10), at_two_fifths),
        (Fraction(1, 5), at_four_fifths),
    ):
        found = _at(source, "value", point, time=t).values[0]
        assert found == pytest.approx(a * first + b * second, abs=1e-12), t
    assert _at(source, "value", point, time=Fraction(1, 4)).values[0] == second


def test_after_the_last_step_and_before_the_first_is_outside_in_time():
    func = Counted(_level)
    source = sampled(func, PLANE, start=1, step=Fraction(1, 2), count=3)
    func.sealed = True
    point = PLANE.from_grid((0, 0))
    assert _at(source, "value", point, time=2).values[0] == _level(point, 2.0)
    for t in (Fraction(201, 100), Fraction(99, 100)):
        late = _at(source, "value", point, time=t)
        assert late.time_outside, t
        assert np.isnan(late.values).all()
    with pytest.raises(ValueError, match="outside"):
        source.grid_values("value", Fraction(3))


def test_between_samples_in_space_reads_by_the_declared_interpolation():
    func = Counted(_level)
    near = sampled(func, PLANE, interpolation="nearest")
    linear = sampled(_level, PLANE)
    func.sealed = True
    low, high = PLANE.from_grid((1, 1)), PLANE.from_grid((2, 1))
    middle = ((low[0] + high[0]) / 2 + 0.05, low[1])
    reading = _at(near, "value", middle, cells=True)
    assert reading.how == "nearest"
    assert reading.values[0] == _level(high)
    assert reading.cells[0] == ((2, 1),)
    between = _at(linear, "value", middle).values[0]
    part = 0.6
    expected = (1 - part) * _level(low) + part * _level(high)
    assert between == pytest.approx(expected, abs=1e-12)


def test_a_grid_in_space_samples_its_three_unequal_axes():
    func = Counted(_level)
    source = sampled(func, SPACE, step=1, count=2)
    func.sealed = True
    assert len(func.calls) == 2 * 4 * 3 * 2
    whole = source.grid_values("value", Fraction(1))
    assert whole.shape == SPACE.shape
    for index in ((3, 0, 1), (0, 2, 0), (1, 1, 1)):
        assert whole[index] == _level(SPACE.from_grid(index), 1.0), index


def test_a_vector_in_the_plane_may_come_back_with_two_components_or_three():
    def two(point, t):
        return (point[0] + t, point[1])

    def three(point, t):
        return np.array([point[0] + t, point[1], 0.0])

    made = [
        sampled(func, PLANE, step=1, count=2, channel="flow", unit="u/s", rank="vector")
        for func in (two, three)
    ]
    assert made[0] == made[1]
    flow = made[0]
    point = PLANE.from_grid((3, 1))
    assert _at(flow, "flow", point, time=1).values[0].tolist() == [
        point[0] + 1,
        point[1],
        0.0,
    ]
    assert flow.grid_values("flow", Fraction(0)).shape == (*PLANE.shape, 3)
    assert flow.channels()["flow"].rank == "vector"

    def lifted(point, t):
        return (1.0, 0.0, 0.5)

    with pytest.raises(ValueError, match="third component is 0"):
        sampled(lifted, PLANE, step=1, count=2, rank="vector")


def test_a_vector_in_space_has_three_components():
    def two(point):
        return (1.0, 2.0)

    with pytest.raises(ValueError, match="three components"):
        sampled(two, SPACE, rank="vector")
    source = sampled(lambda point: point, SPACE, rank="vector", unit="u")
    index = (2, 1, 1)
    found = _at(source, "value", SPACE.from_grid(index)).values[0]
    assert found.tolist() == list(SPACE.from_grid(index))


def test_a_value_that_is_not_a_finite_number_of_the_rank_is_refused_by_its_sample():
    with pytest.raises(ValueError, match=r"not finite.*\(-1\.0, 0\.5, 0\.0\).*0\.5"):
        sampled(lambda p, t: np.inf, PLANE, start=Fraction(1, 2), step=1, count=1)
    with pytest.raises(ValueError, match="a number"):
        sampled(lambda p: (1.0, 2.0), PLANE)
    with pytest.raises(TypeError, match="'high'"):
        sampled(lambda p: "high", PLANE)


def test_the_ceiling_refuses_a_sampling_over_64_mib_before_any_call():
    func = Counted(_level)
    big = Grid((1024, 1024), (0, 0), 0.01)
    with pytest.raises(ValueError, match=r"72 MiB.*64 MiB.*coarser grid") as refused:
        sampled(func, big, step=Fraction(1, 60), count=9)
    assert "simulation" in str(refused.value)
    assert func.calls == []
    # A vector in the plane is kept with two components and counted so.
    with pytest.raises(ValueError, match=r"80 MiB"):
        sampled(func, big, step=1, count=5, rank="vector")
    assert func.calls == []


@pytest.mark.parametrize(
    ("arguments", "error", "words"),
    [
        ({"step": 1}, ValueError, "count"),
        ({"count": 3}, ValueError, "step"),
        ({"start": 1}, ValueError, "step"),
        ({"step": 1, "count": 0}, ValueError, "at least one"),
        ({"step": 1, "count": True}, TypeError, "count"),
        ({"step": 1, "count": 2.0}, TypeError, "count"),
        ({"step": 0, "count": 2}, ValueError, "above 0"),
        ({"rank": "tensor"}, ValueError, "scalar"),
        ({"interpolation": "cubic"}, ValueError, "nearest"),
        ({"step": 1, "count": 2, "between": "cubic"}, ValueError, "previous"),
        ({"unit": "metres per s"}, ValueError, "unit"),
    ],
)
def test_arguments_are_checked_before_any_call(arguments, error, words):
    func = Counted(_level)
    with pytest.raises(error, match=words):
        sampled(func, PLANE, **arguments)
    assert func.calls == []


def test_only_a_function_and_the_engine_s_grid_are_taken():
    with pytest.raises(TypeError, match="function"):
        sampled(3.0, PLANE)

    class Mine(Grid):
        pass

    with pytest.raises(TypeError, match="class of its own"):
        sampled(_level, Mine((2, 2), (0, 0), 1))


# In a scene: what a drawing shows and what a query answers are the kept
# samples; the scene keeps its own count of each function's calls.

#: Where each picture of ``SampledDrawings`` is moved to.
MOVED = {"previous": (-4, 2), "nearest": (4, 2), "linear": (0, -2)}


def expected_level(rule: str, index: tuple[int, int], time: Fraction) -> float:
    """``level`` at sample ``index`` read at source ``time`` by ``rule``,
    from its values at the instants alone.
    """
    point = sampled_scenes.GRID.from_grid(index)
    at = time / sampled_scenes.STEP
    low = math.floor(at)
    part = at - low
    kept = [
        sampled_scenes.level(point, float(k * sampled_scenes.STEP))
        for k in (low, low + 1)
    ]
    if part == 0 or rule == "previous":
        return kept[0]
    if rule == "nearest":
        return kept[1] if part >= Fraction(1, 2) else kept[0]
    return float(1 - part) * kept[0] + float(part) * kept[1]


def sample_position(rule: str, index: tuple[int, int]) -> tuple[float, float]:
    x, y, _ = sampled_scenes.GRID.from_grid(index)
    dx, dy = MOVED[rule]
    return (x + dx, y + dy)


def open_sampled(rate: int) -> Session:
    admission.DEMOTED.clear()
    return Session.open(
        Path(sampled_scenes.__file__),
        "SampledDrawings",
        config={"pixel_width": 192, "pixel_height": 108, "frame_rate": rate},
    )


def tick(t: Fraction) -> Fraction:
    return Fraction(math.floor(t * 60), 60)


INDICES = ((0, 0), (3, 1), (2, 2))


def test_a_scene_s_queries_read_the_kept_samples_and_call_nothing():
    session = open_sampled(15)
    try:
        scene = session.scene
        assert [c.calls for c in scene.counters] == [12 * 5] * 4
        ids = {n.name: n.id for n in session.state_at(0).nodes if n.name}
        for t in (
            Fraction(0),
            Fraction(1, 15),
            Fraction(1, 10),
            Fraction(2, 15),
            Fraction(1, 5),
            Fraction(3, 5),
            Fraction(1),
        ):
            for rule in sampled_scenes.RULES:
                probes = [
                    PointProbe(ids[rule], "value", sample_position(rule, index))
                    for index in INDICES
                ]
                found = value_at(session.record, t, probes)
                for read, index in zip(found, INDICES, strict=True):
                    assert read.result == "value", (t, rule, index)
                    assert read.as_of == t
                    assert read.interpolation == "linear"
                    assert read.cells == (index,)
                    assert read.value == pytest.approx(
                        expected_level(rule, index, tick(t)), abs=1e-12
                    ), (t, rule, index)
            (arrow,) = value_at(
                session.record, t, [PointProbe(ids["arrows"], "flow", (2.5, -3.0))]
            )
            shown = float(tick(t))
            assert arrow.value == pytest.approx((1 + shown, -shown, 0.0), abs=1e-12)
        # In the frozen wait the picture stays at 1, the last instant; the
        # query's tick moves past it and is outside in time.
        late = Fraction(5, 4)
        for rule in sampled_scenes.RULES:
            shown = {
                q.name: q.value for q in session.state_at(late).quantities[ids[rule]]
            }
            assert shown["field.time"] == 1
            (read,) = value_at(
                session.record,
                late,
                [PointProbe(ids[rule], "value", sample_position(rule, (1, 1)))],
            )
            assert (read.result, read.why) == ("outside", "time")
        assert [c.late for c in scene.counters] == [0] * 4
        assert [c.calls for c in scene.counters] == [12 * 5] * 4
    finally:
        session.close()
