"""The committed schedule of a scale row: which frame ids are timed, when a
run stops, and what a row's result is over the ids both engines finished.
"""

from __future__ import annotations

import pytest
import schedule


class Clock:
    """A clock the fake engine moves on."""

    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


class Fake:
    """An engine whose frame at id ``k`` costs ``cost(k)`` seconds."""

    def __init__(self, clock: Clock, cost, set_cost: float = 0.0) -> None:
        self.clock = clock
        self.cost = cost
        self.set_cost = set_cost
        self.states: list[int] = []

    def set_state(self, frame: int) -> None:
        self.states.append(frame)
        self.clock.now += self.set_cost

    def frame(self) -> dict[str, float]:
        spent = self.cost(self.states[-1])
        self.clock.now += spent
        return {"whole": spent, "draw": spent * 0.75, "extract": spent * 0.25}


def _run(engine: Fake, clock: Clock, *, schedule_name="auto", budget=1800.0):
    lines: list[dict] = []
    schedule.run(
        engine,
        schedule=schedule_name,
        deadline=budget,
        emit=lines.append,
        clock=clock,
    )
    return lines


def _frames(lines, *, engine="arachne", scene="arrows", n=10_000):
    return [dict(line, engine=engine, scene=scene, n=n) for line in lines]


def test_a_fast_row_times_all_100_frames_after_its_warmup():
    clock = Clock()
    engine = Fake(clock, lambda k: 0.2)
    lines = _run(engine, clock)
    frames = [line for line in lines if line["kind"] == "frame"]
    assert frames[0]["frame"] == schedule.WARMUP == 0
    assert frames[0]["warmup"] is True
    timed = [line["frame"] for line in frames if not line["warmup"]]
    assert timed == list(range(1, 101))
    (chosen,) = (line for line in lines if line["kind"] == "schedule")
    assert chosen["schedule"] == "all"
    assert frames[1]["whole_s"] == pytest.approx(0.2)
    assert frames[1]["parts_s"] == pytest.approx({"draw": 0.15, "extract": 0.05})


def test_the_spread_ids_are_ten_evenly_over_the_orbit_and_fixed():
    ids = schedule.frame_ids("spread")
    assert len(ids) == 10
    assert len({b - a for a, b in zip(ids, ids[1:], strict=False)}) == 1
    assert ids[-1] == 100
    assert set(ids) <= set(schedule.frame_ids("all"))
    assert schedule.WARMUP not in ids
    assert ids == schedule.frame_ids("spread")


def test_explicit_ids_are_taken_in_the_order_given():
    assert schedule.frame_ids("30,10,20") == (30, 10, 20)


@pytest.mark.parametrize(
    ("first", "expected"),
    [(0.5, "all"), (1.0, "all"), (1.01, "spread"), (40, "spread")],
)
def test_auto_spreads_a_row_whose_first_frame_is_over_a_second(first, expected):
    assert schedule.chosen("auto", first) == expected


def test_a_named_schedule_is_kept_whatever_the_first_frame():
    assert schedule.chosen("all", 50.0) == "all"
    assert schedule.chosen("spread", 0.01) == "spread"


def test_a_slow_row_sets_each_listed_state_directly():
    clock = Clock()
    engine = Fake(clock, lambda k: 3.0)
    lines = _run(engine, clock)
    assert engine.states == [0, *schedule.frame_ids("spread")]
    timed = [line["frame"] for line in lines if line["kind"] == "frame"][1:]
    assert timed == list(schedule.frame_ids("spread"))


def test_the_run_stops_at_the_budget_and_a_late_frame_is_not_counted():
    # Construction already spent 1,700 s of the 1,800.
    clock = Clock(1700.0)
    engine = Fake(clock, lambda k: 30.0)
    lines = _run(engine, clock)
    frames = [line for line in lines if line["kind"] == "frame"]
    # The warm-up ends at 1,730; ids 10 and 20 at 1,760 and 1,790; id 30
    # ends at 1,820, past the stop.
    assert [f["frame"] for f in frames] == [0, 10, 20, 30]
    assert [f.get("late", False) for f in frames] == [False, False, False, True]
    (stop,) = (line for line in lines if line["kind"] == "stop")
    assert stop["reason"] == "budget"
    assert engine.states == [0, 10, 20, 30]


def test_no_frame_starts_once_the_budget_is_spent():
    clock = Clock(1800.0)
    engine = Fake(clock, lambda k: 0.1)
    lines = _run(engine, clock)
    assert engine.states == []
    assert [line["kind"] for line in lines] == ["stop"]


def _start(engine, *, scene="spheres", asked=10_000):
    """The line a run writes before it builds, all a run killed then leaves."""
    return {"kind": "start", "engine": engine, "scene": scene, "count_asked": asked}


def _lines(engine, ids, cost, *, scene="spheres", n=10_000, asked=None, late=()):
    found = [
        {"kind": "frame", "frame": 0, "warmup": True, "whole_s": 99.0, "parts_s": {}}
    ]
    found += [
        {
            "kind": "frame",
            "frame": k,
            "warmup": False,
            "whole_s": cost(k),
            "parts_s": {"draw": cost(k)},
            **({"late": True} if k in late else {}),
        }
        for k in ids
    ]
    return [
        _start(engine, scene=scene, asked=n if asked is None else asked),
        *_frames(found, engine=engine, scene=scene, n=n),
    ]


def test_a_row_is_compared_over_matched_ids_only():
    ours = _lines("arachne", range(1, 101), lambda k: 0.5)
    theirs = _lines("ce", schedule.frame_ids("spread"), lambda k: 2.0)
    row = schedule.compare(ours, theirs)
    assert row["result"] == "ok"
    assert row["matched"] == list(schedule.frame_ids("spread"))
    assert row["count"] == 10
    assert row["median_s"] == {"arachne": 0.5, "ce": 2.0}
    assert [r["ratio"] for r in row["ratios"]] == [0.25] * 10
    assert row["parts_median_s"]["ce"] == {"draw": 2.0}


def test_the_median_is_over_the_matched_ids_not_every_frame_drawn():
    ours = _lines("arachne", range(1, 101), lambda k: 10.0 if k % 10 else 1.0)
    theirs = _lines("ce", schedule.frame_ids("spread"), lambda k: 1.0)
    row = schedule.compare(ours, theirs)
    assert row["median_s"]["arachne"] == 1.0


def test_fewer_than_five_matched_ids_is_no_result_with_what_each_drew():
    spread = schedule.frame_ids("spread")
    ours = _lines("arachne", spread, lambda k: 30.0)
    theirs = _lines("ce", spread[:4], lambda k: 90.0)
    row = schedule.compare(ours, theirs)
    assert row["result"] == "no result"
    assert row["count"] == 4
    assert "median_s" not in row
    assert row["drawn"] == {"arachne": list(spread), "ce": list(spread[:4])}
    five = schedule.compare(ours, _lines("ce", spread[:5], lambda k: 90.0))
    assert five["result"] == "ok"
    assert five["count"] == schedule.FLOOR == 5


def test_warmups_and_late_frames_never_match():
    spread = schedule.frame_ids("spread")
    ours = _lines("arachne", spread, lambda k: 30.0)
    theirs = _lines("ce", spread[:6], lambda k: 90.0, late=(spread[5],))
    row = schedule.compare(ours, theirs)
    assert row["matched"] == list(spread[:5])
    assert 0 not in row["drawn"]["ce"]


def test_rows_of_different_scenes_are_not_compared():
    ours = _lines("arachne", range(1, 11), lambda k: 1.0, n=1_000)
    theirs = _lines("ce", range(1, 11), lambda k: 1.0, n=10_000)
    with pytest.raises(ValueError, match="count_asked"):
        schedule.compare(ours, theirs)
    other = _lines("ce", range(1, 11), lambda k: 1.0, n=1_000, scene="points")
    with pytest.raises(ValueError, match="scene"):
        schedule.compare(ours, other)


def test_the_counts_built_must_agree_where_both_were_built():
    ours = _lines("arachne", range(1, 11), lambda k: 1.0, n=1_024, asked=1_000)
    theirs = _lines("ce", range(1, 11), lambda k: 1.0, n=1_000, asked=1_000)
    with pytest.raises(ValueError, match="n"):
        schedule.compare(ours, theirs)


def test_a_run_killed_while_building_matches_nothing():
    ours = _lines("arachne", schedule.frame_ids("spread"), lambda k: 30.0)
    row = schedule.compare(ours, [_start("ce")])
    assert row["result"] == "no result"
    assert row["count"] == 0
    assert row["n"] == 10_000
    assert row["drawn"] == {"arachne": list(schedule.frame_ids("spread")), "ce": []}
