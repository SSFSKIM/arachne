"""Source time on the 60 Hz tick: what ``state_at`` says a drawing shows
(``field.time``) and what the point query reads, case by case, against
numbers written here, in render records at 60, 15 and 24 frames a second
and in a session that keeps every tick. Nothing here draws a frame.
"""

from __future__ import annotations

from fractions import Fraction as F
from pathlib import Path

import pytest

from arachne.fields.clock import tick_time
from arachne.quantities import PointProbe, value_at
from arachne.session import Session
from arachne.timeline import admission

from . import field_scenes

SCENES = Path(field_scenes.__file__)
SMALL = {"pixel_width": 96, "pixel_height": 54}


def _open(rate: int | None) -> Session:
    admission.DEMOTED.clear()
    if rate is None:
        return Session.open(SCENES, "ClockTable", config=SMALL, grid=None)
    return Session.open(SCENES, "ClockTable", config={**SMALL, "frame_rate": rate})


@pytest.fixture(scope="module", params=[60, 15, 24, None], ids=str)
def table(request):
    session = _open(request.param)
    ids = {node.name: node.id for node in session.state_at(6).nodes if node.name}
    yield request.param, session, ids
    session.close()
    admission.DEMOTED.clear()


def _shown(session: Session, ids, name: str, t: F) -> F:
    found = {q.name: q.value for q in session.state_at(t).quantities[ids[name]]}
    return F(found["field.time"]).limit_denominator(600)


def _read(session: Session, ids, name: str, t: F):
    position = (0.0, 2.0) if name == "late" else (0.0, 0.0)
    (found,) = value_at(session.record, t, [PointProbe(ids[name], "clock", position)])
    assert found.as_of == t
    assert found.interpolation == "exact"
    assert found.cells == ()
    return F(found.value).limit_denominator(600)


def _frame(rate: int | None, t: F) -> F:
    """The last frame instant at or before ``t`` (every tick in a session)."""
    step = F(1, rate or 60)
    return (t // step) * step


def _tick(t: F) -> F:
    return F(int(t * 60), 60)


@pytest.mark.parametrize(
    ("t", "tick"),
    [
        (F(0), F(0)),
        (F(1, 120), F(0)),
        (F(3, 120), F(1, 60)),
        (F(119, 120), F(59, 60)),
        (F(31, 24), F(77, 60)),
        (F(1), F(1)),
        (0.999, F(59, 60)),
    ],
    ids=str,
)
def test_a_scene_time_falls_to_the_tick_at_or_before_it(t, tick):
    assert tick_time(t) == tick


# (instant, what clock shows and reads) for the cases a drawing that runs
# from the start, stopped at 2 and started again at 5/2, goes through.
def _running(t: F) -> F:
    """``clock``'s source time at the scene tick ``t``."""
    if t < 2:
        return t
    if t < F(5, 2):
        return F(2)
    return t - F(1, 2)


@pytest.mark.parametrize(
    "t",
    [F(0), F(1, 2), F(1), F(3, 2), F(3), F(9, 2), F(5)],
    ids=str,
)
def test_a_frame_on_a_tick_and_a_query_there_agree(table, t):
    rate, session, ids = table
    if _frame(rate, t) != t:
        pytest.skip("not a frame of this rate")
    assert _shown(session, ids, "clock", t) == _running(t)
    assert _read(session, ids, "clock", t) == _running(t)


def test_a_frame_off_the_ticks_shows_the_tick_before_and_the_query_reads_it():
    session = _open(24)
    try:
        ids = {node.name: node.id for node in session.state_at(6).nodes if node.name}
        # 1/24 is no tick: the full tick at 2/60 evaluated it.
        for t, tick in ((F(1, 24), F(2, 60)), (F(31, 24), F(77, 60))):
            assert _shown(session, ids, "clock", t) == tick
            assert _read(session, ids, "clock", t) == tick
    finally:
        session.close()


def test_between_two_frames_the_query_reads_the_last_tick_and_the_frame_the_last_frame(
    table,
):
    rate, session, ids = table
    for t in (F(1, 120), F(1, 60), F(1, 12), F(61, 60), F(121, 120), F(35, 12)):
        frame = _frame(rate, t)
        assert _shown(session, ids, "clock", t) == _running(_tick(frame))
        assert _read(session, ids, "clock", t) == _running(_tick(t))
    if rate == 15:
        # A tick between the two frames: the query is later than the frame.
        assert _shown(session, ids, "clock", F(1, 60)) == 0
        assert _read(session, ids, "clock", F(1, 60)) == F(1, 60)
    if rate == 60:
        assert _read(session, ids, "clock", F(1, 120)) == 0


def test_a_drawing_held_still_shows_and_reads_where_it_stopped(table):
    rate, session, ids = table
    for t in (F(2), F(9, 4), F(29, 12)):
        assert _shown(session, ids, "clock", t) == 2
        assert _read(session, ids, "clock", t) == 2
    # Started again at 5/2, it continues from 2.
    t = F(11, 4)
    assert _shown(session, ids, "clock", t) == _running(_tick(_frame(rate, t)))
    assert _read(session, ids, "clock", t) == F(9, 4)


def test_a_drawing_put_into_a_group_during_a_play_is_read_as_held_until_it_runs(
    table,
):
    rate, session, ids = table
    # Made at 0, put into the group at 5 inside the play from 9/2 to 11/2:
    # it shows, and reads, the source time it was made with until the play's
    # end, where the driver first runs on it.
    step = F(1, rate or 60)
    t = F(5)
    while t < F(11, 2):
        assert _shown(session, ids, "late", t) == 0, t
        assert _read(session, ids, "late", t) == 0, t
        t += step
    if _frame(rate, F(11, 2)) == F(11, 2):
        assert _shown(session, ids, "late", F(11, 2)) == F(11, 2)
        assert _read(session, ids, "late", F(11, 2)) == F(11, 2)
    after = F(23, 4)
    assert _shown(session, ids, "late", after) == _tick(_frame(rate, after))
    assert _read(session, ids, "late", after) == _tick(after)


def test_a_frozen_wait_keeps_its_first_instant_while_the_query_moves(table):
    rate, session, ids = table
    # The wait from 3 to 4 is frozen: no updater runs, so neither does the
    # driver (a stated limit).
    assert _shown(session, ids, "clock", F(7, 2)) == F(5, 2)
    assert _read(session, ids, "clock", F(7, 2)) == 3


def test_a_copy_and_a_grouped_drawing_run_on_the_clock(table):
    rate, session, ids = table
    for t in (F(1, 2), F(9, 4), F(21, 4)):
        tick = _tick(_frame(rate, t))
        assert _shown(session, ids, "twin", t) == tick
        assert _read(session, ids, "twin", t) == _tick(t)
        found = {q.name: q.value for q in session.state_at(t).quantities[ids["inner"]]}
        assert F(found["field.time"]).limit_denominator(600) == tick
