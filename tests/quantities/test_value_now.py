"""A value at a point now: ``value_now`` answers, from inside a running
scene, what ``value_at`` answers at the scene's present instant once the
scene has run. A field drawing that runs is read on its clock at the
present tick, whatever position its reader's updater has relative to the
drawing's driver, where the time the drawing shows is a tick behind.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import pytest

from arachne.quantities import PointProbe, PointRead, value_at
from arachne.session import Session
from arachne.timeline import admission

from . import now_scenes
from .now_scenes import PROBE, RATE, START, level

SCENES = Path(now_scenes.__file__)
SMALL = {"pixel_width": 96, "pixel_height": 54, "frame_rate": 15}


def _open(scene: str) -> Session:
    admission.DEMOTED.clear()
    return Session.open(SCENES, scene, config=SMALL)


@pytest.fixture(scope="module")
def readouts():
    session = _open("Readouts")
    yield session
    session.close()
    admission.DEMOTED.clear()


@pytest.fixture(scope="module")
def stepped():
    session = _open("SteppedReadouts")
    yield session
    session.close()
    admission.DEMOTED.clear()


def _source_time(t: Fraction) -> Fraction:
    return RATE * (Fraction(int(t * 60), 60) - START)


def _of(session: Session, where: str):
    found = [r for r in session.scene.readings if r[0] == where]
    assert found, f"no reading by {where}"
    return found


def _probe(session: Session, mobject, channel: str, position, space="scene"):
    return PointProbe(session.record.origin(mobject).id, channel, position, space)


def _assert_now(session: Session, where: str) -> None:
    """Every reading by ``where`` is the closed form at its instant's tick,
    exact and dated by that instant, and is ``value_at``'s answer there.
    """
    probe = _probe(session, session.scene.picture, "level", PROBE)
    for _, t, found, _ in _of(session, where):
        assert found.result == "value", (where, t, found)
        assert found.value == pytest.approx(level(t), abs=1e-12), (where, t)
        assert (found.unit, found.interpolation, found.cells) == ("K", "exact", ())
        assert found.as_of == t
        (after,) = value_at(session.record, t, [probe])
        assert found == after, (where, t)


def _assert_shown_lags(session: Session, where: str) -> None:
    """The time the drawing shows, read by ``where``, is behind the present
    tick inside the plays: the reading the drawing's driven state gives
    there is one evaluation old.
    """
    behind = [t for _, t, _, shown in _of(session, where) if shown != _source_time(t)]
    assert behind, f"{where} reads the drawing after its driver"


@pytest.mark.parametrize("where", ["mobject", "scene"])
def test_an_updater_that_runs_before_the_driver_reads_the_present_tick(readouts, where):
    _assert_shown_lags(readouts, where)
    _assert_now(readouts, where)


def test_inside_a_play_it_reads_many_instants_of_the_play(readouts):
    inside = {t for w, t, _, _ in readouts.scene.readings if w != "script"}
    played = [t for t in inside if Fraction(1, 2) < t < Fraction(3, 2)]
    # A frame every 4 ticks at 15 fps: the play's own frames.
    assert len(played) >= 10


def test_between_plays_it_reads_the_script_s_instant(readouts):
    script = _of(readouts, "script")
    assert [t for _, t, _, _ in script] == [
        0,
        Fraction(1, 2),
        Fraction(3, 2),
        Fraction(7, 4),
    ]
    _assert_now(readouts, "script")


@pytest.mark.parametrize("where", ["mobject", "scene", "scene_after"])
def test_under_stepped_timing_every_updater_reads_the_present_tick(stepped, where):
    # The clock runs the drawing's driver last: every updater of the
    # scene's own runs before it.
    _assert_shown_lags(stepped, where)
    _assert_now(stepped, where)


def test_what_is_not_a_value_answers_as_value_at_does(readouts):
    scene = readouts.scene
    t = scene.others_at
    found = scene.others
    asked = {
        "meter": _probe(readouts, scene.meter, "level", PROBE),
        "off_grid": _probe(readouts, scene.grid, "v", (-4.0, 3.0)),
        "on_grid": _probe(readouts, scene.grid, "v", (-4.0, 0.0)),
        "channel": _probe(readouts, scene.picture, "pressure", PROBE),
        "grid_space": _probe(readouts, scene.picture, "level", (0, 0), "grid"),
    }
    for name, probe in asked.items():
        (after,) = value_at(readouts.record, t, [probe])
        assert found[name] == after, name
    assert found["meter"] == PointRead("unknown", why="not_point_readable")
    assert found["off_grid"] == PointRead("outside", why="domain")
    assert found["on_grid"].result == "value"
    assert found["channel"] == PointRead("unknown", why="channel")
    assert found["grid_space"] == PointRead("unknown", why="not_point_readable")
    # Never in the scene: what no capture of the record reaches.
    assert found["away"] == PointRead("unknown", why="id")


def test_value_at_asked_before_the_first_capture_names_value_now():
    """``value_at`` reads a record's captures: asked while the scene runs,
    before the first is kept, it refuses and names the read that serves.
    """
    admission.DEMOTED.clear()
    try:
        with pytest.raises(ValueError, match=r"quantities\.value_now\(scene, mobject"):
            Session.open(SCENES, "EarlyValueAt", config=SMALL)
    finally:
        admission.DEMOTED.clear()
