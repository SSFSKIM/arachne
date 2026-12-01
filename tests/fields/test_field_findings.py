"""The ``field.`` findings: what raises each, where, with what detail; the
two hooks every drawing asks its source; and a field drawing as content
whose timing cannot be stepped. Nothing here draws a frame.
"""

from __future__ import annotations

from fractions import Fraction as F
from pathlib import Path

import pytest

from arachne import FieldPicture, Formula, PlaneWave, X, Y, vec
from arachne.fields import CacheSource
from arachne.lint.codes import CODES
from arachne.lint.raised import RaisedFinding
from arachne.server.dispatch import Dispatcher
from arachne.server.protocol import REFUSED, RpcError
from arachne.session import Session
from arachne.timeline import admission

from . import field_scenes, plane_scenes
from .fixtures import PLANE, array_grid

SCENES = Path(plane_scenes.__file__)
SMALL = {"pixel_width": 96, "pixel_height": 54}


def _refused(tmp_path: Path, scene: str, code: str, fix: str | None = None) -> dict:
    server = Dispatcher()
    config = {**SMALL, "media_dir": str(tmp_path / "media")}
    with pytest.raises(RpcError) as raised:
        server.handle("open", {"file": str(SCENES), "scene": scene, "config": config})
    error = raised.value
    assert error.code == REFUSED, error.data
    finding = error.data["finding"]
    assert finding["code"] == code
    assert finding["severity"] == CODES[code].severity
    assert finding["fix"] == (CODES[code].fix if fix is None else fix)
    assert finding["detail"]["subject"]
    return finding


def _line(tag: str, path: Path = SCENES) -> int:
    for number, line in enumerate(path.read_text().splitlines(), start=1):
        if line.rstrip().endswith(f"# @{tag}"):
            return number
    raise LookupError(tag)


def _found(session: Session, code: str) -> list:
    """The findings of ``code`` the scene's code recorded."""
    return [
        finding
        for call in session.record.bridge.calls
        if call.kind == "found"
        for reading in call.readings
        for finding in (reading.values or {}).get("findings", ())
        if finding.code == code
    ]


def _open(path: Path, scene: str, rate: int) -> Session:
    admission.DEMOTED.clear()
    return Session.open(path, scene, config={**SMALL, "frame_rate": rate})


@pytest.mark.parametrize(("rate", "first"), [(60, F(61, 60)), (15, F(16, 15))])
def test_a_drawing_shown_past_its_source_s_time_is_recorded_and_its_frames_refused(
    rate, first
):
    session = _open(SCENES, "OutsideLater", rate)
    try:
        # The array grid's three steps, 1/2 s apart, cover 0 to 1 s: the
        # first instant shown past them is the first tick after 1 the
        # record keeps. Once, though the drawing stays outside for 1 s.
        (finding,) = _found(session, "field.outside")
        assert finding.severity == "error"
        assert finding.line.line == _line("outside")
        assert finding.detail["why"] == "time"
        assert finding.detail["t"] == float(first)
        assert finding.detail["source_time"] == float(first)
        assert finding.detail["span"] == [0.0, 1.0]
        assert "outside the source's time" in finding.message
        # The record is whole: the drawing holds the source's last time.
        (node,) = (n for n in session.state_at(F(3, 2)).nodes if n.name == "picture")
        shown = {q.name: q.value for q in session.state_at(F(3, 2)).quantities[node.id]}
        assert shown["field.time"] == 1
        # And no frame of it is drawn.
        for t in (F(1, 2), F(3, 2)):
            with pytest.raises(RaisedFinding) as raised:
                session.frame(t)
            assert raised.value.code == "field.outside"
    finally:
        session.close()


def test_a_clock_that_shows_a_wave_under_two_ticks_is_refused_where_it_is_set(tmp_path):
    finding = _refused(
        tmp_path,
        "TooFastLater",
        "field.undersampled",
        fix="Slow the drawing's clock to a rate of 7.5 or less (it is 8), or show a"
        " slower wave.",
    )
    assert finding["line"] == _line("too-fast")
    assert finding["detail"]["period"] == pytest.approx(1 / 32)
    assert finding["detail"]["shortest_length"] == 2.0


def test_sampling_coarser_than_half_a_declared_length_is_refused_where_it_is_made():
    wave = Formula(dimension=2, h=PlaneWave(wavelength=0.5, speed=1))
    with pytest.raises(RaisedFinding) as raised:
        FieldPicture(wave, "h", (-1, 1), (-1, 1), resolution=(7, 16))
    found = raised.value
    assert found.code == "field.undersampled"
    assert found.fix.startswith("Sample it at most 0.25 u apart (its samples are")
    assert found.detail["spacing"] == [2 / 7, 0.125]
    assert found.detail["shortest_length"] == 0.5
    # Half the length is enough.
    FieldPicture(wave, "h", (-1, 1), (-1, 1), resolution=(8, 8))
    # A source that declares no length is the producer's to sample.
    FieldPicture(Formula(dimension=2, h=X), "h", (-1, 1), (-1, 1), resolution=(1, 1))


@pytest.mark.parametrize(
    ("scene", "tags"),
    [
        ("Aliased", ["aliased"]),
        ("AliasedLater", ["aliased-later"]),
        ("AliasedUnshown", []),
        ("AliasedWhenRun", ["by-rate", "by-start"]),
    ],
)
@pytest.mark.parametrize("rate", [15, 60])
def test_a_wave_under_two_frames_warns_where_it_is_shown_at_that_frame_rate(
    scene, tags, rate
):
    # Shown where it is added (made in the scene or outside it), where its
    # clock speeds it up and where it starts running; never where it is
    # only made.
    session = _open(SCENES, scene, rate)
    try:
        found = _found(session, "field.frame_aliased")
        assert [f.line.line for f in found] == (
            [_line(tag) for tag in tags] if rate == 15 else []
        )
        for finding in found:
            assert finding.severity == "warning"
            assert finding.detail["frame_rate"] == 15.0
        assert [f.detail["period"] for f in found] == pytest.approx(
            {"AliasedWhenRun": [1 / 8, 1 / 10]}.get(scene, [1 / 10] * len(tags))
            if rate == 15
            else []
        )
    finally:
        session.close()


@pytest.mark.parametrize("rate", [60, 15])
def test_a_drawing_put_into_a_group_inside_a_play_warns_of_its_late_join(rate):
    session = _open(Path(field_scenes.__file__), "ClockTable", rate)
    try:
        found = _found(session, "field.late_join")
        names = {node.id: node.name for node in session.state_at(6).nodes}
        assert [names.get(f.detail["subject"]) for f in found] == ["late"]
        (finding,) = found
        assert finding.severity == "warning"
        # Put into the group at 5, inside the play from 9/2 to 11/2.
        assert finding.detail["joined_at"] == 5.0
        assert finding.detail["runs_from"] == 5.5
    finally:
        session.close()


@pytest.mark.parametrize(
    ("scene", "rate", "joined"),
    [
        # Put in a tick after 1: the first capture kept that holds it is that
        # tick's at 60 frames a second, the next frame's at 15.
        ("JoinOffGrid", 60, F(61, 60)),
        ("JoinOffGrid", 15, F(16, 15)),
        # Put in at the play's last tick: no capture kept before its end.
        ("JoinAtEnd", 60, None),
        ("JoinAtEnd", 15, None),
    ],
)
def test_a_late_join_is_dated_by_the_first_capture_kept_that_holds_it(
    scene, rate, joined
):
    session = _open(SCENES, scene, rate)
    try:
        (finding,) = _found(session, "field.late_join")
        assert finding.line.line == _line("join")
        assert finding.detail["joined_at"] == (
            None if joined is None else float(joined)
        )
        assert finding.detail["runs_from"] == 2.0
    finally:
        session.close()


def test_stepped_timing_on_a_field_drawing_is_refused(tmp_path):
    server = Dispatcher()
    config = {**SMALL, "media_dir": str(tmp_path / "media")}
    with pytest.raises(RpcError) as raised:
        server.handle(
            "open", {"file": str(SCENES), "scene": "TimedField", "config": config}
        )
    found = raised.value.data["finding"]
    assert found["code"] == "timing.exact_content"
    assert found["line"] == _line("timed")
    assert found["detail"] == {"object": "FieldPicture", "camera": False}


# The two hooks


def test_a_source_s_span_finding_is_none_inside_its_time_and_names_the_drawing_outside():
    held = array_grid(PLANE)
    drawing = FieldPicture(held, "level", (-1, 0.5), (0.5, 1), resolution=(4, 3))
    assert held.span_finding(F(1), t=None, subject=drawing) is None
    found = held.span_finding(F(3, 2), t=F(2), subject=drawing)
    assert isinstance(found, RaisedFinding)
    assert found.code == "field.outside"
    assert found.detail["t"] == 2.0
    assert found.detail["source_time"] == 1.5
    # A formula is never outside in time.
    wave = Formula(dimension=2, h=X)
    assert wave.span_finding(F(10**6), t=None, subject=drawing) is None


def test_a_cache_s_span_finding_is_its_own_refusal():
    cache = CacheSource("fixture:moving-bump")
    drawing = FieldPicture(cache, "density", (-6, 6), (-1, 1), resolution=(12, 2))
    assert cache.span_finding(F(1), t=F(1), subject=drawing) is None
    found = cache.span_finding(F(5), t=F(5), subject=drawing)
    assert found.code == "cache.too_short"
    assert cache.summaries(F(1), "density")[0].name == "cache.time"


def test_a_source_s_summaries_are_its_own_and_none_by_default():
    held = array_grid(PLANE)
    assert held.summaries(F(0), "level") == ()
    two = Formula(
        dimension=2,
        a=PlaneWave(wavelength=1, speed=2, name="alpha"),
        b=vec(X, Y),
    )
    assert {q.name for q in two.summaries(F(0), "a")} == {
        "field.phase_speed",
        "field.group_speed",
        "field.peak_speed",
        "field.wavelength",
        "field.frequency",
    }
    assert two.summaries(F(0), "b") == ()
    assert two.shortest_period("a") == 0.5
    assert two.shortest_period("b") is None
