"""A trajectory: the path a point follows through a law, drawn up to its
source time, in its place, on the scene's clock; its quantities, its point
query and its content key. Nothing here draws a frame.
"""

from __future__ import annotations

import copy
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

from arachne import (
    DOWN,
    LEFT,
    VX,
    VY,
    FieldDrawing,
    Formula,
    Law,
    Trajectory,
    Transform,
    X,
    vec,
)
from arachne.fields import ArraySource, Grid, reading, sqrt
from arachne.fields.law import integrate
from arachne.lint.codes import CODES
from arachne.lint.raised import RaisedFinding
from arachne.quantities import PointProbe, value_at
from arachne.server.dispatch import Dispatcher
from arachne.server.protocol import REFUSED, RpcError
from arachne.session import Session
from arachne.timeline import admission
from arachne.timeline.keys import unkeyable, value_key
from arachne.timeline.record import IDENTITY_FIELDS, STRUCTURE_FIELDS, _omitted_fields

from . import path_scenes
from .path_scenes import FALL, OMEGA, TURNING

SCENES = Path(path_scenes.__file__)
SMALL = {"pixel_width": 96, "pixel_height": 54}


def _open(scene: str, rate: int = 60) -> Session:
    admission.DEMOTED.clear()
    return Session.open(SCENES, scene, config={**SMALL, "frame_rate": rate})


@pytest.fixture(scope="module")
def turns():
    session = _open("Turns")
    yield session
    session.close()


@pytest.fixture(scope="module")
def falls():
    session = _open("Falls")
    yield session
    session.close()


def _ids(session: Session, t=0) -> dict[str, str]:
    return {node.name: node.id for node in session.state_at(t).nodes if node.name}


def _values(session: Session, t, node_id: str) -> dict[str, object]:
    return {q.name: q.value for q in session.state_at(F(t)).quantities[node_id]}


def _circle(centre, start, t):
    """The point of a circle of radius 1 about ``centre`` from ``start``,
    turned left by OMEGA radians a second for ``t`` seconds.
    """
    c, p = np.array(centre, dtype=float), np.array(start, dtype=float)
    angle = OMEGA * t
    turn = np.array(
        [[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]]
    )
    return c[:2] + turn @ (p - c)[:2]


def _tick(t) -> F:
    return F(math.floor(F(t) * 60), 60)


# Drawn up to its time


def test_a_path_is_drawn_up_to_its_source_time(turns):
    ids = _ids(turns)
    for t in (F(0), F(1, 2), F(1), F(7, 4), F(2)):
        values = _values(turns, t, ids["right"])
        tick = _tick(t)
        assert values["field.time"] == tick
        point = _circle((0, 1), (0, 0), float(tick))
        assert values["field.position"] == pytest.approx((*point, 0.0), abs=1e-7)
        node = next(n for n in turns.state_at(t).nodes if n.id == ids["right"])
        # From the origin round its circle to the point: its box grows.
        angle = OMEGA * float(tick)
        widest = 1.0 if angle >= math.pi / 2 else math.sin(angle)
        assert node.scene_box == pytest.approx(
            (0.0, 0.0, widest, 1 - math.cos(angle)), abs=1e-3
        ), t


def test_its_point_its_velocity_and_its_length_are_read_at_the_shown_tick(turns):
    ids = _ids(turns)
    values = _values(turns, F(3, 2), ids["right"])
    angle = OMEGA * 1.5
    assert values["field.velocity"] == pytest.approx(
        (1.5 * math.cos(angle), 1.5 * math.sin(angle), 0.0), abs=1e-7
    )
    assert values["field.arc_length"] == pytest.approx(1.5 * 1.5, abs=1e-7)
    units = {q.name: q.unit for q in turns.state_at(F(3, 2)).quantities[ids["right"]]}
    assert units == {
        "field.time": "s",
        "field.position": "u",
        "field.velocity": "u/s",
        "field.arc_length": "u",
    }


def test_past_its_duration_a_path_stays_whole(turns):
    ids = _ids(turns)
    whole = _values(turns, 5, ids["right"])
    later = _values(turns, 6, ids["right"])
    assert later["field.time"] == 6
    assert later["field.position"] == whole["field.position"]
    assert later["field.arc_length"] == pytest.approx(1.5 * 5, abs=1e-6)


def test_a_point_query_answers_unknown(turns):
    ids = _ids(turns)
    for channel in ("position", "value", ""):
        (found,) = value_at(
            turns.record, F(1), [PointProbe(ids["right"], channel, (0.0, 0.0))]
        )
        assert found.result == "unknown"


# Its place and its clock


def test_a_move_composes_its_placement_and_holding_it_still_holds_its_time(turns):
    ids = _ids(turns)
    # Moved left by 1 from 2 to 3; held from 3 to 7/2; running again after.
    for t, shown, dx in (
        (F(2), F(2), 0.0),
        (F(5, 2), F(5, 2), -0.5),
        (F(3), F(3), -1.0),
        (F(13, 4), F(3), -1.0),
        (F(4), F(7, 2), -1.0),
    ):
        values = _values(turns, t, ids["up"])
        assert values["field.time"] == shown, t
        # field.position is the law's: the move is the placement's.
        point = _circle((-1, 0), (0, 0), float(shown))
        assert values["field.position"] == pytest.approx((*point, 0.0), abs=1e-7)
        node = next(n for n in turns.state_at(t).nodes if n.id == ids["up"])
        # Its circle's leftmost point, once past half a turn, moved by dx.
        angle = OMEGA * float(shown)
        leftmost = -2.0 if angle >= math.pi else -1 + math.cos(angle)
        assert node.scene_box[0] == pytest.approx(leftmost + dx, abs=1e-3), t


def test_a_path_on_axes_is_placed_in_their_coordinates(falls):
    fall = next(m for m in falls.scene.mobjects if isinstance(m, Trajectory))
    axes = falls.scene.axes
    table = fall._field_path
    points = np.asarray(fall.points)
    # The last point of the path at the end of the scene is the end of the
    # fall, in the axes' coordinates.
    x, y, _ = table.positions[-1]
    assert (x, y) == pytest.approx((2.0, 1.0 - 4.0), abs=1e-9)
    assert points[-1] == pytest.approx(np.asarray(axes.coords_to_point(x, y)), abs=1e-9)
    assert points[0] == pytest.approx(np.asarray(axes.coords_to_point(0, 1)), abs=1e-9)


def test_copies_and_a_grouped_path_are_on_the_clock(falls):
    ids = _ids(falls)
    for name in ("fall", "moved", "twin", "grouped"):
        assert _values(falls, F(1, 2), ids[name])["field.time"] == F(1, 2), name
    fall = _values(falls, 1, ids["fall"])
    moved = _values(falls, 1, ids["moved"])
    assert fall["field.position"] == moved["field.position"]
    boxes = {
        n.id: n.scene_box for n in falls.state_at(F(1)).nodes if n.id in ids.values()
    }
    assert boxes[ids["moved"]][1] == pytest.approx(boxes[ids["fall"]][1] - 1, abs=1e-9)
    assert boxes[ids["twin"]] == pytest.approx(boxes[ids["fall"]], abs=1e-12)


def test_the_same_path_is_shown_at_15_and_60_frames_a_second():
    slow, fast = _open("Turns", 15), _open("Turns", 60)
    try:
        for t in (F(0), F(1), F(2), F(4, 3), F(3), F(4)):
            one, other = slow.state_at(t), fast.state_at(t)
            assert [(n.name, n.scene_box) for n in one.nodes] == [
                (n.name, n.scene_box) for n in other.nodes
            ], t
            for node in one.nodes:
                if node.name in ("right", "up"):
                    assert _values(slow, t, node.id) == _values(fast, t, node.id), t
    finally:
        slow.close()
        fast.close()


def test_a_rate_changed_in_a_scene_moves_the_shown_time_from_its_tick():
    session = _open("Rates")
    try:
        ids = _ids(session)
        # Rate 1 to 1 s, then 2 from the tick it is set at: source time is
        # 2 (t - 0) from there.
        for t, shown in ((F(1, 2), F(1, 2)), (F(3, 2), F(3)), (F(2), F(4))):
            values = _values(session, t, ids["path"])
            assert values["field.time"] == shown, t
            point = _circle((0, 1), (0, 0), float(shown))
            assert values["field.position"] == pytest.approx((*point, 0.0), abs=1e-7)
    finally:
        session.close()


def _refusal(tmp_path: Path, scene: str) -> dict:
    server = Dispatcher()
    config = {**SMALL, "media_dir": str(tmp_path / "media")}
    with pytest.raises(RpcError) as raised:
        server.handle("open", {"file": str(SCENES), "scene": scene, "config": config})
    assert raised.value.code == REFUSED, raised.value.data
    return raised.value.data["finding"]


def test_a_scene_whose_path_would_leave_its_source_is_refused_by_name(tmp_path):
    finding = _refusal(tmp_path, "Ends")
    assert finding["code"] == "field.outside"
    assert finding["severity"] == "error"
    assert finding["fix"] == CODES["field.outside"].fix
    assert finding["detail"]["why"] == "domain"
    assert finding["detail"]["subject"]
    # It crosses x 1 at 1 s; it stops at the last tick inside.
    assert 1 - 2 / 60 <= finding["detail"]["source_time"] <= 1


def _made_outside(law: Law, duration=2, **clock) -> RaisedFinding:
    with pytest.raises(RaisedFinding) as raised:
        Trajectory(law, (0, 0), (0.5, 0), duration=duration, **clock)
    assert raised.value.code == "field.outside"
    return raised.value


def test_a_path_that_would_stop_within_its_duration_is_refused_where_it_is_made():
    wind = Formula(dimension=2, w=vec(0 * X, 0 * X), domain=((-1, 1), (-1, 1)))
    found = _made_outside(Law(reading(wind, "w")), duration=3, start=1, rate=F(1, 2))
    assert found.detail["why"] == "domain"
    # At 0.5 a second it leaves x 1 at 2 s of its own time: 5 s of the
    # scene's at half rate from 1.
    assert 2 - 1 / 30 <= found.detail["source_time"] <= 2
    assert found.detail["t"] == pytest.approx(1 + 2 * found.detail["source_time"])
    assert "domain" in found.what
    held = ArraySource(
        Grid((2, 2), (-5.0, -5.0), (10.0, 10.0)),
        {"g": np.zeros((2, 2, 2, 3))},
        units={"g": "u/s^2"},
        step=0.5,
    )
    found = _made_outside(Law(reading(held, "g")))
    assert found.detail["why"] == "time"
    assert found.detail["source_time"] == 0.5
    found = _made_outside(Law(vec(1 / sqrt(1 - X), 0)), duration=4)
    assert found.detail["why"] == "not_finite"
    assert 0 < found.detail["source_time"] < 4
    assert "finite" in found.what


# Outside a scene


def test_outside_a_scene_a_path_shows_its_declared_start():
    path = Trajectory(TURNING, (1, 0), (1.5, 0), duration=1)
    assert isinstance(path, FieldDrawing)
    assert path.time == 0
    # A path of no length holds its start point, so that it has points.
    assert np.asarray(path.points).tolist() == [[1.0, 0.0, 0.0]] * 4
    later = Trajectory(TURNING, (1, 0), (1.5, 0), duration=1, start=F(-1, 2))
    assert later.time == F(1, 2)
    points = np.asarray(later.points)
    assert len(points) == 4 * 30
    table = integrate(TURNING, (1, 0), (1.5, 0), ticks=30, steps_per_tick=4)
    assert points[-1] == pytest.approx(table.positions[-1], abs=1e-12)
    # Each piece runs from one tick's point to the next, tangent to the velocity.
    assert points[1] == pytest.approx(
        table.positions[0] + table.velocities[0] / 180, abs=1e-12
    )


def test_a_trajectory_draws_a_law_not_a_source():
    path = Trajectory(FALL, (0, 0), (1, 0), duration=1)
    assert path.law == FALL
    assert path.source is None
    with pytest.raises(TypeError, match="Law"):
        Trajectory(Formula(dimension=2, v=vec(-X, X)), (0, 0), (1, 0), duration=1)
    with pytest.raises(ValueError, match="tick"):
        Trajectory(FALL, (0, 0), (1, 0), duration=F(1, 120))
    with pytest.raises(ValueError, match="step"):
        Trajectory(FALL, (0, 0), (1, 0), duration=1, steps_per_tick=0)
    with pytest.raises(ValueError, match="position"):
        Trajectory(FALL, (0, 0, 0, 0), (1, 0), duration=1)


def test_a_path_moves_into_its_own_copy_and_no_other():
    path = Trajectory(FALL, (0, 0), (1, 0), duration=1, start=-1)
    target = path.copy().shift(DOWN)
    move = Transform(path, target)
    move.begin()
    move.interpolate(0.5)
    assert np.asarray(path.points)[0] == pytest.approx([0.0, -0.5, 0.0])
    other = Trajectory(FALL, (0, 0), (2, 0), duration=1)
    with pytest.raises(ValueError, match="cannot be transformed"):
        Transform(path, other).begin()


def test_a_copy_holds_its_arrays_read_only():
    path = Trajectory(FALL, (0, 0), (1, 0), duration=1, start=-1)
    twin = copy.deepcopy(path)
    for name in ("_field_place", "_field_curve"):
        assert not np.asarray(getattr(twin, name)).flags.writeable, name
    assert twin._field_path is path._field_path


# The content key


def _key(mob) -> tuple:
    omit = _omitted_fields(mob) | IDENTITY_FIELDS | STRUCTURE_FIELDS
    return tuple(
        (k, value_key(v)[0]) for k, v in sorted(vars(mob).items()) if k not in omit
    )


def test_every_field_of_a_trajectory_has_a_key_the_ones_it_leaves_out_too():
    from arachne import Formula, X, Y, metric_law, reading, sin

    wind = Formula(dimension=2, w=vec(-Y, X))
    for law in (
        TURNING,
        Law(reading(wind, "w")),
        metric_law([[1, 0], [0, sin(X) ** 2]]),
    ):
        path = Trajectory(law, (1, 0.5), (0, 1), duration=0.5, start=-0.25)
        found = {
            name: kind
            for name, value in vars(path).items()
            if name not in IDENTITY_FIELDS | STRUCTURE_FIELDS
            and (kind := unkeyable(value)) is not None
        }
        assert found == {}, law


def test_a_trajectory_takes_the_engine_s_law_and_no_subclass_of_it():
    class Mine(Law):
        pass

    with pytest.raises(TypeError, match="Mine"):
        Trajectory(Mine(vec(VX, 0)), (0, 0), (1, 0), duration=1)


def test_the_key_moves_with_the_law_the_start_the_sampling_the_clock_and_the_place():
    def made(law=TURNING, position=(0, 0), velocity=(1, 0), duration=1, steps=4):
        return Trajectory(
            law, position, velocity, duration=duration, steps_per_tick=steps
        )

    base = made()
    assert _key(base) == _key(made())
    assert _key(base) == _key(copy.deepcopy(base))
    assert _key(made(law=Law(vec(-2 * VY, 2 * VX)))) != _key(base)
    assert _key(made(position=(0, 1))) != _key(base)
    assert _key(made(velocity=(1, 1))) != _key(base)
    assert _key(made(duration=2)) != _key(base)
    assert _key(made(steps=2)) != _key(base)
    assert _key(made().shift(LEFT)) != _key(base)
    started = made()
    started.start = F(1, 2)
    assert _key(started) != _key(base)
    held = made()
    held.running = False
    assert _key(held) != _key(base)
    later = made()
    later._field_follow(F(1, 60))
    assert _key(later) != _key(base)
