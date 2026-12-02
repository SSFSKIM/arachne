"""A fluid in a scene: declared, computed whole and sealed as it enters, for
its declared duration from the tick it entered; its summaries in
``state_at``; what its bake found reported by the lint; what it cannot be
refused by name where it is declared or enters.
"""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

arachne_sim = pytest.importorskip("arachne_sim")

from jsonschema import Draft202012Validator  # noqa: E402

from arachne import api_json  # noqa: E402
from arachne.lint import bakes as bakes_module  # noqa: E402
from arachne.lint import lint  # noqa: E402
from arachne.lint.raised import RaisedFinding  # noqa: E402
from arachne.session import Session  # noqa: E402
from arachne.simulation import fluid as fluid_module  # noqa: E402
from arachne.simulation.fluid import (  # noqa: E402
    Fluid,
    Inflow,
    Outflow,
    Slip,
    Wall,
)
from arachne.timeline import admission  # noqa: E402

from . import fluid_determinism, fluid_scenes  # noqa: E402

SCENES = Path(fluid_scenes.__file__)
SMALL = {"pixel_width": 96, "pixel_height": 54}


@pytest.fixture
def opened():
    sessions: list[Session] = []
    admission.DEMOTED.clear()

    def open_scene(name: str, *, fps: int = 15, **options) -> Session:
        session = Session.open(
            SCENES, name, config={**SMALL, "frame_rate": fps}, **options
        )
        sessions.append(session)
        return session

    yield open_scene
    for session in sessions:
        session.close()
    admission.DEMOTED.clear()


@pytest.fixture
def bakes_made(monkeypatch):
    """The bakes the entry path computes, each the crate's ``(velocity, dye)``
    bytes as it returned them, in order.
    """
    made: list[tuple[bytes, bytes]] = []
    build = fluid_module.build

    class Counted:
        def __init__(self, crate):
            self._crate = crate

        def __getattr__(self, name):
            return getattr(self._crate, name)

        def bake(self, rows):
            returned = self._crate.bake(rows)
            made.append(returned)
            return returned

    monkeypatch.setattr(fluid_module, "build", lambda d: Counted(build(d)))
    return made


def _id(session: Session, name: str) -> str:
    return session.record.origin(session.module.MADE[name]).id


def _occurrences(session: Session):
    bakes = session.record.bakes
    return bakes, bakes.occurrences


def _spans(session: Session) -> list[tuple[int, int]]:
    return [(o.first_tick, o.last_tick) for o in session.record.bakes.occurrences]


def _simulation(session: Session, *, every_rule: bool = False):
    result = lint(session) if every_rule else lint(session, rules=())
    read = json.loads(json.dumps(api_json.lint(result), allow_nan=False))
    validator = Draft202012Validator(api_json.schema("lint_result"))
    errors = [f"{list(e.path)}: {e.message}" for e in validator.iter_errors(read)]
    assert not errors, errors
    return result, [f for f in result.findings if f.code.startswith("sim.")]


# The stay


def test_a_stay_is_sealed_as_the_fluid_enters_for_its_declared_duration(opened):
    session = opened("Stream")
    bakes, (occurrence,) = _occurrences(session)
    assert (occurrence.first_tick, occurrence.last_tick) == (0, 240)
    assert occurrence.closed
    assert occurrence.bindings == ()
    content = bakes.contents[occurrence.content]
    assert content.ticks == 241
    assert list(content.channels) == ["dye", "velocity"]
    dye, velocity = content.channels["dye"], content.channels["velocity"]
    assert (dye.dtype, dye.unit, dye.shape) == ("f32", "1", (192, 48))
    assert (velocity.dtype, velocity.unit, velocity.shape) == (
        "f32",
        "u/s",
        (192, 48, 2),
    )
    assert content.events == {}
    assert np.isfinite(velocity.values).all()
    # The stream comes in from the left at the inflow's speed.
    assert velocity.values[120, 0, 24, 0] == pytest.approx(1.0, abs=0.05)
    identity = content.identity
    assert identity.integrator.startswith("fluid: ")
    assert identity.features == ("f32",)


def test_a_fluid_entering_inside_the_scene_stays_from_that_tick(opened):
    assert _spans(opened("EnteredLater")) == [(30, 90)]


def test_leaving_does_not_shorten_a_stay(opened):
    assert _spans(opened("Leaving")) == [(0, 120)]


def test_an_entry_inside_the_stay_is_the_same_stay(opened, bakes_made):
    """Taken out and added again with no scene time between, then with some,
    before its declared end: one stay, one bake.
    """
    assert _spans(opened("BackInside")) == [(0, 90)]
    assert len(bakes_made) == 1


def test_an_entry_after_the_stay_is_a_new_stay_of_the_same_content(opened, bakes_made):
    session = opened("BackAfter")
    bakes, (first, second) = _occurrences(session)
    assert [(o.first_tick, o.last_tick) for o in (first, second)] == [
        (0, 60),
        (90, 150),
    ]
    assert first.content == second.content
    assert first.declaration == second.declaration
    assert len(bakes.contents) == 1
    assert len(bakes_made) == 1, "the crate bakes once a run"
    flow = session.module.MADE["channel"]
    assert flow._bake.ordinal == second.ordinal


def test_a_row_is_a_view_of_the_bytes_the_crate_filled(opened, bakes_made):
    session = opened("OnlyAFluid")
    bakes, (occurrence,) = _occurrences(session)
    ((velocity, dye),) = bakes_made
    content = bakes.contents[occurrence.content]
    assert content.channels["velocity"]._data is velocity
    assert content.channels["dye"]._data is dye
    row = bakes.row(occurrence.ordinal, 30)
    for name, data in (("velocity", velocity), ("dye", dye)):
        held = row[name]
        assert not held.flags.writeable
        base = held
        while isinstance(base, np.ndarray):
            base = base.base
        assert base is data


@pytest.mark.parametrize("fps", [15, 24, 60])
def test_every_frame_rate_bakes_the_committed_digests(fps):
    case = fluid_determinism.bake("LiteralFlow", fps)
    found = fluid_determinism.problems(case)
    assert not found, fluid_determinism.report(case, found)


def test_a_future_row_is_read_right_after_the_fluid_is_added(opened):
    session = opened("ReadAhead")
    assert session.module.READ["row"] == (60, 60, (16, 16))


def test_an_entry_of_unknown_instant_is_refused(opened):
    with pytest.raises(ValueError, match="instant it did is not known"):
        opened("AssignedDuringAPlay")


def test_the_declaration_is_closed_once_the_fluid_entered(opened):
    line = next(
        number
        for number, text in enumerate(SCENES.read_text().splitlines(), start=1)
        if text.rstrip().endswith("# @entry")
    )
    with pytest.raises(ValueError, match=rf"closed once it enters.*:{line}\b"):
        opened("ObstacleAfterEntry")


def test_a_mobject_s_outline_is_an_obstacle_and_a_hull_paints_dye(opened):
    session = opened("WithAnOutline")
    bakes, (occurrence,) = _occurrences(session)
    content = bakes.contents[occurrence.content]
    declared = session.module.MADE["channel"]._declaration
    ((kind, size, position, angle),) = declared.obstacles
    assert (kind, position, angle) == ("convex_hull", (1.0, 0.5), 0.0)
    assert len(size) % 2 == 0
    assert max(abs(v) for v in size) == 0.125
    velocity = content.channels["velocity"].values
    # The square covers the cells whose centres are inside it: still there.
    assert (velocity[:, 16, 8] == 0).all()
    assert content.channels["dye"].values[0, 4, 6] == np.float32(0.75)


def test_a_copy_is_declared_alike_and_never_entered(opened):
    session = opened("OnlyAFluid")
    flow = session.module.MADE["channel"]
    copied = flow.copy()
    assert copied._declared == flow._declared
    assert copied._bake is None
    assert copied._entered is None
    assert flow._bake is not None
    assert flow._entered is not None
    assert len(session.record.bakes.occurrences) == 1


def test_entry_holds_the_bake_once(opened):
    """Its peak of traced memory is under the content's bytes and 8 MiB: the
    bytes the crate filled are kept, not copied.
    """
    session = opened("Measured")
    peak, content = session.module.PEAK["entry"], session.module.PEAK["content"]
    assert content == 121 * 128 * 64 * 12
    assert peak < content + 8 * 2**20, (peak, content)


# The record's bound on fluid contents


@pytest.fixture
def one_payload(monkeypatch):
    """A bound that holds the small channel's bake exactly once."""
    small = 31 * 16 * 16 * 12
    monkeypatch.setattr(fluid_module, "CONTENT_BOUND", small)
    return small


@pytest.fixture
def small_bound(monkeypatch):
    """A bound that holds the small channel or the large one, not both."""
    small = 31 * 16 * 16 * 12
    large = 31 * 32 * 16 * 12
    monkeypatch.setattr(fluid_module, "CONTENT_BOUND", 200_000)
    assert small < large < 200_000 < small + large
    return 200_000


def test_one_content_entering_twice_is_counted_once(opened, one_payload, bakes_made):
    session = opened("Twice")
    _, (first, second) = _occurrences(session)
    assert first.content == second.content
    assert len(bakes_made) == 1


def test_flows_alike_but_for_their_reference_length_keep_one_payload(
    opened, one_payload, bakes_made
):
    """Their bakes are the same bytes: the record keeps them once, and each
    occurrence keeps its own declaration's digest.
    """
    session = opened("ThreeLengths")
    bakes, occurrences = _occurrences(session)
    assert len(occurrences) == 3
    assert len({o.content for o in occurrences}) == 1
    assert len({o.declaration for o in occurrences}) == 3
    assert len(bakes.contents) == 1
    assert len(bakes_made) == 1
    kept = [
        value for value in bakes.held.values() if isinstance(value, fluid_module._Baked)
    ]
    assert len({id(baked.content) for baked in kept}) == 1
    (content,) = bakes.contents.values()
    assert {id(baked.content.channels["dye"]._data) for baked in kept} == {
        id(content.channels["dye"]._data)
    }
    reynolds = [session.module.MADE[f"length {n}"].reynolds for n in range(3)]
    assert len(set(reynolds)) == 3


def test_a_flow_baked_again_under_another_name_keeps_the_first_payload(
    opened, monkeypatch, bakes_made
):
    """Two declarations that differ in their speed limit miss each other's
    memo and are both baked; their bytes are equal, so the second holds the
    first's payload and the record keeps it once.
    """
    small = 31 * 16 * 16 * 12
    monkeypatch.setattr(fluid_module, "CONTENT_BOUND", 2 * small)
    session = opened("TwoLimits")
    lower, higher = (
        session.module.MADE[name]._declaration for name in ("lower", "higher")
    )
    assert fluid_module.build(lower).identity() == fluid_module.build(higher).identity()
    bakes, occurrences = _occurrences(session)
    assert len(bakes_made) == 2
    kept = [
        bakes.held[fluid_module._FlowKey(fluid_module._flow_digest(d), d.rows)]
        for d in (lower, higher)
    ]
    assert kept[0] is not kept[1]
    assert kept[0].content is kept[1].content
    (content,) = bakes.contents.values()
    assert kept[0].content is content
    assert len({o.content for o in occurrences}) == 1
    assert len({o.declaration for o in occurrences}) == 2


@pytest.mark.parametrize("scene", ["SmallThenLarge", "LargeThenSmall"])
def test_a_second_fluid_past_the_record_s_bound_is_refused(opened, small_bound, scene):
    with pytest.raises(RaisedFinding) as raised:
        opened(scene)
    assert raised.value.code == "sim.grid_limit"
    detail = dict(raised.value.detail)
    assert detail["which"] == "bytes"
    assert detail["limit"] == small_bound
    assert detail["bytes"] == 31 * (16 * 16 + 32 * 16) * 12
    assert detail["ticks"] == 31
    assert "imported as a simulation" in raised.value.fix


def test_a_fluid_whose_own_bake_passes_the_bound_is_refused_where_it_is_made():
    with pytest.raises(RaisedFinding) as raised:
        fluid_scenes.channel(duration=100, cells=(256, 64))
    detail = dict(raised.value.detail)
    assert raised.value.code == "sim.grid_limit"
    assert detail == {
        "which": "bytes",
        "cells": 256 * 64,
        "ticks": 6001,
        "bytes": 6001 * 256 * 64 * 12,
        "limit": fluid_module.CONTENT_BOUND,
    }


def test_more_cells_than_the_limit_are_refused_where_the_fluid_is_made():
    with pytest.raises(RaisedFinding) as raised:
        fluid_scenes.stream(cell=0.015625)
    detail = dict(raised.value.detail)
    assert raised.value.code == "sim.grid_limit"
    assert detail["which"] == "cells"
    assert detail["cells"] == 768 * 192
    assert detail["limit"] == arachne_sim.CELL_LIMIT
    assert detail["ticks"] == 241
    assert f"more than the solver's limit of {arachne_sim.CELL_LIMIT}" in str(
        raised.value
    )
    # The limit itself is admitted (a region of CELL_LIMIT cells).
    side = int(np.sqrt(arachne_sim.CELL_LIMIT))
    Fluid(
        (0, side / 16),
        (0, side / 16),
        cell=0.0625,
        viscosity=0.01,
        speed=1.0,
        length=1.0,
        duration=1 / 60,
    )


@pytest.mark.parametrize(
    ("given", "feature"),
    [
        ({"dimension": 3}, "three_dimensions"),
        ({"z_range": (0, 1)}, "three_dimensions"),
        ({"free_surface": True}, "free_surface"),
        ({"fluids": 2}, "second_fluid"),
    ],
)
def test_what_the_solver_does_not_compute_is_refused_by_name(given, feature):
    with pytest.raises(RaisedFinding) as raised:
        fluid_scenes.channel(**given)
    assert raised.value.code == "sim.flow_unsupported"
    assert dict(raised.value.detail) == {"feature": feature}
    assert "imported as a simulation" in raised.value.fix


def test_a_malformed_declaration_is_a_value_error():
    with pytest.raises(ValueError, match="whole number of cells"):
        fluid_scenes.channel(cell=0.06)
    with pytest.raises(ValueError, match="not 20 by 16"):
        fluid_scenes.channel(cells=(20, 16))
    with pytest.raises(ValueError, match="whole number of ticks"):
        fluid_scenes.channel(duration=0.01)
    with pytest.raises(ValueError, match="a Wall, a Slip, an Inflow or an Outflow"):
        fluid_scenes.channel(top="wall")
    with pytest.raises(ValueError, match="obstacle 0 reaches the left side"):
        fluid_scenes.channel().obstacle(fluid_module.BallShape(0.2, at=(0.0, 0.5)))
    with pytest.raises(TypeError, match="float32|number"):
        fluid_scenes.channel(viscosity="thin")


def test_a_dye_below_0_is_refused_where_it_is_declared():
    """Dye is a concentration: an inflow's, a band's and a region's value
    below 0 are refused, naming the value; 0 is taken.
    """
    concentration = "is a concentration, 0 or more, not"
    with pytest.raises(ValueError, match=f"left side's dye {concentration} -0.5"):
        fluid_scenes.channel(left=Inflow(1.0, dye=-0.5))
    bands = [(0.0, 0.5, 1.0), (0.5, 1.0, -0.25)]
    with pytest.raises(ValueError, match=f"left side's dye {concentration} -0.25"):
        fluid_scenes.channel(left=Inflow(1.0, dye=bands))
    disc = fluid_module.BallShape(0.1, at=(0.5, 0.5))
    with pytest.raises(ValueError, match=f"dye region's value {concentration} -1"):
        fluid_scenes.channel().dye(disc, value=-1)
    fluid_scenes.channel(left=Inflow(1.0, dye=0.0)).dye(disc, value=0.0)


def test_a_circle_is_a_ball_and_an_ellipse_as_wide_as_it_is_high_a_hull():
    """An Ellipse, and a stretched Circle, are Circles, and turned by 45
    degrees each is as wide as it is high: still an outline's hull, while a
    Circle, turned or not, is a ball.
    """
    from arachne.mobject.geometry.arc import Circle, Ellipse

    middle = np.array([0.5, 0.5, 0.0])
    quarter = np.pi / 4
    given = {
        "circle": Circle(radius=0.15).rotate(0.3).move_to(middle),
        "ellipse": Ellipse(width=0.4, height=0.16).rotate(quarter).move_to(middle),
        "stretched": Circle(radius=0.1).stretch(2, 0).rotate(quarter).move_to(middle),
    }
    for name in ("ellipse", "stretched"):
        assert given[name].width == pytest.approx(given[name].height, rel=1e-9)
    obstacles = {}
    for name, mobject in given.items():
        flow = fluid_scenes.channel().obstacle(mobject)
        ((kind, size, position, _),) = flow._declaration.obstacles
        assert position == pytest.approx((0.5, 0.5))
        obstacles[name] = (kind, size)
    assert obstacles["circle"] == ("ball", (pytest.approx(0.15, rel=1e-6),))
    assert obstacles["ellipse"][0] == "convex_hull"
    assert obstacles["stretched"][0] == "convex_hull"


def test_a_region_the_crate_refuses_never_calls_the_start_in_motion():
    calls = []

    def start(x, y):
        calls.append(1)
        return np.zeros_like(x), np.zeros_like(y)

    with pytest.raises(ValueError, match="not 8 by 16"):
        fluid_scenes.channel(cells=(8, 16), velocity=start)
    with pytest.raises(ValueError, match="one or more"):
        Fluid(
            (0, 1e-12),
            (0, 1),
            cell=0.0625,
            viscosity=0.01,
            speed=1.0,
            length=1.0,
            duration=1,
            velocity=start,
        )
    assert calls == []


@pytest.mark.parametrize("given", ["0.5", True, 0.5 + 1j])
def test_a_start_in_motion_holds_numbers_only(given):
    us, vs = [0.0] * (17 * 16), [0.0] * (16 * 17)
    us[3] = given
    with pytest.raises(TypeError, match="a number"):
        fluid_scenes.channel(velocity=(us, vs))
    with pytest.raises(TypeError, match="a number"):
        fluid_scenes.channel(velocity=lambda x, y: ([given] * len(x), [0.0] * len(y)))


def test_the_default_speed_limit_is_twice_the_reference_speed():
    assert fluid_scenes.channel(speed=1.5)._declaration.speed_limit == 3.0
    assert fluid_scenes.channel(speed_limit=4.0)._declaration.speed_limit == 4.0


def test_a_start_in_motion_is_called_once_on_the_faces():
    calls = []

    def start(x, y):
        calls.append((x.copy(), y.copy()))
        return np.full_like(x, 0.5), np.zeros_like(y)

    flow = fluid_scenes.channel(velocity=start)
    ((x, y),) = calls
    assert len(x) == 17 * 16 + 16 * 17
    us, vs = flow._declaration.velocity
    assert np.frombuffer(us, "<f4").tolist() == [0.5] * (17 * 16)
    assert np.frombuffer(vs, "<f4").tolist() == [0.0] * (16 * 17)
    # The first x face is on the left edge, half a cell up; the first y face
    # half a cell in, on the bottom edge.
    assert (x[0], y[0]) == (0.0, 0.03125)
    assert (x[17 * 16], y[17 * 16]) == (0.03125, 0.0)
    given = fluid_scenes.channel(
        velocity=(np.frombuffer(us, "<f4"), np.frombuffer(vs, "<f4"))
    )
    assert given._declared == flow._declared


# The summaries


def test_the_summaries_are_read_while_the_fluid_is_in_the_scene(opened):
    session = opened("Leaving")
    fluid_id = _id(session, "channel")
    read = {q.name: q for q in session.state_at(Fraction(1, 2)).quantities[fluid_id]}
    assert {name: (q.value, q.unit, q.tolerance) for name, q in read.items()} == {
        "fluid.cell": (0.0625, "u", None),
        "fluid.viscosity": (float(np.float32(0.01)), "u^2/s", None),
        "fluid.speed": (1.0, "u/s", None),
        "fluid.length": (0.25, "u", None),
        "fluid.reynolds": (0.25 / float(np.float32(0.01)), "1", None),
    }
    assert fluid_id not in session.state_at(Fraction(3, 2)).quantities


def test_the_stream_declares_its_reynolds_number(opened):
    session = opened("Stream")
    read = {q.name: q for q in session.state_at(1).quantities[_id(session, "stream")]}
    assert (read["fluid.reynolds"].value, read["fluid.reynolds"].unit) == (128.0, "1")
    assert (read["fluid.cell"].value, read["fluid.cell"].unit) == (0.0625, "u")
    assert session.module.MADE["stream"].reynolds == 128.0


# What the bake found


def test_a_scene_holding_only_a_fluid_lints_clean(opened):
    result, found = _simulation(opened("OnlyAFluid"), every_rule=True)
    assert found == []
    assert result.passed, [(f.code, f.message) for f in result.findings]


@pytest.mark.parametrize(
    ("scene", "tick"), [("OverflowingInItsLead", None), ("OverflowingInItsStay", 15)]
)
def test_a_flow_gone_non_finite_is_refused_and_leaves_no_occurrence(
    opened, scene, tick
):
    with pytest.raises(RaisedFinding) as raised:
        opened(scene)
    assert raised.value.code == "sim.unstable"
    detail = dict(raised.value.detail)
    assert detail["signal"] == "flow_non_finite"
    assert (detail["value"], detail["limit"]) == (None, None)
    if tick is None:
        # In the lead: before the first row, at tick 0.
        assert detail["tick"] < 0
        assert "in its lead" in raised.value.what
    else:
        assert detail["tick"] > tick
        assert "into its stay" in raised.value.what
    served = raised.value.finding()
    assert served["message"] == raised.value.what
    assert served["message"].startswith("the fluid's flow went non-finite")
    assert served["fix"] == bakes_module.fix_line(detail)
    assert served["fix"].startswith("Slow the flow")
    assert "body" not in served["fix"]
    assert str(raised.value).endswith(served["fix"])


def test_a_flow_left_non_finite_puts_nothing_in_the_record(monkeypatch):
    """The entry path raises before reserving an ordinal."""
    begun = []
    from arachne.timeline import bake as bake_module

    original = bake_module.Bakes.begin
    monkeypatch.setattr(
        bake_module.Bakes,
        "begin",
        lambda self, live=None: begun.append(1) or original(self, live),
    )
    with pytest.raises(RaisedFinding):
        Session.open(SCENES, "OverflowingInItsStay", config={**SMALL, "frame_rate": 15})
    assert begun == []


def test_a_speed_over_the_limit_in_the_stay_is_found_at_its_row(opened):
    session = opened("FastInItsStay")
    _, (occurrence,) = _occurrences(session)
    speeds = [f for f in occurrence.findings if f.detail["signal"] == "flow_speed"]
    assert speeds, occurrence.findings
    first = speeds[0]
    assert first.row > 0
    assert first.ids == (_id(session, "cavity"),)
    assert first.detail["tick"] == 30 + first.row
    assert first.detail["limit"] == 0.25
    assert first.detail["value"] > 0.25
    _, found = _simulation(session)
    (reported, *_) = [f for f in found if f.detail["signal"] == "flow_speed"]
    assert reported.t_start == Fraction(30 + first.row, 60)
    assert reported.message.endswith(
        f"at tick {30 + first.row}, above its speed_limit of 0.25 u/s"
    )
    assert f"reach {first.detail['value']:.6g} u/s" in reported.fix
    assert "speed_limit" in reported.fix


def test_a_speed_over_the_limit_in_the_lead_is_found_at_the_first_row(opened):
    session = opened("FastInItsLead")
    _, (occurrence,) = _occurrences(session)
    (lead,) = [
        f
        for f in occurrence.findings
        if f.detail["signal"] == "flow_speed" and f.detail["tick"] < 0
    ]
    assert lead.row == 0
    assert -60 <= lead.detail["tick"] < 0
    _, found = _simulation(session)
    (reported,) = [
        f for f in found if f.detail["signal"] == "flow_speed" and f.detail["tick"] < 0
    ]
    assert reported.t_start == 0
    assert f"in its lead, {-lead.detail['tick']} ticks before its first row" in (
        reported.message
    )


def test_a_divergence_over_the_tolerance_reaches_the_lint(opened, monkeypatch):
    """The crate's finding as the engine reads it: one put among its
    findings, at row 5.
    """
    build = fluid_module.build

    class Leaky:
        def __init__(self, crate):
            self._crate = crate

        def __getattr__(self, name):
            return getattr(self._crate, name)

        def findings(self):
            found = self._crate.findings().tolist()
            found.append([5, arachne_sim.FLOW_DIVERGENCE, 0, 0])
            return np.array(found, dtype=np.uint32).reshape(-1, 4)

        def finding_values(self):
            return np.append(self._crate.finding_values(), np.float32(3e-4))

    monkeypatch.setattr(fluid_module, "build", lambda d: Leaky(build(d)))
    session = opened("OnlyAFluid")
    _, found = _simulation(session)
    (finding,) = found
    assert finding.code == "sim.unstable"
    assert finding.objects[0].id == _id(session, "channel")
    assert finding.t_start == Fraction(5, 60)
    assert finding.detail == {
        "tick": 5,
        "signal": "flow_divergence",
        "value": pytest.approx(3e-4),
        "limit": float(arachne_sim.DIV_TOL),
    }
    assert "divergence of 0.0003 at tick 5" in finding.message
    assert "tolerance of 0.0002" in finding.message
    assert "pressure work" in finding.fix


def _inject(monkeypatch, row: int, kind: int, lead: int, value: float) -> None:
    """Every crate built from here finds one more ``(row, kind, lead)``,
    of ``value``.
    """
    build = fluid_module.build

    class Finding:
        def __init__(self, crate):
            self._crate = crate

        def __getattr__(self, name):
            return getattr(self._crate, name)

        def findings(self):
            found = self._crate.findings().tolist()
            found.append([row, kind, lead, 0])
            return np.array(found, dtype=np.uint32).reshape(-1, 4)

        def finding_values(self):
            return np.append(self._crate.finding_values(), np.float32(value))

    monkeypatch.setattr(fluid_module, "build", lambda d: Finding(build(d)))


RAMP = int(arachne_sim.START_RAMP)


@pytest.mark.parametrize(
    ("scene", "row", "lead", "says"),
    [
        # In a lead of one tick from rest: the ramp was cut to it.
        ("ShortLead", 0, 1, "cut"),
        # In the first rows of a stay with no lead, from rest.
        ("OnlyAFluid", 2, 0, "declare"),
        ("OnlyAFluid", RAMP - 1, 0, "declare"),
        # Past them, or a start in motion: the signal's own line.
        ("OnlyAFluid", RAMP, 0, None),
        ("InMotion", 2, 0, None),
    ],
)
def test_a_finding_of_a_start_from_rest_names_the_lead(
    opened, monkeypatch, scene, row, lead, says
):
    assert 0 < 1 < RAMP
    _inject(monkeypatch, row, arachne_sim.FLOW_SPEED, lead, 9.0)
    session = opened(scene)
    _, found = _simulation(session)
    (finding,) = [f for f in found if f.detail["value"] == 9.0]
    own = bakes_module.fix_line(finding.detail)
    assert finding.fix.startswith(own)
    added = finding.fix[len(own) :]
    if says is None:
        assert added == ""
    elif says == "cut":
        assert f"a lead of 1 tick, shorter than the {RAMP} ticks" in added
        assert "start ramp was cut to the lead" in added
        assert f"lengthen the lead to at least {RAMP} ticks (lead={RAMP}/60)" in added
    else:
        assert "no lead" in added
        assert f"declare a lead of at least {RAMP} ticks (lead={RAMP}/60)" in added


def test_a_refusal_in_a_lead_shorter_than_the_ramp_names_the_lead(monkeypatch):
    _inject(monkeypatch, 0, arachne_sim.FLOW_NON_FINITE, 1, float("nan"))
    with pytest.raises(RaisedFinding) as raised:
        Session.open(SCENES, "ShortLead", config={**SMALL, "frame_rate": 15})
    served = raised.value.finding()
    assert served["fix"].startswith(bakes_module.fix_line(raised.value.detail))
    assert "start ramp was cut to the lead" in served["fix"]
    assert str(raised.value).endswith(served["fix"])


# Determinism


def test_the_committed_scene_bakes_its_committed_digests():
    case = fluid_determinism.bake("LiteralFlow")
    found = fluid_determinism.problems(case)
    assert not found, fluid_determinism.report(case, found)


def test_the_committed_scene_finds_what_is_committed():
    """Signal, row and tick exactly; the limit and each value pinned within
    a relative 1e-6 of the committed one (a float32 written as a Python
    float), a value not pinned while it is None.
    """
    (flow,) = fluid_determinism.bake("LiteralFlow")["worlds"]
    committed = fluid_determinism.FOUND[("LiteralFlow", "flow")]
    found = flow["found"]
    assert [f[:3] for f in found] == [c[:3] for c in committed], found
    for f, c in zip(found, committed, strict=True):
        assert f[4] == pytest.approx(c[4], rel=1e-6), found
        if c[3] is not None:
            assert f[3] == pytest.approx(c[3], rel=1e-6), found


def test_the_flow_digest_is_the_crate_s_flow_bytes():
    """The rule the probe's line is read by: the SHA-256 of the crate's
    ``flow_bytes``, which the digest recomputes from a bake's rows.
    """
    declaration = fluid_scenes.channel(duration=0.25)._declaration
    rows = declaration.rows
    velocity, dye = fluid_module.build(declaration).bake(rows)
    nx, ny = declaration.cells
    recomputed = fluid_determinism.flow_bytes(
        np.frombuffer(dye, "<f4").reshape(rows, nx, ny),
        np.frombuffer(velocity, "<f4").reshape(rows, nx, ny, 2),
    )
    assert recomputed == fluid_module.build(declaration).flow_bytes(rows)
    assert hashlib.sha256(recomputed).hexdigest() == fluid_determinism.flow_digest(
        np.frombuffer(dye, "<f4").reshape(rows, nx, ny),
        np.frombuffer(velocity, "<f4").reshape(rows, nx, ny, 2),
    )


def _case(**changed) -> dict:
    (declaration, trace) = fluid_determinism.COMMITTED[("LiteralFlow", "flow")]
    baked = {
        "world": "flow",
        "declaration": declaration,
        "motion": fluid_determinism.FLOW[("LiteralFlow", "flow")],
        "trace": trace,
        "build": fluid_determinism.BUILD,
        "identity": "the identity",
    }
    return {"scene": "LiteralFlow", "worlds": [{**baked, **changed}]}


def test_the_rule_names_what_moved():
    other = "rustc 1.99.1 (58cf8f9c3 2026-10-13); aarch64-apple-darwin; neon"
    assert fluid_determinism.problems(_case()) == []
    (found,) = fluid_determinism.problems(_case(motion="f" * 64))
    assert found.startswith("LiteralFlow flow: FLOW:")
    (found,) = fluid_determinism.problems(_case(declaration="e" * 32))
    assert found.startswith("LiteralFlow flow: DECLARATION:")
    (found,) = fluid_determinism.problems(_case(trace="f" * 32))
    assert found.startswith("LiteralFlow flow: IDENTITY:")
    assert fluid_determinism.problems(_case(trace="f" * 32, build=other)) == []


def test_the_script_writes_the_scene_s_digests(tmp_path, monkeypatch):
    made = {
        "scene": "LiteralFlow",
        "window_ns": [1, 2],
        "worlds": [{"world": "flow", "declaration": "a", "motion": "m", "trace": "b"}],
    }
    monkeypatch.setattr(fluid_determinism, "bake", lambda scene: dict(made))
    out = tmp_path / "flow.json"
    assert fluid_determinism.main(["LiteralFlow", "--out", str(out)]) == 0
    written = json.loads(out.read_text())
    assert written["worlds"][0]["motion"] == "m"
    assert written["problems"]
    assert [p.name for p in tmp_path.iterdir()] == ["flow.json"]


# The declared sides


def test_the_sides_are_held_as_the_crate_takes_them():
    flow = Fluid(
        (0, 2),
        (-0.5, 0.5),
        cell=0.0625,
        viscosity=0.01,
        speed=1.0,
        length=0.25,
        duration=0.25,
        left=Inflow(1.0, dye=[(-0.25, 0.0, 1.0)]),
        right=Outflow(),
        bottom=Wall(0.5),
        top=Slip(),
    )
    assert flow._declaration.sides == (
        ("inflow", 1.0, ((-0.25, 0.0, 1.0),)),
        ("outflow",),
        ("wall", 0.5),
        ("slip",),
    )
    whole = Fluid(
        (0, 2),
        (-0.5, 0.5),
        cell=0.0625,
        viscosity=0.01,
        speed=1.0,
        length=0.25,
        duration=0.25,
        left=Inflow(1.0, dye=0.5),
        right=Outflow(),
    )
    assert whole._declaration.sides[0] == ("inflow", 1.0, ((-0.5, 0.5, 0.5),))
    assert whole._declaration.sides[2:] == (("wall", 0.0), ("wall", 0.0))
