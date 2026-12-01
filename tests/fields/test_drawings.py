"""The picture and the arrows: what they take, where they are, how they move,
what the point query answers for them, and what the content key keys.
Nothing here draws a frame.
"""

from __future__ import annotations

import copy
import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

from arachne import (
    RIGHT,
    UP,
    FieldPicture,
    FieldVectors,
    Formula,
    Square,
    ThreeDAxes,
    Transform,
    X,
    Y,
    sin,
    vec,
)
from arachne.lint.raised import RaisedFinding
from arachne.mobject.fields.drawing import _point_value
from arachne.mobject.three_d.coloring import ScaleColoring
from arachne.quantities import At, PointProbe, value_at
from arachne.session import Session
from arachne.timeline import admission
from arachne.timeline.keys import value_key
from arachne.timeline.record import IDENTITY_FIELDS, STRUCTURE_FIELDS, _omitted_fields

from . import field_scenes
from .field_scenes import SWEEP, WAVE
from .fixtures import PLANE, SPACE, array_grid, bake_grid_rows, sealed_bakes

SCENES = Path(field_scenes.__file__)
SMALL = {"pixel_width": 96, "pixel_height": 54}


def _open(scene: str, rate: int = 60) -> Session:
    admission.DEMOTED.clear()
    return Session.open(SCENES, scene, config={**SMALL, "frame_rate": rate})


@pytest.fixture(scope="module")
def moves():
    session = _open("Moves")
    yield session
    session.close()


@pytest.fixture(scope="module")
def fixtures():
    session = _open("Fixtures", 15)
    yield session
    session.close()


def _ids(session: Session, t=0) -> dict[str, str]:
    return {node.name: node.id for node in session.state_at(t).nodes if node.name}


def _node(session: Session, t, node_id: str):
    return next(node for node in session.state_at(t).nodes if node.id == node_id)


def _query(session: Session, t, node_id, channel, position, space="scene"):
    (found,) = value_at(
        session.record, F(t), [PointProbe(node_id, channel, position, space)]
    )
    return found


def _sweep(x: float, t: F) -> float:
    """``SWEEP``'s x component at source x and the tick of ``t``."""
    tau = F(int(F(t) * 60), 60)
    return (x + 1) * (1 - float(tau))


# Where a drawing is, and how it moves


def test_an_animation_moves_the_placement_and_the_query_follows_it_during_the_move(
    moves,
):
    arrows = _ids(moves)["arrows"]
    # Linear shift by 2 from 1/4 to 5/4: at 3/4 halfway, offset 1.
    for t, dx in ((F(1, 4), 0.0), (F(3, 4), 1.0), (F(5, 4), 2.0)):
        found = _query(moves, t, arrows, "flow", (0.5 + dx, 0.0))
        assert found.value == pytest.approx((_sweep(0.5, t), 0.0, 0.0), abs=1e-12), t


def test_scale_and_rotate_compose_and_stay(moves):
    arrows = _ids(moves)["arrows"]
    left, bottom, right, top = _node(moves, F(5, 4), arrows).scene_box
    centre = np.array([(left + right) / 2, (bottom + top) / 2, 0.0])

    def scaled(p):
        return centre + 0.5 * (np.array(p) + [2.0, 0.0, 0.0] - centre)

    # The scale ends at 7/4, where the rotation begins.
    for t in (F(7, 4),):
        found = _query(moves, t, arrows, "flow", tuple(scaled((0.5, 0.25, 0.0))))
        assert found.value == pytest.approx((_sweep(0.5, t), 0.0, 0.0), abs=1e-12)
    left, bottom, right, top = _node(moves, F(7, 4), arrows).scene_box
    pivot = np.array([(left + right) / 2, (bottom + top) / 2, 0.0])

    def turned(p):
        q = scaled(p) - pivot
        return pivot + np.array([-q[1], q[0], 0.0])

    # The rotation ends at 9/4, where the group's move begins.
    for t in (F(9, 4),):
        found = _query(moves, t, arrows, "flow", tuple(turned((0.5, 0.25, 0.0))))
        assert found.value == pytest.approx((_sweep(0.5, t), 0.0, 0.0), abs=1e-12)


def test_a_move_on_an_ancestor_reaches_the_placement_during_the_move(moves):
    ids = _ids(moves)
    arrows = ids["arrows"]
    member = _node(moves, 0, arrows).children[0]
    left, bottom, right, top = _node(moves, F(5, 4), arrows).scene_box
    centre = np.array([(left + right) / 2, (bottom + top) / 2, 0.0])
    left, bottom, right, top = _node(moves, F(7, 4), arrows).scene_box
    pivot = np.array([(left + right) / 2, (bottom + top) / 2, 0.0])
    source = np.array([0.5, 0.25, 0.0])
    q = centre + 0.5 * (source + [2.0, 0.0, 0.0] - centre) - pivot
    rest = pivot + np.array([-q[1], q[0], 0.0])
    # The group's linear shift UP from 9/4 to 13/4: at 11/4 halfway.
    for t, dy in ((F(11, 4), 0.5), (F(13, 4), 1.0)):
        for node in (arrows, member):
            found = _query(moves, t, node, "flow", tuple(rest + [0.0, dy, 0.0]))
            assert found.value == pytest.approx((_sweep(0.5, t), 0.0, 0.0), abs=1e-12)


def test_a_picture_on_axes_is_placed_by_them_and_turned(moves):
    picture = _ids(moves)["picture"]
    # x_length 4 over 4 units, y_length 2 over 4: (0.5, 0.25) is at (0.5, 0.125).
    found = _query(moves, 0, picture, "height", (0.5, 0.125))
    assert found.value == pytest.approx(math.sin(1.0), abs=1e-15)
    left, bottom, right, top = _node(moves, F(15, 4), picture).scene_box
    pivot = np.array([(left + right) / 2, (bottom + top) / 2])
    q = np.array([0.5, 0.125]) - pivot
    at = pivot + [-q[1], q[0]]
    t = F(17, 4)
    found = _query(moves, t, picture, "height", tuple(at))
    assert found.value == pytest.approx(math.sin(1.0 - 3 * float(t)), abs=1e-12)


def test_members_never_go_without_points_and_keep_their_ids(moves):
    arrows = _ids(moves)["arrows"]
    members = _node(moves, 0, arrows).children
    assert len(members) == 4
    probes = [F(k, 8) for k in range(0, 37)]
    degenerate = 0
    for t in probes:
        root = _node(moves, t, arrows)
        assert root.children == members, t
        boxes = [_node(moves, t, member).scene_box for member in members]
        assert all(box is not None for box in boxes), t
        drawn = [b for b in boxes if b[0] != b[2] or b[1] != b[3]]
        empty = [b for b in boxes if b[0] == b[2] and b[1] == b[3]]
        degenerate += len(empty)
        if drawn:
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
    # A band went empty and back through the moves and the fade.
    assert degenerate > 0


def test_a_drawing_reports_its_sampling_and_time(fixtures):
    ids = _ids(fixtures)
    state = fixtures.state_at(1)
    found = {q.name: q.value for q in state.quantities[ids["baked"]]}
    assert found == {
        "field.samples": (4.0, 3.0),
        "field.spacing": (0.375, 1 / 6),
        "field.time": 1.0,
    }
    arrows = {q.name: q.value for q in state.quantities[ids["flow"]]}
    assert arrows["field.samples"] == (4.0, 2.0)
    assert arrows["field.spacing"] == (0.5, 0.5)


def test_a_scene_of_field_drawings_is_a_cpu_frame(fixtures, moves):
    assert fixtures.route == "cpu"
    assert moves.route == "cpu"


# The point query


def test_a_gridded_answer_names_its_cells_in_scene_and_in_grid_space(fixtures):
    ids = _ids(fixtures)
    baked, held = ids["baked"], ids["held"]
    # The bake's tick 30 at 1/2: sample (2, 2) holds 220 + 30.
    found = _query(fixtures, F(1, 2), baked, "level", (-3.0, 1.0))
    assert (found.value, found.interpolation, found.cells) == (
        250.0,
        "linear",
        ((2, 2),),
    )
    assert found.unit == "K"
    in_grid = _query(fixtures, F(1, 2), baked, "level", (2, 2, 0), "grid")
    assert (in_grid.value, in_grid.cells) == (250.0, ((2, 2),))
    between = _query(fixtures, F(1, 2), baked, "level", (1.5, 0.5), "grid")
    assert between.value == pytest.approx(150 + 5 + 30, abs=1e-12)
    assert between.cells == ((1, 0), (1, 1), (2, 0), (2, 1))
    # The array grid steps every 1/2 s, read linearly between: at 3/4,
    # halfway from step 1 to step 2.
    stepped = _query(fixtures, F(3, 4), held, "level", (0.0, 1.0))
    assert stepped.value == pytest.approx(221.5, abs=1e-12)
    assert _query(fixtures, 1, baked, "level", (-3.0, 2.0)).why == "domain"


def test_a_formula_answers_exactly_and_has_no_grid(moves):
    picture = _ids(moves)["picture"]
    found = _query(moves, 1, picture, "height", (0.0, 0.0), "grid")
    assert (found.result, found.why) == ("unknown", "not_point_readable")
    assert _query(moves, 1, picture, "nothing", (0.0, 0.0)).why == "channel"


def test_the_point_source_answers_outside_in_time_and_in_its_domain():
    bakes, ref = sealed_bakes(bake_grid_rows(PLANE, 30), first_tick=10)
    from arachne.fields import BakeSource

    source = BakeSource(ref, PLANE, {"level": "level"}, units={"level": "K"})
    picture = FieldPicture(
        source,
        "level",
        (-1, 0.5),
        (0.5, 1),
        coloring=ScaleColoring(["#000", "#fff"], range=(0, 400)),
    )
    held = dict(vars(picture))
    held["_field_driven"] = True
    inside = _point_value(held, At.of(F(1, 4), bakes), "level", (0.0, 1.0), "scene")
    # Tick 15 is the stay's row 5.
    assert (inside.value, inside.cells) == (225.0, ((2, 2),))
    late = _point_value(held, At.of(F(1), bakes), "level", (0.0, 1.0), "scene")
    assert (late.result, late.why) == ("outside", "time")
    away = _point_value(held, At.of(F(1, 4), bakes), "level", (5.0, 1.0), "scene")
    assert (away.result, away.why) == ("outside", "domain")


# What a drawing takes


def test_a_scene_s_subclass_of_a_source_is_refused_where_the_drawing_is_made():
    class Mine(Formula):
        pass

    with pytest.raises(TypeError, match="Mine"):
        FieldPicture(Mine(dimension=2, h=X), "h", (0, 1), (0, 1))
    with pytest.raises(TypeError, match="source"):
        FieldPicture(lambda x, y: x, "h", (0, 1), (0, 1))


def _refusal(code: str, made, match: str) -> dict:
    """The detail of the ``code`` finding making ``made()`` raises."""
    with pytest.raises(RaisedFinding, match=match) as raised:
        made()
    assert raised.value.code == code
    assert raised.value.detail["subject"]
    return dict(raised.value.detail)


def test_a_drawing_refuses_what_it_cannot_show_or_sample():
    flow = Formula(dimension=2, flow=vec(-Y, X), h=X)
    found = _refusal(
        "field.unshowable",
        lambda: FieldPicture(flow, "flow", (0, 1), (0, 1)),
        "'flow' is a vector",
    )
    assert (found["channel"], found["rank"], found["shows"]) == (
        "flow",
        "vector",
        ["scalar"],
    )
    found = _refusal(
        "field.unshowable",
        lambda: FieldVectors(flow, "h", (0, 1), (0, 1)),
        "'h' is a scalar",
    )
    assert found["shows"] == ["vector"]
    found = _refusal(
        "field.unshowable",
        lambda: FieldPicture(array_grid(SPACE), "level", (-1, 0), (0.5, 1)),
        "space",
    )
    assert found["dimension"] == 3
    found = _refusal(
        "field.outside",
        lambda: FieldPicture(array_grid(), "level", (-2, 0), (0.5, 1)),
        "domain",
    )
    assert found["why"] == "domain"
    assert found["positions"] > 0
    assert found["domain"] == [[-1.0, 0.5], [0.5, 1.0]]
    found = _refusal(
        "field.unshowable",
        lambda: FieldPicture(flow, "other", (0, 1), (0, 1)),
        "no channel",
    )
    assert (found["channel"], found["rank"]) == ("other", None)
    with pytest.raises(TypeError, match="ThreeDAxes"):
        FieldPicture(flow, "h", (0, 1), (0, 1), axes=ThreeDAxes())
    with pytest.raises(ValueError, match="space"):
        FieldVectors(flow, "flow", (0, 1), (0, 1), z_range=(0, 1))
    for scale in (0, -1, float("nan")):
        with pytest.raises(ValueError, match="length scale"):
            FieldVectors(flow, "flow", (0, 1), (0, 1), length_scale=scale)
    with pytest.raises(ValueError, match="pair"):
        FieldPicture(flow, "h", (0, 1, 2), (0, 1))


def test_what_arrows_admit_is_what_they_read():
    # Read nearest, the grid's cells reach x 0.75 and y 1.125, those edges
    # excluded: a last row of feet on the edge would read nothing.
    source = array_grid(interpolation="nearest")
    with pytest.raises(RaisedFinding, match="field.outside"):
        FieldVectors(source, "flow", (-1.25, 0.75), (0.375, 1.0), step=0.5)
    arrows = FieldVectors(source, "flow", (-1.25, 0.5), (0.375, 0.875), step=0.5)
    assert arrows._field_samples == (4, 2)


def test_a_copy_holds_its_placement_read_only_as_a_drawn_frame_needs():
    # A frame reads the placement; the record holds it by reference, so a
    # copy left where it is must not hold a writable array.
    picture = FieldPicture(WAVE, "height", (-1, 1), (-1, 1), resolution=(4, 4))
    arrows = FieldVectors(SWEEP, "flow", (0, 1), (0, 1), bands=2)
    for drawing in (picture, arrows, *arrows.submobjects):
        twin = copy.deepcopy(drawing)
        assert not np.asarray(twin._field_place).flags.writeable
        assert twin._field_place is drawing._field_place


def test_a_change_that_is_not_affine_is_refused_and_affine_ones_compose():
    picture = FieldPicture(WAVE, "height", (-1, 1), (-1, 1), resolution=(4, 4))
    with pytest.raises(ValueError, match="not affine"):
        picture.apply_function(lambda p: p * p)
    with pytest.raises(ValueError, match="cannot be transformed"):
        Transform(picture, Square()).begin()
    picture.stretch(2, 0).apply_matrix([[0, -1], [1, 0]]).move_to(RIGHT)
    corners = np.asarray(picture.points)
    assert np.allclose(corners.mean(axis=0), [1.0, 0.0, 0.0])
    # Stretched along x, then turned a quarter: 4 units tall, 2 wide.
    assert picture.height == pytest.approx(4.0)
    assert picture.width == pytest.approx(2.0)


def test_a_drawing_of_a_bake_runs_on_scene_time():
    bakes, ref = sealed_bakes(bake_grid_rows(PLANE, 3))
    from arachne.fields import BakeSource

    source = BakeSource(ref, PLANE, {"level": "level"}, units={"level": "K"})
    picture = FieldPicture(
        source,
        "level",
        (-1, 0.5),
        (0.5, 1),
        coloring=ScaleColoring(["#000", "#fff"], range=(0, 400)),
    )
    with pytest.raises(ValueError, match="scene time"):
        picture.start = 1
    with pytest.raises(ValueError, match="scene time"):
        picture.rate = 2


def test_arrows_sit_on_their_feet_and_end_at_the_source_s_vector(fixtures):
    for drawing in fixtures.scene.drawings[2:]:
        shown, time = drawing._field_shows(), drawing._field_time
        place = drawing.placement
        drawn = [b for b in drawing.submobjects if len(np.asarray(b.points)) > 4]
        # Every foot of the fixtures but (0, 0)'s at step 0 has an arrow.
        arrows = sum(len(np.asarray(b.points)) // 28 for b in drawn)
        assert arrows >= drawing._field_samples[0] * drawing._field_samples[1] - 1
        for band in drawn:
            points = np.asarray(band.points)
            polygons = points.reshape(-1, 28, 3)
            feet_scene = (polygons[:, 0] + polygons[:, 24]) / 2
            tips_scene = polygons[:, 12]
            # Back through the placement (a translation here).
            feet = feet_scene - place[:, 3]
            tips = tips_scene - place[:, 3]
            values = shown.read("flow", feet, time).values
            assert np.allclose(tips - feet, values, atol=1e-12, rtol=0)
    baked = fixtures.scene.drawings[3]
    assert baked._field_time == 2
    # The bake's rows are stored with two components, and held so.
    ((_, row),) = baked._field_shows()._arrays
    assert row.shape == (4, 3, 2)


def test_uniform_arrows_in_one_colour_are_one_band():
    session = _open("Uniform")
    try:
        (arrows,) = [n for n in session.state_at(0).nodes if n.name == "arrows"]
        assert len(arrows.children) == 1
    finally:
        session.close()


# The content key


def _key(mob) -> tuple:
    omit = _omitted_fields(mob) | IDENTITY_FIELDS | STRUCTURE_FIELDS
    return tuple(
        (k, value_key(v)[0]) for k, v in sorted(vars(mob).items()) if k not in omit
    )


def test_the_key_moves_with_the_source_the_clock_the_placement_and_the_sampling():
    def made(source=WAVE, resolution=(4, 4)):
        return FieldPicture(source, "height", (-1, 1), (-1, 1), resolution=resolution)

    base = made()
    assert _key(base) == _key(made())
    assert _key(base) == _key(copy.deepcopy(base))
    other = Formula(dimension=2, height=sin(2 * X), units={"height": "u"})
    assert _key(made(other)) != _key(base)
    assert _key(made(resolution=(4, 5))) != _key(base)
    moved = made().shift(UP)
    assert _key(moved) != _key(base)
    started = made()
    started.start = F(1, 2)
    assert _key(started) != _key(base)
    rated = made()
    rated.rate = 2
    assert _key(rated) != _key(base)
    held = made()
    held.running = False
    assert _key(held) != _key(base)
    later = made()
    later._field_follow(F(1, 60))
    assert _key(later) != _key(base)


def test_rows_on_the_drawing_are_keyed_by_the_bake_s_content():
    bakes, ref = sealed_bakes(bake_grid_rows(PLANE, 3))
    from arachne.fields import BakeSource

    source = BakeSource(ref, PLANE, {"level": "level"}, units={"level": "K"})
    rows = [source.resolved(F(k, 60), bakes) for k in (0, 1)]
    assert rows[0].key != rows[1].key
    again, _ = sealed_bakes(bake_grid_rows(PLANE, 3) + 1)
    assert source.resolved(F(0), again).key != rows[0].key


def test_one_bake_s_rows_are_resolved_once_a_tick_and_held_by_every_drawing(
    monkeypatch,
):
    from arachne.fields.gridded import BakeSource

    calls: list[int] = []
    resolved = BakeSource.resolved

    def counted(self, time, bakes):
        calls.append(math.floor(time * 60))
        return resolved(self, time, bakes)

    monkeypatch.setattr(BakeSource, "resolved", counted)
    session = _open("SharedRows")
    try:
        arrows, picture = session.scene.drawings
        assert len(arrows.submobjects) == 128
        # One resolution a tick for the two drawings and the 128 bands.
        assert sorted(calls) == sorted(set(calls))
        assert len(calls) <= 31
        held = arrows._field_shown
        assert held is not None
        assert held.tick == 30
        assert picture._field_shown is held
        assert all(band._field_shown is held for band in arrows.submobjects)
        assert {name for name, _ in held._arrays} == {"level", "flow"}
    finally:
        session.close()


def test_a_cache_brought_in_late_starts_where_it_is_told():
    session = _open("LateCache")
    try:
        ids = _ids(session, 3)
        # Scene second 5/2 is source second 1/2: step 1 of the grid; (-1, 0)
        # is its sample (1, 1).
        found = _query(session, F(5, 2), ids["cache"], "level", (-1.0, 0.0))
        assert found.value == 1200.0
        assert _query(session, 2, ids["cache"], "level", (-1.0, 0.0)).value == 1100.0
        assert _query(session, 3, ids["cache"], "level", (-1.0, 0.0)).value == 1300.0
        values = {
            q.name: q.value for q in session.state_at(F(5, 2)).quantities[ids["cache"]]
        }
        assert F(values["field.time"]).limit_denominator(600) == F(1, 2)
    finally:
        session.close()
