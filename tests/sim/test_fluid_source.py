"""A fluid as a source: its bake read through a gridded source of the field
drawings (:class:`~arachne.fields.BakeSource`), shown by a colour picture of
its dye, by arrows, field lines and a displaced line of its velocity and by
level curves of its dye, and read by the point query; the two pairs of
ranges a drawing takes; a drawing that outlasts the stay; the same frames at
two frame rates and drawn by workers.
"""

from __future__ import annotations

from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

arachne_sim = pytest.importorskip("arachne_sim")

from arachne.fields import BakeSource, ChannelSpec, Grid  # noqa: E402
from arachne.lint.raised import RaisedFinding  # noqa: E402
from arachne.mobject.fields.drawing import _point_value  # noqa: E402
from arachne.mobject.three_d.coloring import to_bytes  # noqa: E402
from arachne.quantities import At, PointProbe, value_at  # noqa: E402
from arachne.routing.route import capabilities  # noqa: E402
from arachne.session import Session  # noqa: E402
from arachne.timeline import admission  # noqa: E402

from ..renderer.test_workers import (  # noqa: E402
    at,
    drawn_by_workers,
    drawn_here,
    renders,
)
from . import fluid_scenes  # noqa: E402

SCENES = Path(fluid_scenes.__file__)
SMALL = {"pixel_width": 96, "pixel_height": 54}
#: 67.5 pixels a unit: a quarter-unit cell is 16.875 pixels a side.
LARGE = {"pixel_width": 960, "pixel_height": 540}


@pytest.fixture
def opened():
    sessions: list[Session] = []
    admission.DEMOTED.clear()

    def open_scene(name: str, *, fps: int = 15, size=SMALL) -> Session:
        session = Session.open(SCENES, name, config={**size, "frame_rate": fps})
        sessions.append(session)
        return session

    yield open_scene
    for session in sessions:
        session.close()
    admission.DEMOTED.clear()


def _id(session: Session, mobject) -> str:
    return session.record.origin(mobject).id


def _query(session: Session, t, mobject, channel: str, position) -> object:
    (found,) = value_at(
        session.record, F(t), [PointProbe(_id(session, mobject), channel, position)]
    )
    return found


def _row(session: Session, fluid, t):
    """The fluid's bake's row at the tick of ``t``."""
    return session.record.bakes.row(fluid._bake.ordinal, int(F(t) * 60))


def _pixel(pixels: np.ndarray, x: float, y: float) -> np.ndarray:
    """The pixel of ``pixels`` (the frame 8 units tall) at scene ``(x, y)``."""
    height, width = pixels.shape[:2]
    frame_width = 8 * width / height
    column = int((x + frame_width / 2) / frame_width * width)
    row = int((4 - y) / 8 * height)
    return pixels[row, column].astype(int)


# The source and the ranges


def test_the_source_is_a_bake_source_over_the_stay_s_cells(opened):
    session = opened("Shown")
    flow = session.module.MADE["stream"]
    source = flow.source
    assert isinstance(source, BakeSource)
    assert source.bake == flow._bake
    assert source.grid == Grid((192, 48), (-5.96875, -1.46875), (0.0625, 0.0625))
    assert source.interpolation == "linear"
    assert dict(source.channels()) == {
        "velocity": ChannelSpec("vector", "u/s"),
        "dye": ChannelSpec("scalar", "1"),
    }
    assert source.span(session.record.bakes) == (F(0), F(4))
    # Each drawing holds the fluid's source.
    for drawing in session.module.SHOWN.values():
        assert drawing.source.key == source.key


def test_a_fluid_has_no_source_before_it_enters_the_scene():
    flow = fluid_scenes.channel()
    with pytest.raises(ValueError, match="add the fluid to the scene, then make"):
        flow.source  # noqa: B018


def test_a_drawing_takes_the_edges_and_a_reader_at_the_ends_the_centres():
    flow = fluid_scenes.stream()
    assert flow.cells == (192, 48)
    assert flow.x_range == (-6.0, 6.0)
    assert flow.y_range == (-1.5, 1.5)
    assert flow.inner_x_range == (-5.96875, 5.96875)
    assert flow.inner_y_range == (-1.46875, 1.46875)


def test_the_edges_are_the_cells_the_solver_computed():
    """Declared as 2.4 wide in cells of 0.1, the region is 24 cells of the
    cell's single-precision value: its edges are those of its cells, so a
    picture over them, a picture cell a fluid cell, samples at their
    centres (the declared width, stored, would put the last centre past
    the last sample).
    """
    cell = float(np.float32(0.1))
    flow = fluid_scenes.Fluid(
        (0, 2.4), (0, 1.6), cell=0.1, viscosity=0.01, speed=1.0, length=1.0, duration=1
    )
    assert flow.cells == (24, 16)
    assert flow.x_range == (0.0, 24 * cell)
    assert flow.x_range[1] != float(np.float32(2.4))
    assert flow.inner_x_range == (cell / 2, cell / 2 + 23 * cell)


def test_a_picture_over_inexact_edges_reads_each_cell_at_its_centre(opened):
    session = opened("Inexact")
    flow = session.module.MADE["inexact"]
    picture = session.module.SHOWN["picture"]
    source = flow.source
    for cells in ((0, 0), (23, 15), (11, 7)):
        position = source.grid.from_grid(cells)[:2]
        found = _query(session, 0, picture, "dye", position)
        assert found.cells == (cells,), cells
    # The last cell's dye, 1, read at the picture's last centre.
    last = _query(session, F(1, 4), picture, "dye", source.grid.from_grid((23, 15))[:2])
    assert last.value == 1.0


# The point query


@pytest.mark.parametrize("scene", ["Shown", "Traced"])
def test_a_query_reads_the_bake_at_a_centre_and_between_four(opened, scene):
    session = opened(scene)
    flow = session.module.MADE["stream"]
    grid = flow.source.grid
    row = _row(session, flow, 2)
    for drawing in session.module.SHOWN.values():
        at_centre = grid.from_grid((40, 20))[:2]
        dye = _query(session, 2, drawing, "dye", at_centre)
        assert (dye.value, dye.unit, dye.interpolation, dye.cells) == (
            float(row["dye"][40, 20]),
            "1",
            "linear",
            ((40, 20),),
        )
        velocity = _query(session, 2, drawing, "velocity", at_centre)
        u, v = (float(c) for c in row["velocity"][40, 20])
        assert velocity.value == (u, v, 0.0)
        assert velocity.unit == "u/s"
        between = grid.from_grid((40.5, 20.5))[:2]
        four = ((40, 20), (40, 21), (41, 20), (41, 21))
        dye = _query(session, 2, drawing, "dye", between)
        assert dye.cells == four
        expected = np.mean([float(row["dye"][i, j]) for i, j in four])
        assert dye.value == pytest.approx(expected, abs=1e-12)
        velocity = _query(session, 2, drawing, "velocity", between)
        assert velocity.cells == four
        mean = np.mean([row["velocity"][i, j].astype(float) for i, j in four], axis=0)
        assert velocity.value == pytest.approx((*mean, 0.0), abs=1e-12)


def test_upstream_of_the_box_the_stream_runs_at_its_inflow_s_speed(opened):
    session = opened("Shown")
    picture = session.module.SHOWN["picture"]
    found = _query(session, 2, picture, "velocity", (-5.0, 0.1))
    assert found.result == "value"
    assert (found.interpolation, len(found.cells)) == ("linear", 4)
    assert found.value == pytest.approx((1.0, 0.0, 0.0), abs=0.2)


def test_a_query_is_outside_past_the_grid_and_past_the_stay(opened):
    session = opened("Shown")
    picture, arrows = (session.module.SHOWN[n] for n in ("picture", "arrows"))
    for drawing in (picture, arrows):
        # Past the region, and within it but past the outermost centres,
        # where no four centres surround a point.
        for position in ((6.5, 0.0), (-5.99, 0.0), (0.0, 1.49)):
            found = _query(session, 1, drawing, "dye", position)
            assert (found.result, found.why) == ("outside", "domain"), position
        held = dict(vars(drawing))
        held["_field_driven"] = True
        bakes = session.record.bakes
        inside = _point_value(held, At.of(F(4), bakes), "dye", (0.0, 1.0), "scene")
        assert inside.result == "value"
        # The stay's last tick is 4 s: a tick after it is outside in time.
        late = _point_value(held, At.of(F(241, 60), bakes), "dye", (0.0, 1.0), "scene")
        assert (late.result, late.why) == ("outside", "time")


@pytest.mark.parametrize(
    ("scene", "name", "kind"),
    [
        ("Outlasting", "picture", "FieldPicture"),
        ("OutlastingLines", "lines", "FieldLines"),
        ("OutlastingContours", "contours", "FieldContours"),
        ("OutlastingDisplaced", "displaced", "Displaced"),
    ],
)
def test_a_drawing_that_outlasts_the_stay_is_refused_naming_its_range(
    opened, scene, name, kind
):
    # Shown past its stay, the drawing's finding is recorded, the record kept
    # whole, and no frame of the scene drawn.
    session = opened(scene)
    (finding,) = (
        found
        for call in session.record.bridge.calls
        if call.kind == "found"
        for reading in call.readings
        for found in (reading.values or {}).get("findings", ())
        if found.code == "field.outside"
    )
    assert finding.severity == "error"
    assert finding.detail["subject"] == _id(session, session.module.SHOWN[name])
    assert f"a {kind} would show its source at source time" in finding.message
    assert finding.detail["why"] == "time"
    assert finding.detail["span"] == [0.0, 1.0]
    assert "outside the source's time, from 0 s to 1 s" in finding.message
    with pytest.raises(RaisedFinding) as raised:
        session.frame(F(3, 2))
    assert raised.value.code == "field.outside"


# What is drawn


@pytest.mark.parametrize("t", [F(0), F(1, 2)])
def test_each_painted_cell_is_drawn_in_its_value_s_colour(opened, t):
    session = opened("Painted", size=LARGE)
    flow = session.module.MADE["painted"]
    picture = session.module.SHOWN["picture"]
    row = _row(session, flow, t)
    pixels = np.asarray(session.frame(t).convert("RGBA"))
    grid = flow.source.grid
    for (i, j), painted in fluid_scenes.PAINTED.items():
        value = float(row["dye"][i, j])
        if t == 0:
            assert value == float(np.float32(painted)), (i, j)
        expected = to_bytes(picture.coloring.evaluate(np.array([value])))[0]
        drawn = _pixel(pixels, *grid.from_grid((i, j))[:2])
        # Compositing may round a channel by one.
        assert np.abs(drawn - expected.astype(int)).max() <= 1, (t, i, j)


def test_a_picture_given_the_inner_ranges_draws_the_painted_cells_otherwise(opened):
    session = opened("PaintedInner", size=LARGE)
    flow = session.module.MADE["painted"]
    picture = session.module.SHOWN["picture"]
    pixels = np.asarray(session.frame(0).convert("RGBA"))
    grid = flow.source.grid
    off = 0
    for (i, j), painted in fluid_scenes.PAINTED.items():
        expected = to_bytes(picture.coloring.evaluate(np.array([painted])))[0]
        drawn = _pixel(pixels, *grid.from_grid((i, j))[:2])
        off += int(np.abs(drawn - expected.astype(int)).max() > 1)
    assert off > 0


def test_an_arrow_shows_the_velocity_at_its_foot(opened):
    session = opened("Shown")
    flow = session.module.MADE["stream"]
    grid = flow.source.grid
    time, bands = session.module.READ["arrows"]
    row = _row(session, flow, time)
    drawn = 0
    for points in bands:
        if len(points) % 28:
            continue  # a band with no arrow
        for arrow in points.reshape(-1, 28, 3):
            # The shaft's two corners at the foot, either side of it; the tip.
            foot = (arrow[0] + arrow[24]) / 2
            tip = arrow[12]
            # The foot is on the lattice of feet: from the first centre, a
            # whole number of steps of 8 cells along each axis.
            cells = (foot[:2] - np.array(grid.origin)) / np.array(grid.spacing)
            steps = np.round(cells / 8)
            assert np.abs(cells - 8 * steps).max() <= 1e-9, foot
            i, j = (int(c) for c in 8 * steps)
            assert 0 <= i < 192, foot
            assert 0 <= j < 48, foot
            u, v = (float(c) for c in row["velocity"][i, j])
            assert tip - foot == pytest.approx((u, v, 0.0), abs=1e-9), (i, j)
            drawn += 1
    # One arrow at each foot, every 8 cells, where the flow moves.
    feet = row["velocity"][::8, ::8]
    assert drawn == int(np.count_nonzero(np.linalg.norm(feet, axis=-1)))
    assert drawn > 100


def test_lines_level_curves_and_a_displaced_line_of_a_fluid_take_the_inner_ranges(
    opened,
):
    # Each is made of the fluid's source over the span between its outermost
    # centres; made over the region's edges, it would read half a cell
    # outside, and is refused where it is made.
    session = opened("Traced")
    flow = session.module.MADE["stream"]
    (x0, x1), (y0, y1) = flow.inner_x_range, flow.inner_y_range
    assert sorted(session.module.REFUSED) == sorted(fluid_scenes.TRACED_COLOURS)
    for name in fluid_scenes.TRACED_COLOURS:
        drawing = session.module.SHOWN[name]
        assert drawing.source.key == flow.source.key, name
        refused = session.module.REFUSED[name]
        assert refused.code == "field.outside", name
        assert refused.detail["why"] == "domain", name
        assert refused.detail["domain"] == [[x0, y0], [x1, y1]], name


def test_lines_level_curves_and_a_displaced_line_of_a_fluid_draw(opened):
    # Each drawing's own colour is drawn within its box: red lines, green
    # level curves, a blue line.
    session = opened("Traced", size=LARGE)
    t = F(2)
    pixels = np.asarray(session.frame(t).convert("RGBA"))[..., :3].astype(int)
    nodes = {node.id: node for node in session.state_at(t).nodes}
    for name, colour in fluid_scenes.TRACED_COLOURS.items():
        # The one channel of the colour at full intensity.
        channel = [colour[1:3], colour[3:5], colour[5:7]].index("FF")
        node = nodes[_id(session, session.module.SHOWN[name])]
        left, top, right, bottom = (int(round(v)) for v in node.screen_box)
        region = pixels[top : bottom + 1, left : right + 1].reshape(-1, 3)
        others = np.delete(region, channel, axis=1)
        own = (region[:, channel] > 200) & (others < 80).all(axis=1)
        assert int(own.sum()) > 100, (name, int(own.sum()))


def test_an_instant_two_frame_rates_share_draws_the_same_bytes(opened):
    slow, fast = opened("Shown", fps=15), opened("Shown", fps=60)
    for t in (F(0), F(4, 3), F(2), F(4)):
        assert np.array_equal(np.asarray(slow.frame(t)), np.asarray(fast.frame(t))), t


def test_a_scene_showing_a_fluid_is_a_cpu_frame(opened):
    session = opened("Shown")
    assert session.route == "cpu"
    assert capabilities(session.record) == {}


# Drawn by workers


def test_workers_draw_a_moving_fluid_s_picture_as_one_process_does(tmp_path):
    # Each render in a process of its own: the workers fork from a process
    # that has drawn nothing, so every frame they draw reads the bake there.
    found = []
    for workers in (1, 2):
        where = tmp_path / f"workers-{workers}"
        where.mkdir()
        found += renders(where, "TwoPlays", [at(workers)], file=SCENES)
    one, two = found
    drawn_here(one)
    drawn_by_workers(two, 2)
    assert all(worker["frames"] > 0 for worker in two["workers"])
    assert two["movie"]["frames"] == one["drawn"]
    # The picture moves: its frames are not all one.
    assert len(set(one["drawn"])) > 1
    assert one["contents"] == two["contents"]
    assert len(one["contents"]) == 1
