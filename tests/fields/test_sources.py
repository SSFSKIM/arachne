"""Field sources: formulas evaluated exactly, grids read by one layout and one
reading, stepped in time, and only the engine's classes as sources.
"""

from __future__ import annotations

import math
import pickle
from fractions import Fraction

import numpy as np
import pytest

from arachne.fields import (
    ArraySource,
    BakeSource,
    Formula,
    Grid,
    Source,
    T,
    X,
    Y,
    Z,
    abs_,
    atan2,
    cos,
    dot,
    exp,
    maximum,
    norm,
    read_linear,
    read_nearest,
    sin,
    source_class,
    sqrt,
    vec,
    where,
)
from arachne.fields.expr import Op
from arachne.fields.source import Box, checked_source, positions_of
from arachne.timeline.bake import BakeRef, Bakes

from .fixtures import (
    PLANE,
    SPACE,
    array_grid,
    bake_grid_rows,
    flat_step,
    scalar_step,
    sealed_bakes,
    vector_step,
)


def _at(source: Source, channel: str, *points, time=0, **kwargs):
    return source.read(channel, np.array(points, dtype=float), Fraction(time), **kwargs)


# Formulas


def test_a_formula_is_evaluated_exactly_at_every_point_and_time():
    wave = Formula(dimension=2, height=sin(2 * X - 3 * T), units={"height": "u"})
    found = _at(wave, "height", (0.5, 0.0, 0.0), (-1.0, 2.0, 0.0), time=1)
    assert found.how == "exact"
    assert found.cells == ()
    assert not found.time_outside
    assert found.inside.tolist() == [True, True]
    assert abs(found.values[0] - math.sin(2 * 0.5 - 3)) <= 1e-15
    assert abs(found.values[1] - math.sin(-2 - 3)) <= 1e-15
    assert wave.channels()["height"].unit == "u"
    assert wave.span() is None
    assert wave.domain() is None
    assert wave.resolved(Fraction(1), None) is wave


def test_the_table_of_functions_and_vectors():
    field = Formula(
        dimension=3,
        bump=exp(-(X**2) - Y**2) * cos(Z) + abs_(X - 1) + atan2(Y, X),
        clipped=maximum(X, 0) + where(Y > 0, 1, -1) + sqrt(4),
        flow=vec(-Y, X, T),
        size=norm(vec(X, Y, Z)) + dot(vec(1, 0, 0), vec(X, Y, Z)),
    )
    point = (0.5, -2.0, 1.0)
    x, y, z = point
    read = {
        name: _at(field, name, point, time=3).values[0] for name in field.channels()
    }
    expected_bump = (
        math.exp(-(x**2) - y**2) * math.cos(z) + abs(x - 1) + math.atan2(y, x)
    )
    assert abs(read["bump"] - expected_bump) <= 1e-15
    assert read["clipped"] == x - 1 + 2
    assert read["flow"].tolist() == [2.0, 0.5, 3.0]
    assert abs(read["size"] - (math.sqrt(x * x + y * y + z * z) + x)) <= 1e-15
    assert field.channels()["flow"].rank == "vector"
    assert field.channels()["clipped"].unit == "1"


def test_the_functions_compute_at_once_on_numbers_and_arrays():
    assert sin(0.5) == math.sin(0.5)
    assert type(exp(1)) is float
    assert np.array_equal(cos(np.array([0.0, np.pi])), np.cos([0.0, np.pi]))
    assert atan2(1.0, 1.0) == math.atan2(1.0, 1.0)
    assert np.array_equal(vec(1, 2), [1.0, 2.0, 0.0])
    assert isinstance(sin(X), Op)


def test_ranks_are_checked_as_an_expression_is_built():
    with pytest.raises(ValueError, match="dot"):
        vec(X, Y, Z) * vec(X, Y, Z)
    with pytest.raises(ValueError, match="scalars"):
        sin(vec(X, Y, Z))
    with pytest.raises(ValueError, match="two scalars or two vectors"):
        vec(X, Y, Z) + 1
    with pytest.raises(TypeError, match="truth value"):
        bool(X < 1)
    with pytest.raises(TypeError, match="numbers"):
        X + np.array([1.0, 2.0])


def test_a_formula_in_the_plane_has_no_third_axis():
    with pytest.raises(ValueError, match="reads Z"):
        Formula(dimension=2, h=X + Z)
    with pytest.raises(ValueError, match="third component"):
        Formula(dimension=2, flow=vec(X, Y, 1))
    flat = Formula(dimension=2, flow=vec(-Y, X))
    assert _at(flat, "flow", (1.0, 2.0, 5.0)).values[0].tolist() == [-2.0, 1.0, 0.0]


def test_a_formula_s_domain_answers_outside():
    disc = Formula(dimension=2, h=X + Y, domain=((-1, 1), (0, 2)))
    found = _at(disc, "h", (0.0, 1.0), (2.0, 1.0))
    assert found.inside.tolist() == [True, False]
    assert found.values[0] == 1.0
    assert math.isnan(found.values[1])


def test_two_formulas_alike_are_one_value():
    first = Formula(dimension=2, h=sin(X) * 2, units={"h": "u"})
    second = Formula(dimension=2, h=sin(X) * 2, units={"h": "u"})
    other = Formula(dimension=2, h=sin(X) * 2.5, units={"h": "u"})
    assert first == second
    assert hash(first) == hash(second)
    assert first.key == second.key != other.key
    assert (
        Formula(dimension=2, h=X, units={"h": "u"}).key != Formula(dimension=2, h=X).key
    )


# Only the engine's classes


def test_a_scene_s_subclass_of_a_source_or_a_node_is_refused():
    class MyFormula(Formula):
        pass

    mine = MyFormula(dimension=2, h=X)
    with pytest.raises(TypeError, match="MyFormula"):
        checked_source(mine)

    class MyOp(Op):
        pass

    with pytest.raises(TypeError, match="MyOp"):
        Formula(dimension=2, h=MyOp("sin", (X,)))
    with pytest.raises(TypeError, match="MyOp"):
        sin(MyOp("sin", (X,)))


def test_source_class_refuses_a_class_outside_the_engine():
    class Elsewhere(Source):
        pass

    with pytest.raises(ValueError, match="engine's own"):
        source_class(Elsewhere)
    with pytest.raises(TypeError):
        source_class(int)


def test_a_source_is_immutable_and_copies_are_itself():
    wave = Formula(dimension=2, h=X)
    with pytest.raises(AttributeError):
        wave.dimension = 3
    import copy

    assert copy.deepcopy(wave) is wave


# The layout and the reading


def test_nearest_reads_the_sample_by_axis_and_names_its_cell():
    values = scalar_step(PLANE, 0)
    # (0.0, 1.0): cells (2, 2); a swapped axis would read (2, 2) only by luck,
    # so read (0.5, 0.75) too: cells (3, 1).
    found = read_nearest(values, PLANE, [(0.0, 1.0), (0.5, 0.75)], cells=True)
    assert found.values.tolist() == [220.0, 310.0]
    assert found.cells == (((2, 2),), ((3, 1),))
    # Half a spacing past the outermost centre is inside; beyond, outside.
    edge = read_nearest(
        values, PLANE, [(-1.25, 0.5), (-1.3, 0.5), (0.5, 1.2)], cells=True
    )
    assert edge.inside.tolist() == [True, False, False]
    assert edge.cells[1:] == ((), ())


def test_linear_interpolates_along_each_axis_between_centres_only():
    values = scalar_step(PLANE, 0)
    found = read_linear(values, PLANE, [(-0.75, 0.625)], cells=True)
    # Halfway between i 0 and 1 and between j 0 and 1.
    assert found.values[0] == pytest.approx(55.0, abs=1e-12)
    assert found.cells == (((0, 0), (0, 1), (1, 0), (1, 1)),)
    on = read_linear(values, PLANE, [(-0.5, 0.75)], cells=True)
    assert on.values[0] == 110.0
    assert on.cells == (((1, 1),),)
    last = read_linear(values, PLANE, [(0.5, 1.0)], cells=True)
    assert last.values[0] == 320.0
    assert last.cells == (((3, 2),),)
    outside = read_linear(values, PLANE, [(-1.1, 0.5), (0.6, 0.5)])
    assert outside.inside.tolist() == [False, False]
    assert np.isnan(outside.values).all()


def test_a_sample_computed_by_its_spacing_reads_exactly():
    grid = Grid((5, 5), (0.1, 0.1), (0.3, 0.3))
    values = np.arange(25.0).reshape(5, 5)
    point = (0.1 + 0.3 * 2, 0.1 + 0.3 * 4)
    found = read_linear(values, grid, [point], cells=True)
    assert found.values[0] == values[2, 4]
    assert found.cells == (((2, 4),),)


def test_a_vector_layout_has_three_trailing_components():
    flow = array_grid()
    found = _at(flow, "flow", (0.0, 1.0), cells=True)
    assert found.values.shape == (1, 3)
    assert found.values[0].tolist() == [2.0, 2.0, 0.0]


def _storage(array: np.ndarray) -> object:
    while isinstance(array, np.ndarray) and array.base is not None:
        array = array.base
    return array


def test_a_plane_vector_stored_with_two_components_reads_with_three():
    """A vector channel on a plane grid may leave out its third component,
    ``[nx, ny, 2]``; it reads, and comes back whole, with three, z 0, as an
    array grid and as a bake's rows, which the drawing holds uncopied.
    """
    held = ArraySource(
        PLANE,
        {"flow": np.stack([flat_step(PLANE, k) for k in range(3)])},
        units={"flow": "u/s"},
        step=0.5,
    )
    bakes, ref = sealed_bakes(
        np.stack([flat_step(PLANE, k) for k in range(4)]), channel="flow", unit="u/s"
    )
    baked = BakeSource(
        ref, PLANE, {"flow": "flow"}, units={"flow": "u/s"}, ranks={"flow": "vector"}
    )
    rows = baked.resolved(Fraction(2, 60), bakes)
    for source, time, step in (
        (held, 1, 2),
        (baked, Fraction(2, 60), 2),
        (rows, Fraction(2, 60), 2),
    ):
        assert source.channels()["flow"].rank == "vector"
        found = _at(
            source, "flow", (0.0, 1.0), (-1.0, 0.5), time=time, bakes=bakes, cells=True
        )
        assert found.values.shape == (2, 3)
        assert found.values.tolist() == [[2.0 + step, 2.0, 0.0], [0.0 + step, 0.0, 0.0]]
        whole = source.grid_values("flow", Fraction(time), bakes=bakes)
        assert whole.shape == (4, 3, 3)
        assert not whole.flags.writeable
        np.testing.assert_array_equal(whole, vector_step(PLANE, step))
    # Between two steps, linear in time, still three components.
    between = _at(held, "flow", (0.0, 1.0), time=Fraction(3, 4))
    assert between.values.tolist() == [[3.5, 2.0, 0.0]]
    # The rows a drawing records keep the bake's two components, a view of
    # the content's bytes: no padded copy is stored.
    ((name, stored),) = rows._arrays
    assert stored.shape == (4, 3, 2)
    assert isinstance(_storage(stored), bytes)
    # Two components are the plane's only: in space a vector has three.
    with pytest.raises(ValueError, match="vector one"):
        ArraySource(SPACE, {"v": np.zeros((4, 3, 2, 2))}, units={"v": "u"})


def test_a_grid_in_space_reads_its_three_unequal_axes():
    source = array_grid(SPACE, steps=2)
    # i 1, j 2, k 1: 100 + 20 + 1.
    found = _at(source, "level", (-0.5, 1.0, 0.0), cells=True)
    assert found.values[0] == 121.0
    assert found.cells == (((1, 2, 1),),)
    whole = source.grid_values("level", Fraction(0))
    assert whole.shape == (4, 3, 2)
    assert not whole.flags.writeable
    assert whole[1, 2, 1] == 121.0
    assert whole[3, 0, 0] == 300.0
    later = source.grid_values("level", Fraction(1, 2))
    assert later[1, 2, 1] == 1121.0


# Steps in time


def test_steps_read_by_the_declared_rule_and_outside_after_the_last():
    point = (-1.0, 0.5)
    for between, at_quarter in (("previous", 0.0), ("nearest", 1.0), ("linear", 0.5)):
        source = array_grid(between=between)
        assert _at(source, "level", point, time=Fraction(1, 4)).values[0] == at_quarter
        assert _at(source, "level", point, time=Fraction(1, 2)).values[0] == 1.0
        assert _at(source, "level", point, time=1).values[0] == 2.0
        late = _at(source, "level", point, time=Fraction(11, 10))
        assert late.time_outside
        assert np.isnan(late.values).all()
        early = _at(source, "level", point, time=Fraction(-1, 10))
        assert early.time_outside
    assert array_grid().span() == (Fraction(0), Fraction(1))
    with pytest.raises(ValueError, match="outside"):
        array_grid().grid_values("level", Fraction(2))


def test_an_array_written_after_the_source_was_made_does_not_change_it():
    values = np.zeros((3, 2))
    source = ArraySource(Grid((3, 2), (0, 0), 1), {"v": values}, units={"v": "1"})
    before = source.key
    values[1, 1] = 9.0
    assert _at(source, "v", (1.0, 1.0)).values[0] == 0.0
    assert source.key == before
    held = source.grid_values("v", Fraction(0))
    with pytest.raises(ValueError):
        held[0, 0] = 1.0


def test_a_source_survives_pickling_read_only():
    source = array_grid()
    again = pickle.loads(pickle.dumps(source))
    assert again == source
    assert not again.grid_values("level", Fraction(0)).flags.writeable
    assert pickle.loads(pickle.dumps(Formula(dimension=2, h=X))) == Formula(
        dimension=2, h=X
    )


def test_a_layout_of_another_shape_is_refused():
    with pytest.raises(ValueError, match="shape"):
        ArraySource(PLANE, {"v": np.zeros((3, 4))}, units={"v": "1"})
    with pytest.raises(ValueError, match="Units"):
        ArraySource(PLANE, {"v": np.zeros((4, 3))}, units={})


# A bake's grid


def test_a_bake_is_read_by_tick_previous_and_outside_its_stay():
    bakes, ref = sealed_bakes(bake_grid_rows(PLANE, 30), first_tick=10)
    source = BakeSource(ref, PLANE, {"level": "level"}, units={"level": "K"})
    assert source.span(bakes) == (Fraction(10, 60), Fraction(39, 60))
    # Tick 12 is row 2; between ticks, the earlier.
    found = _at(
        source, "level", (0.0, 1.0), time=Fraction(25, 120), bakes=bakes, cells=True
    )
    assert found.values[0] == 222.0
    assert found.cells == (((2, 2),),)
    assert _at(source, "level", (0.0, 1.0), time=0, bakes=bakes).time_outside
    assert _at(source, "level", (0.0, 1.0), time=1, bakes=bakes).time_outside
    with pytest.raises(ValueError, match="bakes"):
        _at(source, "level", (0.0, 1.0), time=Fraction(1, 5))


def test_a_bake_s_rows_resolved_are_views_of_the_content_s_bytes():
    bakes, ref = sealed_bakes(bake_grid_rows(SPACE, 4))
    source = BakeSource(ref, SPACE, {"level": "level"}, units={"level": "K"})
    rows = source.resolved(Fraction(2, 60), bakes)
    assert not rows.needs_bakes()
    whole = rows.grid_values("level", Fraction(2, 60))
    assert whole.shape == (4, 3, 2)
    assert whole[1, 2, 1] == 2121.0
    base = whole
    while isinstance(base, np.ndarray) and base.base is not None:
        base = base.base
    assert isinstance(base, bytes)
    assert (
        _at(rows, "level", (-0.5, 1.0, 0.0), time=Fraction(2, 60)).values[0] == 2121.0
    )
    # Rows of one tick are read at that tick only.
    assert _at(rows, "level", (-0.5, 1.0, 0.0), time=Fraction(3, 60)).time_outside
    assert rows.key != source.resolved(Fraction(3, 60), bakes).key
    assert rows.key == source.resolved(Fraction(5, 120), bakes).key


def test_a_bake_s_row_of_another_rank_is_refused():
    bakes, ref = sealed_bakes(bake_grid_rows(PLANE, 2))
    source = BakeSource(
        ref, PLANE, {"level": "level"}, units={"level": "K"}, ranks={"level": "vector"}
    )
    with pytest.raises(ValueError, match="scalar"):
        _at(source, "level", (0.0, 1.0), bakes=bakes)


# What a source holds is the engine's, and nothing can change it


def _cannot_write(array: np.ndarray) -> None:
    with pytest.raises(ValueError, match="WRITEABLE"):
        array.setflags(write=True)


def test_a_source_s_arrays_cannot_be_made_writable_through_any_holder():
    source = array_grid()
    given = source.grid_values("level", Fraction(1, 2))
    for array in (given, given.base, *(a for _, a in source._arrays)):
        _cannot_write(array)
    # Made again from a pickle, its arrays are as sealed.
    again = pickle.loads(pickle.dumps(source))
    whole = again.grid_values("flow", Fraction(0))
    _cannot_write(whole)
    _cannot_write(whole.base)
    # A blended step and a padded vector are handed over sealed too.
    _cannot_write(source.grid_values("level", Fraction(1, 4)))
    flat = ArraySource(PLANE, {"v": flat_step(PLANE, 0)}, units={"v": "u"})
    _cannot_write(flat.grid_values("v", Fraction(0)))


def test_a_source_holds_the_engine_s_grid_box_and_nodes_only():
    class OwnGrid(Grid):
        def to_grid(self, positions):
            return super().to_grid(positions) + 1

    grid = OwnGrid((4, 3), (-1.0, 0.5), (0.5, 0.25))
    with pytest.raises(TypeError, match="OwnGrid"):
        ArraySource(grid, {"v": np.zeros((4, 3))}, units={"v": "u"})
    bakes, ref = sealed_bakes(bake_grid_rows(PLANE, 2))
    with pytest.raises(TypeError, match="OwnGrid"):
        BakeSource(ref, grid, {"level": "level"}, units={"level": "K"})

    class OwnBox(Box):
        def contains(self, positions):
            return np.ones(len(positions), dtype=bool)

    box = OwnBox((-1.0, -1.0), (1.0, 1.0))
    assert type(Box.of(box)) is Box
    held = Formula(dimension=2, h=X, domain=box)
    assert type(held.domain()) is Box
    assert _at(held, "h", (2.0, 0.0)).inside.tolist() == [False]
    # A node keeps its arguments as a tuple of its own: a list changed after
    # the tree is keyed changes nothing.
    args = [X, Y]
    node = Op("add", args)
    assert type(node.args) is tuple
    args[1] = X
    assert node.args == (X, Y)


def test_a_guarded_expression_evaluates_both_branches_without_raising():
    import warnings

    guarded = Formula(dimension=2, h=where(T > 0, 1 / T, 0) + 0 * X)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _at(guarded, "h", (0.0, 0.0), time=0).values.tolist() == [0.0]
        assert _at(guarded, "h", (0.0, 0.0), time=2).values.tolist() == [0.5]


def test_a_vector_in_the_plane_stored_with_a_third_component_has_it_0():
    lifted = vector_step(PLANE, 0)
    lifted[1, 2, 2] = 0.5
    with pytest.raises(ValueError, match="third component is 0"):
        ArraySource(PLANE, {"v": lifted}, units={"v": "u"})
    # Rows of a bake are read when the scene runs: refused there, by a
    # point read and by a whole-grid read alike.
    bakes, ref = sealed_bakes(np.stack([lifted, lifted]), channel="flow", unit="u")
    source = BakeSource(
        ref, PLANE, {"flow": "flow"}, units={"flow": "u"}, ranks={"flow": "vector"}
    )
    with pytest.raises(ValueError, match="third component is 0"):
        _at(source, "flow", (0.0, 1.0), bakes=bakes)
    with pytest.raises(ValueError, match="third component is 0"):
        source.grid_values("flow", Fraction(0), bakes=bakes)


# Where a grid has values


def test_a_grid_read_nearest_has_no_value_on_its_upper_edge():
    source = array_grid(interpolation="nearest")
    domain = source.domain()
    assert domain.open_high == (True, True)
    # The upper edges, x 0.75 and y 1.125, read the cell past the last.
    edges = np.array([(-1.25, 0.375), (0.75, 1.0), (0.0, 1.125), (0.7499, 1.1249)])
    reading = _at(source, "level", *edges)
    assert reading.inside.tolist() == [True, False, False, True]
    assert source.contains(edges).tolist() == reading.inside.tolist()
    assert domain.contains(positions_of(edges)).tolist() == reading.inside.tolist()
    # Read linear, the span between the outermost centres, both included.
    linear = array_grid()
    ends = np.array([(-1.0, 0.5), (0.5, 1.0), (0.5000001, 1.0)])
    assert linear.contains(ends).tolist() == [True, True, False]
    assert _at(linear, "level", *ends).inside.tolist() == [True, True, False]


def test_a_bake_read_past_its_last_tick_is_outside():
    bakes, ref = sealed_bakes(bake_grid_rows(PLANE, 30), first_tick=10)
    source = BakeSource(ref, PLANE, {"level": "level"}, units={"level": "K"})
    last = Fraction(39, 60)
    assert _at(source, "level", (0.0, 1.0), time=last, bakes=bakes).values[0] == 249.0
    after = _at(source, "level", (0.0, 1.0), time=last + Fraction(1, 120), bakes=bakes)
    assert after.time_outside
    # The rows a drawing holds read at their tick's instant only.
    rows = source.resolved(last, bakes)
    assert _at(rows, "level", (0.0, 1.0), time=last).values[0] == 249.0
    assert _at(rows, "level", (0.0, 1.0), time=last + Fraction(1, 120)).time_outside


def test_rows_of_a_stay_not_sealed_are_never_held():
    bakes = Bakes()
    ordinal = bakes.begin()
    source = BakeSource(
        BakeRef(ordinal), PLANE, {"level": "level"}, units={"level": "K"}
    )
    with pytest.raises(ValueError, match="sealed before the drawing enters"):
        source.resolved(Fraction(0), bakes)
