"""The plot families as mobjects: what each builds from its function or data,
where ``axes=`` places it, and that its levels and data are keyed.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from arachne import (
    PI,
    Axes,
    ComplexPlot,
    ContourPlot,
    DensityPlot,
    DomainColoring,
    ErrorBars,
    Histogram,
    ListLinePlot,
    RegionPlot,
    ScaleColoring,
    ScatterPlot,
    Scene,
    ThreeDAxes,
)
from arachne.mobject.graphing import _level_sets
from arachne.mobject.graphing._level_sets import region_loops

from ..helpers.declared import keyed
from ..timeline.conftest import render


def _loops(path) -> list[np.ndarray]:
    """Each subpath of a path made of corners, as its polygon (x, y)."""
    return [np.concatenate([sub[::4], sub[-1:]])[:, :2] for sub in path.get_subpaths()]


def _anchors(path) -> np.ndarray:
    return np.array(path.get_anchors())


def _corners(path) -> np.ndarray:
    """The corners of a path of one subpath made of corners, in order."""
    return np.concatenate([path.get_start_anchors(), path.get_end_anchors()[-1:]])


def _area(loops) -> float:
    total = 0.0
    for loop in loops:
        x, y = loop[:, 0], loop[:, 1]
        total += 0.5 * float(np.sum(x[:-1] * y[1:] - x[1:] * y[:-1]))
    return total


SEGMENT = math.acos(0.5) - 0.5 * math.sqrt(0.75)


@pytest.mark.parametrize(
    ("func", "x_range", "y_range", "area", "tolerance"),
    [
        (lambda x, y: 1 - x * x - y * y, (-2, 2), (-2, 2), math.pi, 1e-3),
        (lambda x, y: x - 0.3, (-2, 2), (-2, 2), 1.7 * 4, 1e-9),
        (lambda x, y: 0.3 - x, (-2, 2), (-2, 2), 2.3 * 4, 1e-9),
        (
            lambda x, y: (x * x + y * y - 1) * (2.25 - x * x - y * y),
            (-2, 2),
            (-2, 2),
            1.25 * math.pi,
            1e-3,
        ),
        (lambda x, y: x * x + y * y - 1, (-2, 2), (-2, 2), 16 - math.pi, 1e-3),
        (
            lambda x, y: 1 - (x - 1) ** 2 - y * y,
            (-0.5, 1.5),
            (-2, 2),
            math.pi - SEGMENT,
            1e-3,
        ),
        (lambda x, y: 1 - abs(y), (-2, 2), (-2, 2), 8.0, 1e-9),
        (lambda x, y: 1.0, (-2, 2), (-1, 1), 8.0, 1e-12),
        (lambda x, y: -1.0, (-2, 2), (-1, 1), 0.0, 1e-12),
        (
            lambda x, y: max(0.25 - (x - 1) ** 2 - y * y, 0.25 - (x + 1) ** 2 - y * y),
            (-2, 2),
            (-2, 2),
            0.5 * math.pi,
            1e-3,
        ),
    ],
    ids=[
        "disc",
        "half plane",
        "other half",
        "annulus",
        "outside a disc",
        "disc cut by the box",
        "band across the box",
        "everywhere",
        "nowhere",
        "two discs",
    ],
)
def test_a_region_s_loops_enclose_its_area(func, x_range, y_range, area, tolerance):
    loops = region_loops(func, x_range, y_range)
    assert all(np.array_equal(loop[0], loop[-1]) for loop in loops)
    assert _area(loops) == pytest.approx(area, abs=tolerance)
    plot = RegionPlot(func, x_range, y_range)
    assert _area(_loops(plot)) == pytest.approx(area, abs=tolerance)


def test_a_region_s_loops_stay_in_its_box():
    for loop in region_loops(lambda x, y: x + y, (-1, 2), (-3, 1)):
        assert loop[:, 0].max() <= 2
        assert loop[:, 1].max() <= 1
        assert loop[:, 0].min() >= -1
        assert loop[:, 1].min() >= -3


def test_a_contour_plot_draws_one_path_per_level_on_its_level():
    plot = ContourPlot(lambda x, y: x * x + y * y, (-3, 3), (-3, 3), levels=[4.0, 1.0])
    assert plot.levels == (1.0, 4.0)
    assert [line.level for line in plot.lines] == [1.0, 4.0]
    for line in plot.lines:
        radius = np.hypot(*_anchors(line)[:, :2].T)
        assert np.abs(radius - math.sqrt(line.level)).max() < 1e-3
    assert len(plot.bands) == 0


def test_a_count_of_levels_spreads_them_inside_the_values():
    plot = ContourPlot(lambda x, y: x, (0, 1), (0, 1), levels=3)
    assert plot.levels == pytest.approx((0.25, 0.5, 0.75))
    for line, level in zip(plot.lines, plot.levels, strict=True):
        assert np.abs(_anchors(line)[:, 0] - level).max() < 1e-9
        ys = _anchors(line)[:, 1]
        assert ys.min() == pytest.approx(0.0)
        assert ys.max() == pytest.approx(1.0)


def test_filled_bands_lie_between_levels_and_do_not_overlap():
    plot = ContourPlot(lambda x, y: x, (0, 1), (0, 2), levels=[0.25, 0.75], filled=True)
    assert [band.level for band in plot.bands] == [None, 0.25, 0.75]
    areas = [_area(_loops(band)) for band in plot.bands]
    assert areas == pytest.approx([0.5, 1.0, 0.5])
    assert list(plot.submobjects) == [plot.bands, plot.lines]


def test_a_contour_plot_on_axes_lies_on_its_level_in_their_coordinates():
    axes = Axes(x_range=[-2, 2], y_range=[-2, 2], x_length=8, y_length=4)
    plot = ContourPlot(
        lambda x, y: x * x + y * y, (-2, 2), (-2, 2), levels=[1.0], axes=axes
    )
    coords = np.array([axes.point_to_coords(p) for p in plot.lines[0].get_anchors()])
    assert np.abs(np.hypot(coords[:, 0], coords[:, 1]) - 1).max() < 1e-3
    assert plot.lines[0].width == pytest.approx(4.0, abs=1e-2)


def test_listed_data_are_placed_through_their_axes():
    data = [(0, 0, 0), (1, 2, 3), (-1, 1, 2)]
    axes = ThreeDAxes()
    scatter = ScatterPlot(data, axes=axes, radius=0.1)
    line = ListLinePlot(data, axes=axes)
    expected = np.array([axes.coords_to_point(*p) for p in data])
    centres = np.array([dot.get_center() for dot in scatter])
    np.testing.assert_allclose(centres, expected, atol=1e-9)
    np.testing.assert_allclose(_corners(line), expected, atol=1e-9)
    np.testing.assert_array_equal(scatter.data, np.array(data, dtype=float))
    assert not scatter.data.flags.writeable


def test_listed_data_without_axes_are_the_scene_s_coordinates():
    line = ListLinePlot([(0, 0), (1, 1), (2, 0)])
    np.testing.assert_allclose(
        _corners(line), [[0, 0, 0], [1, 1, 0], [2, 0, 0]], atol=1e-12
    )


def test_a_histogram_s_bars_stand_on_zero_to_their_counts():
    plot = Histogram([0.1, 0.2, 0.3, 2.9, 1.1], bins=[0, 1, 2, 3])
    assert plot.counts.tolist() == [3, 1, 1]
    assert plot.edges.tolist() == [0, 1, 2, 3]
    first = _anchors(plot[0])
    assert (first.min(axis=0)[:2] == [0, 0]).all()
    assert (first.max(axis=0)[:2] == [1, 3]).all()
    empty = Histogram([0.0, 0.0, 1.0], bins=[0, 0.5, 0.75, 1])
    assert empty.counts.tolist() == [2, 0, 1]
    assert len(empty[1].points) == 0


def test_error_bars_run_along_the_last_coordinate_with_caps():
    plot = ErrorBars(
        [(1.0, 2.0), (3.0, -1.0)], [(0.5, 0.5), (0.25, 1.0)], cap_width=0.2
    )
    assert plot.errors.tolist() == [[0.5, 0.5], [0.25, 1.0]]
    assert ErrorBars([(0, 0), (1, 1)], [0.5, 0.25]).errors.tolist() == [
        [0.5, 0.5],
        [0.25, 0.25],
    ]
    bar, cap_low, cap_high = plot[1].get_subpaths()
    np.testing.assert_allclose(bar[[0, -1]], [[3, -1.25, 0], [3, 0, 0]], atol=1e-12)
    np.testing.assert_allclose(cap_low[[0, -1]], [[2.9, -1.25, 0], [3.1, -1.25, 0]])
    np.testing.assert_allclose(cap_high[[0, -1]], [[2.9, 0, 0], [3.1, 0, 0]])
    with pytest.raises(ValueError, match="one error or one"):
        ErrorBars([(0, 0), (1, 1)], [(1, 2, 3)])


def test_a_density_plot_is_its_colouring_on_a_grid_filling_its_box():
    plot = DensityPlot(
        lambda x, y: x,
        (0, 2),
        (-1, 1),
        coloring=ScaleColoring(("#000000", "#FFFFFF")),
        resolution=(8, 4),
    )
    pixels = plot.pixel_array
    assert pixels.shape == (4, 8, 4)
    assert (pixels[0] == pixels[3]).all(), "rows alike: the function reads x alone"
    greys = pixels[0, :, 0].astype(int)
    assert greys[0] == 0
    assert greys[-1] == 255
    assert (np.diff(greys) > 0).all()
    assert plot.width == pytest.approx(2.0)
    assert plot.height == pytest.approx(2.0)
    np.testing.assert_allclose(plot.get_center(), [1, 0, 0], atol=1e-12)


def test_a_complex_plot_colours_the_argument_as_hue():
    plot = ComplexPlot(lambda z: z, (-1, 1), (-1, 1), resolution=(9, 9))
    pixels = plot.pixel_array
    assert tuple(pixels[4, 8]) == (255, 0, 0, 255), "argument 0: red"
    assert tuple(pixels[4, 0]) == (0, 255, 255, 255), "argument pi: cyan"
    assert plot.coloring == DomainColoring()


def test_a_coloured_picture_on_axes_samples_their_coordinates():
    axes = Axes(x_range=[0, 4], y_range=[0, 1], x_length=2, y_length=1)
    plot = DensityPlot(
        lambda x, y: x,
        (0, 4),
        (0, 1),
        coloring=ScaleColoring(("#000000", "#FFFFFF"), range=(0, 4)),
        resolution=(4, 1),
        axes=axes,
    )
    assert plot.pixel_array[0, :, 0].tolist() == [32, 96, 159, 223]
    assert plot.width == pytest.approx(2.0)


@pytest.mark.parametrize("family", [DensityPlot, ComplexPlot])
def test_a_coloured_picture_refuses_three_d_axes_by_name(family):
    with pytest.raises(TypeError, match=f"A {family.__name__} on ThreeDAxes"):
        family(lambda *a: 0, (0, 1), (0, 1), resolution=(2, 2), axes=ThreeDAxes())


def _bowl(x, y):
    return x * x + y * y


def _disc(x, y):
    return 1 - x * x - y * y


@pytest.mark.parametrize(
    ("make", "field"),
    [
        (lambda v: ContourPlot(_bowl, (-2, 2), (-2, 2), levels=[v]), "levels"),
        (lambda v: ContourPlot(_bowl, (-v, v), (-2, 2), levels=[1.0]), "x_range"),
        (lambda v: RegionPlot(_disc, (-2, v), (-2, 2)), "x_range"),
        (lambda v: ScatterPlot([(0, 0), (1, v)]), "data"),
        (lambda v: ListLinePlot([(0, 0), (1, v)]), "data"),
        (lambda v: Histogram([0, 1, v], bins=[0, 1, 2, 3]), "values"),
        (lambda v: ErrorBars([(0, 0)], [v]), "errors"),
        (
            lambda v: DensityPlot(
                _bowl,
                (0, 1),
                (0, 1),
                resolution=(2, 2),
                coloring=ScaleColoring(("#000000", "#FFFFFF"), range=(0, v)),
            ),
            "coloring",
        ),
    ],
    ids=[
        "contour levels",
        "contour box",
        "region box",
        "scatter data",
        "line data",
        "histogram values",
        "error bars",
        "density colouring",
    ],
)
def test_a_plot_s_levels_and_data_are_keyed(make, field):
    first, second = keyed(make(1.5), field), keyed(make(2.5), field)
    assert first[0] != second[0]
    assert first[1] != second[1]


@pytest.mark.parametrize(
    ("func", "x_range", "y_range"),
    [
        (lambda x, y: (y - 0.2) * (y - 0.3) * (y - 0.4), (0, 10000), (0, 1)),
        (lambda x, y: (x - 0.2) * (x - 0.3) * (x - 0.4), (0, 1), (0, 10000)),
    ],
    ids=["wide", "tall"],
)
def test_curves_leaving_a_box_far_from_square_end_on_the_sides_they_reach(
    func, x_range, y_range
):
    loops = region_loops(func, x_range, y_range)
    assert len(loops) == 2
    assert _area(loops) == pytest.approx(10000 * 0.7, rel=1e-5)


@pytest.mark.parametrize(
    ("func", "area"),
    [
        (lambda x, y: -x, 0.0),
        (lambda x, y: x, 1.0),
        (lambda x, y: 2.0, 1.0),
        (lambda x, y: -2.0, 0.0),
        (lambda x, y: 0.0, 1.0),
        (lambda x, y: -x * (1 - x) * y * (1 - y), 0.0),
        (lambda x, y: x * (1 - x) * y * (1 - y), 1.0),
    ],
    ids=[
        "zero at one side, negative inside",
        "zero at one side, positive inside",
        "positive",
        "negative",
        "zero everywhere",
        "zero all round, negative inside",
        "zero all round, positive inside",
    ],
)
def test_a_box_no_curve_crosses_is_in_the_region_by_its_sides_not_a_corner(func, area):
    assert _area(region_loops(func, (0, 1), (0, 1))) == pytest.approx(area)
    assert _area(_loops(RegionPlot(func, (0, 1), (0, 1)))) == pytest.approx(area)


def test_a_box_at_the_level_all_round_is_read_outside_the_contours_inside_it():
    def func(x, y):
        return x * (1 - x) * y * (1 - y) * (0.45**2 - (x - 0.5) ** 2 - (y - 0.5) ** 2)

    def opposite(x, y):
        return -func(x, y)

    disc = np.pi * 0.45**2
    for f, area in ((func, disc), (opposite, 1 - disc)):
        assert _area(region_loops(f, (0, 1), (0, 1))) == pytest.approx(area, rel=1e-2)
        assert _area(_loops(RegionPlot(f, (0, 1), (0, 1)))) == pytest.approx(
            area, rel=1e-2
        )


def test_curve_ends_that_do_not_alternate_round_the_box_are_refused(monkeypatch):
    pieces = [
        np.array([[0.1, 0.0], [0.25, 0.5], [0.4, 0.0]]),
        np.array([[0.2, 0.0], [0.25, 0.2], [0.3, 0.0]]),
    ]
    monkeypatch.setattr(_level_sets, "level_curves", lambda *a: pieces)
    monkeypatch.setattr(_level_sets, "higher_on_left", lambda *a: True)
    with pytest.raises(ValueError, match="do not join into loops"):
        region_loops(lambda x, y: 0.0, (0, 1), (0, 1))


class FadedBands(Scene):
    """Two filled bands of a contour plot, either side of x = 0, faded to half."""

    def construct(self):
        plot = ContourPlot(
            lambda x, y: x, (-4, 4), (-2, 2), levels=[0.0], filled=True, stroke_width=0
        )
        plot.bands.set_fill(opacity=0.5)
        self.plot = plot
        self.add(plot)
        self.wait(0.25)


def test_a_faded_band_shows_its_own_colour_alone():
    scene, frames = render(FadedBands, 4)
    height, width = frames[0].shape[:2]
    scale = height / 8.0  # pixels per unit: the frame is 8 units high
    for band, x in zip(scene.plot.bands, (-2.0, 2.0), strict=True):
        column = int(width / 2 + x * scale)
        found = frames[0][height // 2, column, :3].astype(int)
        expected = np.round(np.array(band.get_fill_color().to_rgb()) * 255 * 0.5)
        assert np.abs(found - expected).max() <= 2, (x, found, expected)


def test_a_picture_on_turned_axes_turns_with_them():
    axes = Axes(x_range=[0, 4], y_range=[0, 1], x_length=4, y_length=2).rotate(PI / 6)
    plot = DensityPlot(
        lambda x, y: x,
        (0, 4),
        (0, 1),
        coloring=ScaleColoring(("#000000", "#FFFFFF"), range=(0, 4)),
        resolution=(4, 2),
        axes=axes,
    )
    assert plot.pixel_array[0, :, 0].tolist() == [32, 96, 159, 223]
    assert plot.pixel_array[1, :, 0].tolist() == [32, 96, 159, 223]
    corners = [axes.c2p(0, 1), axes.c2p(4, 1), axes.c2p(0, 0), axes.c2p(4, 0)]
    np.testing.assert_allclose(plot.points, corners, atol=1e-9)
    assert np.linalg.norm(plot.points[1] - plot.points[0]) == pytest.approx(4.0)


def test_empty_listed_data_draw_nothing_and_rows_of_another_width_are_refused():
    assert len(ScatterPlot([])) == 0
    assert ScatterPlot([]).data.shape == (0, 2)
    assert len(ListLinePlot([]).points) == 0
    assert len(ErrorBars([], [])) == 0
    with pytest.raises(ValueError, match="rows of 2 or 3 coordinates"):
        ScatterPlot([(1, 2, 3, 4)])
    assert ScatterPlot((1, 2)).data.tolist() == [[1.0, 2.0]]
