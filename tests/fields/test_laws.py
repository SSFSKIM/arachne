"""Laws and the paths integrated through them, as numbers: no scene and no
frame. A path is checked against its closed form: a parabola under a
constant acceleration, a circle under a turn proportional to speed, great
circles under a sphere's metric.
"""

from __future__ import annotations

import math
from fractions import Fraction as F

import numpy as np
import pytest

from arachne.fields import (
    VX,
    VY,
    VZ,
    ArraySource,
    BakeSource,
    CacheSource,
    Formula,
    Grid,
    Law,
    PlaneWave,
    T,
    X,
    Y,
    Z,
    cos,
    metric_law,
    reading,
    sin,
    sqrt,
    vec,
    where,
)
from arachne.fields.law import integrate
from arachne.timeline.bake import BakeRef
from arachne.timeline.keys import unkeyable, value_key

#: The turn of a point whose acceleration is its velocity turned a quarter
#: to the left, times OMEGA: a circle of radius speed / OMEGA.
OMEGA = 1.5
TURNING = Law(vec(-OMEGA * VY, OMEGA * VX))


def _path(law, position, velocity, seconds, steps_per_tick=4):
    return integrate(
        law,
        position,
        velocity,
        ticks=round(seconds * 60),
        steps_per_tick=steps_per_tick,
    )


# The law


def test_a_law_is_a_vector_expression_of_position_velocity_and_time():
    law = Law(vec(-X + 0 * T, VY * 0 - 2, 0 * VZ))
    found = law.acceleration_at((1.0, 2.0, 0.0), (0.5, -1.0, 0.0), F(1, 2))
    assert found.tolist() == [-1.0, -2.0, 0.0]


def test_a_law_takes_its_acceleration_as_two_or_three_parts():
    assert Law((0, -9.8)) == Law(vec(0, -9.8))
    assert Law((0, -9.8, 0)).key == Law(vec(0, -9.8, 0)).key
    assert Law(vec(0, -9.8)).acceleration_at((0, 0), (0, 0), 0).tolist() == [
        0.0,
        -9.8,
        0.0,
    ]


def test_a_law_is_a_value_keyed_by_its_expression():
    assert Law(vec(VX, 0)) == Law(vec(VX, 0))
    assert Law(vec(VX, 0)).key != Law(vec(VY, 0)).key
    assert len({Law(vec(VX, 0)), Law(vec(VX, 0))}) == 1
    law = Law(vec(VX, 0))
    with pytest.raises(AttributeError):
        law.acceleration = vec(0, 0)
    with pytest.raises(AttributeError):
        del law.key
    with pytest.raises(AttributeError):
        object.__getattribute__(law, "__dict__")
    assert unkeyable(law) is None
    assert value_key(law)[0] == value_key(Law(vec(VX, 0)))[0]
    assert value_key(law)[0] != value_key(Law(vec(VY, 0)))[0]


def test_only_the_engine_s_law_is_integrated():
    class Mine(Law):
        pass

    with pytest.raises(TypeError, match="Mine"):
        integrate(Mine(vec(VX, 0)), (0, 0), (1, 0), ticks=10, steps_per_tick=1)


def test_a_law_s_acceleration_is_a_vector():
    with pytest.raises(ValueError, match="vector"):
        Law(VX)
    with pytest.raises(TypeError):
        Law("down")


def test_a_formula_takes_neither_a_velocity_nor_a_reading():
    with pytest.raises(ValueError, match="law"):
        Formula(dimension=2, v=vec(VX, 0))
    plane = Formula(dimension=2, h=X * 2)
    with pytest.raises(ValueError, match="law"):
        Formula(dimension=2, h=reading(plane, "h") + 1)


def test_a_law_reads_a_formula_and_an_array_grid():
    pull = Formula(dimension=2, g=vec(-X, -Y), units={"g": "u/s^2"})
    law = Law(reading(pull, "g") + vec(0, VX))
    assert law.acceleration_at((1.0, 2.0), (3.0, 0.0), 0).tolist() == [-1.0, 1.0, 0.0]

    grid = Grid((3, 2), (0.0, 0.0), (1.0, 1.0))
    values = np.zeros((3, 2, 3))
    values[..., 1] = -np.arange(3)[:, np.newaxis]
    held = ArraySource(grid, {"g": values}, units={"g": "u/s^2"})
    law = Law(reading(held, "g"))
    assert law.acceleration_at((1.5, 0.5), (0, 0), 0).tolist() == [0.0, -1.5, 0.0]


def test_a_law_that_reads_a_bake_or_a_cache_is_refused_where_it_is_made():
    grid = Grid((3, 2), (0.0, 0.0), (1.0, 1.0))
    baked = BakeSource(BakeRef(0), grid, {"level": "level"}, units={"level": "K"})
    with pytest.raises(ValueError, match="BakeSource"):
        reading(baked, "level")
    cache = CacheSource("fixture:moving-bump")
    with pytest.raises(ValueError, match="CacheSource"):
        reading(cache, "density")


def test_a_reading_names_a_channel_of_its_source():
    pull = Formula(dimension=2, g=vec(-X, -Y))
    with pytest.raises(ValueError, match="'h'"):
        reading(pull, "h")
    with pytest.raises(TypeError):
        reading(lambda p: p, "g")


# Integrating it


def test_under_a_constant_acceleration_the_path_is_its_parabola():
    path = _path(Law((0.5, -9.8)), (0.0, 1.0), (2.0, 3.0), 2)
    assert path.ended is None
    t = np.arange(121) / 60
    expected_x = 2.0 * t + 0.25 * t**2
    expected_y = 1.0 + 3.0 * t - 4.9 * t**2
    assert path.positions[:, 0] == pytest.approx(expected_x, abs=1e-9)
    assert path.positions[:, 1] == pytest.approx(expected_y, abs=1e-9)
    assert path.velocities[:, 1] == pytest.approx(3.0 - 9.8 * t, abs=1e-9)
    assert np.all(path.positions[:, 2] == 0)


def test_under_a_turn_proportional_to_speed_the_path_is_a_circle_of_the_predicted_radius():
    speed = 2.0
    path = _path(TURNING, (1.0, 0.0), (speed, 0.0), 5)
    radius = speed / OMEGA
    # Turning left from heading right, about the point a radius above the
    # start: at time t it has turned OMEGA t.
    t = np.arange(len(path.positions)) / 60
    expected = np.column_stack(
        [
            1.0 + radius * np.sin(OMEGA * t),
            radius * (1 - np.cos(OMEGA * t)),
            np.zeros(len(t)),
        ]
    )
    assert np.abs(path.positions - expected).max() < 1e-7
    velocity = np.column_stack(
        [speed * np.cos(OMEGA * t), speed * np.sin(OMEGA * t), np.zeros(len(t))]
    )
    assert np.abs(path.velocities - velocity).max() < 1e-7
    # The length drawn is the speed times the time.
    assert path.lengths == pytest.approx(speed * t, abs=1e-7)


def test_two_starts_at_one_point_in_different_directions_part():
    one = _path(TURNING, (0.0, 0.0), (1.0, 0.0), 1)
    other = _path(TURNING, (0.0, 0.0), (0.0, 1.0), 1)
    assert one.positions[0].tolist() == other.positions[0].tolist()
    apart = np.linalg.norm(one.positions - other.positions, axis=1)
    assert np.all(np.diff(apart) > 0)
    # Each bends to its own left: about its own centre.
    assert np.linalg.norm(one.positions - [0, 1 / OMEGA, 0], axis=1) == pytest.approx(
        np.full(61, 1 / OMEGA), abs=1e-7
    )
    assert np.linalg.norm(
        other.positions - [-1 / OMEGA, 0, 0], axis=1
    ) == pytest.approx(np.full(61, 1 / OMEGA), abs=1e-7)


def test_a_law_of_time_is_read_at_the_path_s_own_time():
    # dv/dt = (cos t, 0): x = 1 - cos t.
    path = _path(Law(vec(cos(T), 0)), (0.0, 0.0), (0.0, 0.0), 2)
    t = np.arange(121) / 60
    assert path.positions[:, 0] == pytest.approx(1 - np.cos(t), abs=1e-9)


def test_more_steps_a_tick_integrate_more_closely():
    # A fast turn, so that one step a tick leaves an error well above the
    # floating point's.
    fast = Law(vec(-6 * VY, 6 * VX))
    radius = 1 / 6
    errors = []
    t = np.arange(601) / 60
    circle = np.column_stack(
        [radius * np.sin(6 * t), radius * (1 - np.cos(6 * t)), np.zeros(len(t))]
    )
    for steps in (1, 4):
        path = _path(fast, (0.0, 0.0), (1.0, 0.0), 10, steps_per_tick=steps)
        errors.append(np.abs(path.positions - circle).max())
    # Fourth order: four times the steps, about 4 ** 4 times closer.
    assert 0.75 * 4**4 < errors[0] / errors[1] < 1.25 * 4**4


# Where it ends


def test_a_path_that_leaves_its_source_s_domain_ends_at_the_edge():
    wind = Formula(dimension=2, w=vec(0 * X, 0 * Y), domain=((-1, 1), (-1, 1)))
    path = _path(Law(reading(wind, "w")), (0.0, 0.0), (1.0, 0.0), 2)
    why, at = path.ended
    assert why == "domain"
    # It reaches x 1 at 1 s: the last tick drawn is within a tick of the edge.
    assert 1 - 1 / 60 <= path.positions[-1, 0] <= 1
    assert at == F(len(path.positions) - 1, 60)
    assert len(path.positions) < 121


def test_a_read_outside_ends_the_path_even_where_the_law_masks_it():
    # Past x 1 the law takes 0 in place of the wind's missing value: the
    # acceleration stays finite, and the read outside still ends the path.
    wind = Formula(dimension=2, w=vec(0 * X, 0 * Y), domain=((-1, 1), (-1, 1)))
    masked = Law(where(X > 1, vec(0, 0), reading(wind, "w")))
    assert masked.acceleration_at((2.0, 0.0), (1.0, 0.0), 0).tolist() == [0, 0, 0]
    path = _path(masked, (0.0, 0.0), (1.0, 0.0), 2)
    why, at = path.ended
    assert why == "domain"
    assert 1 - 1 / 60 <= path.positions[-1, 0] <= 1
    assert at == F(len(path.positions) - 1, 60)


def test_a_path_that_outlives_its_source_s_time_ends_there():
    grid = Grid((2, 2), (-5.0, -5.0), (10.0, 10.0))
    still = np.zeros((2, 2, 2, 3))
    held = ArraySource(grid, {"g": still}, units={"g": "u/s^2"}, step=0.5)
    path = _path(Law(reading(held, "g")), (0.0, 0.0), (1.0, 0.0), 1)
    why, at = path.ended
    assert why == "time"
    assert at == F(1, 2)


def test_a_path_whose_state_stops_being_finite_ends_there():
    # Speeding up as it nears x 1, past which the law has no value.
    path = _path(Law(vec(1 / sqrt(1 - X), 0)), (0.0, 0.0), (0.5, 0.0), 3)
    why, _ = path.ended
    assert why == "not_finite"
    assert np.isfinite(path.positions).all()
    assert path.positions[-1, 0] < 1


def test_integrating_takes_whole_ticks_and_steps():
    with pytest.raises(ValueError, match="tick"):
        integrate(TURNING, (0, 0), (1, 0), ticks=0, steps_per_tick=4)
    with pytest.raises(ValueError, match="step"):
        integrate(TURNING, (0, 0), (1, 0), ticks=10, steps_per_tick=0)
    with pytest.raises(ValueError, match="finite"):
        integrate(TURNING, (math.nan, 0), (1, 0), ticks=10, steps_per_tick=1)
    with pytest.raises(TypeError, match="whole"):
        integrate(TURNING, (0, 0), (1, 0), ticks=10, steps_per_tick=2.5)


# A metric's straightest paths


#: The unit sphere in its angles: X the angle from the pole, Y around it.
SPHERE = metric_law([[1, 0], [0, sin(X) ** 2]])


def _on_sphere(angles: np.ndarray) -> np.ndarray:
    theta, phi = angles[:, 0], angles[:, 1]
    return np.column_stack(
        [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    )


@pytest.mark.parametrize(
    ("start", "velocity"),
    [
        ((math.pi / 2, 0.0), (0.0, 1.0)),
        ((math.pi / 2, 0.0), (0.6, 0.8)),
        ((1.0, 0.5), (-0.3, 0.7)),
    ],
)
def test_a_sphere_s_metric_gives_great_circles(start, velocity):
    path = _path(SPHERE, start, velocity, 2)
    assert path.ended is None
    points = _on_sphere(path.positions)
    # The great circle through the start along the start's direction, at the
    # speed the metric gives that velocity.
    theta, phi = start
    p = _on_sphere(np.array([start]))[0]
    e_theta = np.array(
        [
            math.cos(theta) * math.cos(phi),
            math.cos(theta) * math.sin(phi),
            -math.sin(theta),
        ]
    )
    e_phi = np.array([-math.sin(phi), math.cos(phi), 0.0])
    tangent = velocity[0] * e_theta + velocity[1] * math.sin(theta) * e_phi
    speed = np.linalg.norm(tangent)
    s = speed * np.arange(len(points)) / 60
    circle = np.outer(np.cos(s), p) + np.outer(np.sin(s), tangent / speed)
    assert np.abs(points - circle).max() < 1e-6


def test_two_straightest_paths_through_one_point_part():
    one = _path(SPHERE, (math.pi / 2, 0.0), (0.0, 1.0), 1)
    other = _path(SPHERE, (math.pi / 2, 0.0), (1.0, 0.0), 1)
    apart = np.linalg.norm(
        _on_sphere(one.positions) - _on_sphere(other.positions), axis=1
    )
    assert apart[0] == 0
    assert np.all(np.diff(apart) > 0)


def test_a_flat_metric_gives_straight_lines():
    flat = metric_law([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    path = _path(flat, (0.0, 1.0, 2.0), (1.0, -1.0, 0.5), 1)
    t = np.arange(61)[:, np.newaxis] / 60
    assert path.positions == pytest.approx(
        np.array([0.0, 1.0, 2.0]) + t * np.array([1.0, -1.0, 0.5]), abs=1e-9
    )


def test_a_metric_is_square_symmetric_and_of_the_position_alone():
    with pytest.raises(ValueError, match="square"):
        metric_law([[1, 0], [0, 1], [0, 0]])
    with pytest.raises(ValueError, match="symmetric"):
        metric_law([[1, X], [0, 1]])
    with pytest.raises(ValueError, match="T"):
        metric_law([[1, 0], [0, 1 + T]])
    with pytest.raises(ValueError, match="Z"):
        metric_law([[1, 0], [0, 1 + Z]])
    with pytest.raises(ValueError, match="law"):
        metric_law([[1, 0], [0, VX]])
    with pytest.raises(ValueError, match="step"):
        metric_law([[1, 0], [0, 1]], step=0)
    # A wave reads the time inside its own node, however deep it sits.
    wave = PlaneWave(wavelength=2, speed=1)
    with pytest.raises(ValueError, match="wave"):
        metric_law([[1, 0], [0, 1 + 0.1 * sin(X) * (wave + 2)]])


def test_a_metric_law_is_keyed_by_its_metric_and_step():
    assert metric_law([[1, 0], [0, X]]) == metric_law([[1, 0], [0, X]])
    assert metric_law([[1, 0], [0, X]]).key != metric_law([[1, 0], [0, Y]]).key
    assert (
        metric_law([[1, 0], [0, X]], step=1e-3).key != metric_law([[1, 0], [0, X]]).key
    )
