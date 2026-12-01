"""Waves: declared by their numbers, evaluated exactly, added as sources, and
read back as speeds. Nothing here draws a frame.
"""

from __future__ import annotations

import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

from arachne import DOWN, LEFT, OUT, RIGHT, UP
from arachne.fields import (
    ArraySource,
    Formula,
    Grid,
    Packet,
    PlaneWave,
    RadialWave,
    StandingWave,
    T,
    X,
    sin,
)
from arachne.fields.expr import Wave
from arachne.quantities import PointProbe, value_at
from arachne.session import Session
from arachne.timeline import admission

from . import wave_scenes

SCENES = Path(wave_scenes.__file__)
SMALL = {"pixel_width": 96, "pixel_height": 54}
TAU = 2 * math.pi


def _at(source, channel, *points, time=0):
    return source.read(channel, np.array(points, dtype=float), F(time))


def _plane(**channels):
    return Formula(dimension=2, **channels)


# Declaring a wave


def test_two_of_wavelength_frequency_and_speed_give_the_third():
    for given in (
        {"wavelength": 2, "speed": 1.5},
        {"wavelength": 2, "frequency": 0.75},
        {"frequency": 0.75, "speed": 1.5},
        {"wavelength": 2, "frequency": 0.75, "speed": 1.5},
    ):
        wave = PlaneWave(**given)
        assert (wave.wavelength, wave.frequency, wave.speed) == (2.0, 0.75, 1.5), given
    radial = RadialWave(wavelength=0.5, frequency=4)
    assert radial.speed == 2.0


def test_three_numbers_that_disagree_are_refused_naming_them():
    with pytest.raises(ValueError, match=r"wavelength 2.*frequency 1.*speed 1\.5"):
        PlaneWave(wavelength=2, frequency=1, speed=1.5)


@pytest.mark.parametrize(
    "given",
    [{}, {"wavelength": 2}, {"speed": 1}, {"wavelength": 0, "speed": 1}],
    ids=str,
)
def test_a_wave_needs_two_positive_numbers(given):
    with pytest.raises(ValueError):
        PlaneWave(**given)


def test_a_wave_refuses_what_it_cannot_be():
    with pytest.raises(ValueError, match="direction"):
        PlaneWave(wavelength=1, speed=1, direction=(0, 0, 0))
    with pytest.raises(ValueError, match="core"):
        RadialWave(wavelength=1, speed=1, core=0)
    with pytest.raises(ValueError, match="falloff"):
        RadialWave(wavelength=1, speed=1, falloff="cube")
    with pytest.raises(ValueError, match="width"):
        Packet(wavelength=1, phase_speed=1, group_speed=0.5, width=-1)
    with pytest.raises(ValueError, match="name"):
        PlaneWave(wavelength=1, speed=1, name="a.b")
    with pytest.raises(ValueError, match="polarization"):
        PlaneWave(wavelength=1, speed=1, polarization=(0, 0, 0))


# Evaluating one


def test_a_plane_wave_is_a_cosine_whose_crest_moves_at_its_speed():
    wave = PlaneWave(wavelength=2, speed=1.5, amplitude=0.5, phase=0.25)
    source = _plane(h=wave)
    k, w = TAU / 2, TAU * 0.75
    for t in (F(0), F(1, 3), F(1)):
        for x, y in ((0.0, 0.0), (1.3, -2.0), (-0.7, 4.0)):
            found = _at(source, "h", (x, y, 0), time=t).values[0]
            assert found == pytest.approx(
                0.5 * math.cos(k * x - w * float(t) + 0.25), abs=1e-14
            )
        # The crest that was at 0 is at speed * t.
        crest = 1.5 * float(t)
        assert _at(
            _plane(h=PlaneWave(wavelength=2, speed=1.5)), "h", (crest, 0, 0), time=t
        ).values[0] == pytest.approx(1.0, abs=1e-14)


def test_a_plane_wave_travels_along_its_direction_and_carries_its_polarization():
    diagonal = np.array([1.0, 1.0, 0.0]) / math.sqrt(2)
    wave = PlaneWave(wavelength=1, frequency=1, direction=(1, 1, 0), polarization=UP)
    source = _plane(e=wave)
    assert source.channels()["e"].rank == "vector"
    point = np.array([0.4, 0.1, 0.0])
    found = _at(source, "e", point, time=F(1, 4)).values[0]
    phase = TAU * float(point @ diagonal) - TAU * 0.25
    assert found == pytest.approx((0.0, math.cos(phase), 0.0), abs=1e-14)
    # In space a wave along OUT reads z.
    space = Formula(dimension=3, h=PlaneWave(wavelength=1, speed=1, direction=OUT))
    assert _at(space, "h", (5, 5, 0.25)).values[0] == pytest.approx(0.0, abs=1e-14)


def test_a_wave_from_a_point_falls_off_as_declared_and_is_finite_at_its_centre():
    centre = np.array([1.0, -1.0, 0.0])
    for falloff, power in (("none", 0.0), ("inverse_sqrt", 0.5), ("inverse", 1.0)):
        wave = RadialWave(
            center=centre, wavelength=0.5, speed=1, falloff=falloff, core=0.2
        )
        source = _plane(p=wave)
        for offset in ((0.0, 0.0), (0.3, 0.4), (3.0, 4.0)):
            r = math.hypot(*offset)
            point = (centre[0] + offset[0], centre[1] + offset[1], 0.0)
            found = _at(source, "p", point, time=F(1, 3)).values[0]
            expected = math.cos(TAU * r / 0.5 - TAU * 2 / 3) / (
                (r * r + 0.04) ** (power / 2)
            )
            assert math.isfinite(found)
            assert found == pytest.approx(expected, abs=1e-14), (falloff, offset)


def test_a_standing_wave_holds_its_nodes_still():
    wave = StandingWave(wavelength=2, frequency=0.5, amplitude=3, phase=0.5)
    source = _plane(s=wave)
    for t in (F(0), F(1, 3), F(7, 5)):
        for x in (-1.0, 0.2, 0.9):
            found = _at(source, "s", (x, 0, 0), time=t).values[0]
            expected = 3 * math.cos(math.pi * x + 0.5) * math.cos(math.pi * float(t))
            assert found == pytest.approx(expected, abs=1e-14)
    # It is two travelling waves of half its amplitude, of phases 0.5 and
    # -0.5, going either way.
    pair = _plane(
        s=PlaneWave(wavelength=2, frequency=0.5, amplitude=1.5, phase=0.5)
        + PlaneWave(
            wavelength=2, frequency=0.5, amplitude=1.5, phase=-0.5, direction=LEFT
        )
    )
    points = [(x, 0.0, 0.0) for x in np.linspace(-2, 2, 9)]
    assert _at(pair, "s", *points, time=F(3, 4)).values == pytest.approx(
        _at(source, "s", *points, time=F(3, 4)).values, abs=1e-14
    )


def test_a_packet_s_envelope_moves_at_its_group_speed_and_its_crests_at_their_own():
    packet = Packet(
        wavelength=0.5, phase_speed=2, group_speed=1, width=0.4, center=(-1, 0, 0)
    )
    source = _plane(h=packet)
    k = TAU / 0.5
    for t in (F(0), F(1, 2), F(2)):
        for x in (-1.3, -0.2, 0.9, 1.4):
            s = x + 1
            expected = math.exp(-((s - float(t)) ** 2) / (2 * 0.16)) * math.cos(
                k * s - k * 2 * float(t)
            )
            assert _at(source, "h", (x, 7, 0), time=t).values[0] == pytest.approx(
                expected, abs=1e-14
            )
    assert packet.frequency == 4.0


def test_a_wave_in_the_plane_stays_in_it():
    with pytest.raises(ValueError, match="plane"):
        _plane(h=PlaneWave(wavelength=1, speed=1, direction=(1, 0, 1)))
    with pytest.raises(ValueError, match="plane"):
        _plane(h=RadialWave(wavelength=1, speed=1, center=(0, 0, 1)))
    with pytest.raises(ValueError, match="plane"):
        _plane(e=PlaneWave(wavelength=1, speed=1, polarization=OUT))
    # A position's third coordinate is not read in the plane.
    wave = _plane(p=RadialWave(wavelength=1, speed=1))
    assert (
        _at(wave, "p", (0.3, 0.4, 0)).values[0]
        == _at(wave, "p", (0.3, 0.4, 9)).values[0]
    )


def test_a_scene_s_subclass_of_a_wave_is_refused():
    class Mine(PlaneWave):
        __slots__ = ()

    with pytest.raises(TypeError, match="Mine"):
        _plane(h=Mine(wavelength=1, speed=1))
    assert isinstance(PlaneWave(wavelength=1, speed=1), Wave)


def test_a_wave_is_a_value_its_formula_is_keyed_by():
    one = PlaneWave(wavelength=2, speed=1.5)
    assert one == PlaneWave(wavelength=2, frequency=0.75)
    assert _plane(h=one).key == _plane(h=PlaneWave(speed=1.5, wavelength=2)).key
    for other in (
        PlaneWave(wavelength=2, speed=1.4),
        PlaneWave(wavelength=2, speed=1.5, phase=0.1),
        PlaneWave(wavelength=2, speed=1.5, name="a"),
        PlaneWave(wavelength=2, speed=1.5, direction=UP),
        StandingWave(wavelength=2, frequency=0.75),
        RadialWave(wavelength=2, speed=1.5),
    ):
        assert _plane(h=other).key != _plane(h=one).key, other
    with pytest.raises(AttributeError):
        one.speed = 3  # type: ignore[misc]


# Lengths a drawing samples by


def test_the_shortest_declared_length_of_a_channel():
    packet = Packet(wavelength=0.5, phase_speed=1, group_speed=1, width=0.3)
    source = _plane(
        a=PlaneWave(wavelength=2, speed=1) + 0.5 * RadialWave(wavelength=0.7, speed=1),
        b=packet * sin(X),
        c=sin(X - T),
    )
    assert source.shortest_length("a") == 0.7
    assert source.shortest_length("b") == 0.3
    assert source.shortest_length("c") is None
    ref = ArraySource(
        Grid((2, 2), (0, 0), 1.0), {"v": np.zeros((2, 2))}, units={"v": "1"}
    )
    assert ref.shortest_length("v") is None


# Sums of sources


def test_two_formulas_add_channel_by_channel():
    a = _plane(h=PlaneWave(wavelength=1, speed=1), units={"h": "u"})
    b = _plane(h=RadialWave(wavelength=2, speed=1, center=LEFT), units={"h": "u"})
    total = a + b
    points = [(0.3, 0.2, 0), (-2, 1, 0)]
    for t in (F(0), F(5, 7)):
        assert _at(total, "h", *points, time=t).values == pytest.approx(
            _at(a, "h", *points, time=t).values + _at(b, "h", *points, time=t).values,
            abs=1e-15,
        )
    assert total.channels()["h"].unit == "u"
    assert sum([a, b]) == total
    assert [name for name, _ in total.waves("h")] == ["w0", "w1"]


def test_a_sum_of_formulas_keeps_the_overlap_of_their_domains():
    a = _plane(h=X, domain=((-2, 2), (-1, 1)))
    b = _plane(h=2 * X, domain=((0, 3), (-3, 3)))
    total = a + b
    box = total.domain()
    assert (box.low, box.high) == ((0.0, -1.0), (2.0, 1.0))
    found = _at(total, "h", (1, 0, 0), (-1, 0, 0))
    assert found.inside.tolist() == [True, False]
    with pytest.raises(ValueError, match="overlap"):
        _ = a + _plane(h=X, domain=((5, 6), (0, 1)))


def test_sources_that_do_not_match_do_not_add():
    a = _plane(h=PlaneWave(wavelength=1, speed=1), units={"h": "u"})
    with pytest.raises(ValueError, match="channels"):
        _ = a + _plane(g=X, units={"g": "u"})
    with pytest.raises(ValueError, match="unit"):
        _ = a + _plane(h=X, units={"h": "K"})
    with pytest.raises(ValueError, match="dimension"):
        _ = a + Formula(dimension=3, h=X, units={"h": "u"})
    grid = ArraySource(
        Grid((2, 2), (0, 0), 1.0), {"h": np.zeros((2, 2))}, units={"h": "u"}
    )
    with pytest.raises(TypeError, match="formula"):
        _ = a + grid
    with pytest.raises(TypeError):
        _ = a + 1


# Names


def test_waves_are_named_as_given_or_in_the_order_they_were_declared():
    first = PlaneWave(wavelength=1, speed=1)
    second = RadialWave(wavelength=1, speed=1, name="ripple")
    third = StandingWave(wavelength=1, frequency=1)
    source = _plane(h=first + second * third + first)
    assert source.waves("h") == (("w0", first), ("ripple", second), ("w2", third))
    with pytest.raises(ValueError, match="ripple"):
        _plane(h=second + RadialWave(wavelength=2, speed=1, name="ripple"))
    with pytest.raises(ValueError, match="w1"):
        _plane(
            h=first
            + PlaneWave(wavelength=3, speed=1)
            + PlaneWave(wavelength=2, speed=1, name="w1")
        )


# Speeds read back from a scene


@pytest.fixture(scope="module")
def speeds():
    admission.DEMOTED.clear()
    session = Session.open(SCENES, "Speeds", config={**SMALL, "frame_rate": 15})
    yield session
    session.close()


def _quantities(session, name, t=1):
    state = session.state_at(F(t))
    (node,) = [n for n in state.nodes if n.name == name]
    return {q.name: (q.value, q.unit) for q in state.quantities[node.id]}


def test_each_wave_answers_its_three_speeds(speeds):
    assert _quantities(speeds, "travelling") == {
        "field.time": (1.0, "s"),
        "field.samples": ((8.0, 4.0), "1"),
        "field.spacing": ((0.25, 0.25), "u"),
        "field.phase_speed": (1.5, "u/s"),
        "field.group_speed": (1.5, "u/s"),
        "field.peak_speed": (1.5, "u/s"),
        "field.wavelength": (2.0, "u"),
        "field.frequency": (0.75, "1/s"),
    }
    for name, expected in {
        "travelling": (1.5, 1.5, 1.5),
        "standing": (1.5, 0.0, 0.0),
        "packet": (2.0, 1.0, 1.0),
        "ripple": (0.8, 0.8, 0.8),
    }.items():
        found = _quantities(speeds, name)
        assert (
            found["field.phase_speed"],
            found["field.group_speed"],
            found["field.peak_speed"],
        ) == tuple((v, "u/s") for v in expected), name
    assert _quantities(speeds, "travelling")["field.wavelength"] == (2.0, "u")
    assert _quantities(speeds, "travelling")["field.frequency"] == (0.75, "1/s")
    assert _quantities(speeds, "packet")["field.frequency"] == (4.0, "1/s")


def test_a_sum_reports_its_parts_speeds_under_their_names_and_none_of_its_own(speeds):
    found = _quantities(speeds, "pair")
    assert "field.phase_speed" not in found
    assert found["field.left.phase_speed"] == (0.8, "u/s")
    assert found["field.left.peak_speed"] == (0.8, "u/s")
    assert found["field.w1.phase_speed"] == (0.8, "u/s")
    assert found["field.w1.wavelength"] == (0.4, "u")
    # A drawing of a field with no wave reports no speed.
    assert not any("speed" in name for name in _quantities(speeds, "still"))


def test_query_on_a_sum_is_the_sum_of_query_on_its_parts(speeds):
    state = speeds.state_at(F(1))
    ids = {n.name: n.id for n in state.nodes if n.name}
    for t in (F(0), F(1, 60), F(7, 15), F(1)):
        for position in ((0.3, -0.2), (1.1, 0.7), (-1.4, 0.0)):
            parts = [
                value_at(speeds.record, t, [PointProbe(ids[n], "h", position)])[0]
                for n in ("left", "right", "pair")
            ]
            assert all(p.interpolation == "exact" for p in parts)
            assert parts[2].value == pytest.approx(
                parts[0].value + parts[1].value, abs=1e-14
            ), (t, position)


def test_a_wave_s_sources_are_read_at_the_tick(speeds):
    ids = {n.name: n.id for n in speeds.state_at(F(1)).nodes if n.name}
    # At 1/60 the query reads tick 1: the travelling wave's cosine there.
    (found,) = value_at(
        speeds.record, F(1, 60), [PointProbe(ids["travelling"], "h", (0.5, 0.0))]
    )
    assert found.value == pytest.approx(
        math.cos(math.pi * 0.5 - TAU * 0.75 / 60), abs=1e-14
    )
    assert (found.interpolation, found.cells) == ("exact", ())


def test_directions_are_unit_vectors_as_declared():
    wave = PlaneWave(wavelength=1, speed=1, direction=DOWN * 3)
    assert wave.direction == (0.0, -1.0, 0.0)
    assert RadialWave(wavelength=1, speed=1, center=RIGHT).center == (1.0, 0.0, 0.0)
