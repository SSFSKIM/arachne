"""Frames of waves: a crest, a packet's envelope and two sources' nodes are
where the declared numbers put them, within one pixel.

Each scene draws a picture in grey at one cell a pixel, 50 pixels a unit
(``wave_scenes``), so a row of the frame is the source's values along a
line, read back through the grey scale.
"""

from __future__ import annotations

import math
from fractions import Fraction as F
from pathlib import Path

import numpy as np

from arachne.session import Session
from arachne.timeline import admission

from . import wave_scenes
from .wave_scenes import CREST, FRAME, PACKET, SLITS, SOURCES

SCENES = Path(wave_scenes.__file__)
#: Pixels a unit, and the frame's half width in units.
SCALE = FRAME["pixel_height"] / FRAME["frame_height"]
HALF_WIDTH = FRAME["frame_width"] / 2
assert FRAME["pixel_width"] / FRAME["frame_width"] == SCALE
#: One pixel, in units.
PIXEL = 1 / SCALE


def _open(scene: str, rate: int = 15) -> Session:
    admission.DEMOTED.clear()
    return Session.open(SCENES, scene, config={**FRAME, "frame_rate": rate})


def column_x(columns: np.ndarray) -> np.ndarray:
    """The scene x of each column's centre."""
    return (np.asarray(columns) + 0.5) / SCALE - HALF_WIDTH


def row_of(y: float) -> int:
    """The row of pixels whose centre is nearest the scene's ``y``."""
    return int(round((FRAME["frame_height"] / 2 - y) * SCALE - 0.5))


def row_values(pixels: np.ndarray, row: int, amplitude: float) -> np.ndarray:
    """The values a row of grey pixels shows, the scale black at
    ``-amplitude`` and white at ``amplitude``.
    """
    grey = np.asarray(pixels)[row, :, 0].astype(float)
    return grey / 255 * 2 * amplitude - amplitude


def _crossing(xs: np.ndarray, values: np.ndarray, low: float, high: float) -> float:
    """Where ``values`` (at ``xs``) crosses 0 once between ``low`` and
    ``high``, linearly between the two pixels around it.
    """
    inside = np.flatnonzero((xs >= low) & (xs <= high))
    signs = np.sign(values[inside])
    (turns,) = np.flatnonzero(signs[:-1] * signs[1:] < 0)
    a, b = inside[turns], inside[turns + 1]
    return float(xs[a] - values[a] * (xs[b] - xs[a]) / (values[b] - values[a]))


def crest_at(xs: np.ndarray, values: np.ndarray, near: float, wavelength: float):
    """The crest nearest ``near``: halfway between the crossings of 0 a
    quarter wavelength either side, where the values are steepest.
    """
    rising = _crossing(xs, values, near - wavelength / 2, near)
    falling = _crossing(xs, values, near, near + wavelength / 2)
    return (rising + falling) / 2


def envelope_peak(xs: np.ndarray, values: np.ndarray, near: float, width: float):
    """The centre of a Gaussian envelope near ``near``: the mean of x weighted
    by the square of the values within three widths of it (a carrier much
    shorter than the envelope moves it by far less than a pixel).
    """
    inside = (xs >= near - 3 * width) & (xs <= near + 3 * width)
    weight = values[inside] ** 2
    return float(np.sum(xs[inside] * weight) / np.sum(weight))


def node_at(xs: np.ndarray, largest: np.ndarray, near: float, level: float = 0.15):
    """The node nearest ``near`` of ``largest`` (at ``xs``), the most a
    point's value reaches over a period, which falls to 0 at a node and
    rises either side: halfway between where it passes ``level`` on its way
    down and on its way up, each found linearly between two pixels.
    """
    least = int(np.argmin(np.where(np.abs(xs - near) <= 0.15, largest, np.inf)))

    def passes(step: int) -> float:
        i = least
        while largest[i + step] < level:
            i += step
        a, b = i, i + step
        return float(
            xs[a] + (level - largest[a]) * (xs[b] - xs[a]) / (largest[b] - largest[a])
        )

    return (passes(-1) + passes(1)) / 2


def node_positions(y: float, low: float, high: float) -> list[float]:
    """Where, on the line at ``y`` between ``low`` and ``high``, the paths
    from the two sources differ by an odd number of half wavelengths.
    """
    (ax, ay, _), (bx, by, _) = SOURCES
    wavelength = SLITS[0].wavelength

    def difference(x: float) -> float:
        return math.hypot(x - ax, y - ay) - math.hypot(x - bx, y - by)

    found = []
    xs = np.linspace(low, high, 4001)
    for n in range(-10, 10):
        target = (n + 0.5) * wavelength
        gaps = [difference(x) - target for x in xs]
        for i in range(len(xs) - 1):
            if gaps[i] * gaps[i + 1] < 0:
                a, b = xs[i], xs[i + 1]
                for _ in range(60):
                    middle = (a + b) / 2
                    if (difference(a) - target) * (difference(middle) - target) <= 0:
                        b = middle
                    else:
                        a = middle
                found.append((a + b) / 2)
    return sorted(found)


def _frame(session: Session, t) -> np.ndarray:
    return np.asarray(session.frame(F(t)).convert("RGBA"))


#: Five frames of a 15 frames-a-second render, each on a tick.
INSTANTS = (F(0), F(2, 3), F(4, 3), F(2), F(8, 3))
#: The row the probes read: in the picture, which spans y from -1 to 1.
ROW = row_of(0.49)


def test_a_crest_is_where_the_phase_speed_puts_it_within_one_pixel():
    session = _open("Crest")
    try:
        xs = column_x(np.arange(FRAME["pixel_width"]))
        for t in INSTANTS:
            values = row_values(_frame(session, t), ROW, CREST.amplitude)
            expected = CREST.phase_speed * float(t)
            found = crest_at(xs, values, expected, CREST.wavelength)
            assert abs(found - expected) <= PIXEL, (t, found, expected)
    finally:
        session.close()


def test_a_wave_at_15_and_60_frames_a_second_draws_the_same_bytes():
    slow, fast = _open("Crest"), _open("Crest", 60)
    try:
        for t in (F(0), F(1, 3), F(1), F(2)):
            assert np.array_equal(_frame(slow, t), _frame(fast, t)), t
    finally:
        slow.close()
        fast.close()


def test_a_packet_s_envelope_is_where_its_group_speed_puts_it_within_one_pixel():
    session = _open("PacketPeak")
    try:
        xs = column_x(np.arange(FRAME["pixel_width"]))
        start = PACKET.center[0]
        for t in INSTANTS:
            values = row_values(_frame(session, t), ROW, PACKET.amplitude)
            expected = start + PACKET.group_speed * float(t)
            found = envelope_peak(xs, values, expected, PACKET.width)
            assert abs(found - expected) <= PIXEL, (t, found, expected)
            if t:
                # Not where its crests' speed would have taken it.
                assert abs(start + PACKET.phase_speed * float(t) - found) > 0.1
    finally:
        session.close()


def test_two_sources_nodes_are_where_the_path_differences_put_them():
    session = _open("Interference")
    try:
        xs = column_x(np.arange(FRAME["pixel_width"]))
        y = FRAME["frame_height"] / 2 - (ROW + 0.5) / SCALE
        # A node is still at every instant: the largest value it shows over
        # a period's frames is least there.
        largest = np.max(
            [
                np.abs(row_values(_frame(session, F(2 * k, 15)), ROW, 2.0))
                for k in range(8)
            ],
            axis=0,
        )
        nodes = node_positions(y, -6.5, 6.5)
        assert len(nodes) >= 4
        for node in nodes:
            found = node_at(xs, largest, node)
            assert abs(found - node) <= PIXEL, (node, found)
            assert largest[np.abs(xs - node) <= PIXEL].min() < 0.1, node
    finally:
        session.close()
