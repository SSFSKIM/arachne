"""Frames of level curves, field lines and displaced objects, drawn from the
record: each drawn where its closed form puts it, each drawing both fixture
grids, the same bytes at an instant two frame rates share; and the arrows'
default count of colour bands, measured on their pixels.
"""

from __future__ import annotations

from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

from arachne.mobject.fields.vectors import DEFAULT_BANDS, _feet, _polygons
from arachne.mobject.three_d.coloring import to_bytes
from arachne.session import Session
from arachne.timeline import admission

from . import plane_scenes
from .colour_difference import ciede2000, lab

SCENES = Path(plane_scenes.__file__)
SIZE = {"pixel_width": 192, "pixel_height": 108}
#: 67.5 pixels a unit.
PROBE = {"pixel_width": 960, "pixel_height": 540}


def _open(scene: str, rate: int, size: dict[str, int] = SIZE) -> Session:
    admission.DEMOTED.clear()
    return Session.open(SCENES, scene, config={**size, "frame_rate": rate})


def _pixels(session: Session, t) -> np.ndarray:
    return np.asarray(session.frame(F(t)).convert("RGBA"))


def _at_pixel(pixels: np.ndarray, x: float, y: float) -> np.ndarray:
    """The pixel of ``pixels`` (the frame 8 units tall) at scene ``(x, y)``."""
    height, width = pixels.shape[:2]
    frame_width = 8 * width / height
    column = int((x + frame_width / 2) / frame_width * width)
    row = int((4 - y) / 8 * height)
    return pixels[row, column, :3].astype(int)


def _red(pixel: np.ndarray) -> bool:
    return bool(pixel[0] > 200 and pixel[1] < 80 and pixel[2] < 80)


def test_an_instant_two_frame_rates_share_draws_the_same_bytes():
    slow, fast = _open("PlaneDrawingsAt", 15), _open("PlaneDrawingsAt", 60)
    try:
        for t in (F(0), F(1), F(4, 3), F(2)):
            assert np.array_equal(_pixels(slow, t), _pixels(fast, t)), t
    finally:
        slow.close()
        fast.close()


def test_each_drawing_draws_both_fixture_grids():
    session = _open("PlaneFixtures", 15)
    try:
        pixels = _pixels(session, F(1, 2))
        background = pixels[0, 0].tolist()
        state = session.state_at(F(1, 2))
        names = (
            "baked_levels",
            "held_levels",
            "held_lines",
            "baked_lines",
            "held_row",
            "baked_row",
            "held_shift",
        )
        assert sorted(n.name for n in state.nodes if n.name in names) == sorted(names)
        for node in state.nodes:
            if node.name not in names:
                continue
            left, top, right, bottom = (int(round(v)) for v in node.screen_box)
            region = pixels[top : bottom + 1, left : right + 1].reshape(-1, 4)
            assert any(p != background for p in region.tolist()), node.name
    finally:
        session.close()


def test_a_level_curve_is_drawn_on_its_circle():
    session = _open("LevelProbe", 15, PROBE)
    try:
        pixels = _pixels(session, 0)
        for angle in np.linspace(0, 2 * np.pi, 13)[:-1]:
            on = (np.cos(angle), np.sin(angle))
            assert _red(_at_pixel(pixels, *on)), angle
            for radius in (0.8, 1.2):
                off = (radius * np.cos(angle), radius * np.sin(angle))
                assert not _red(_at_pixel(pixels, *off)), (angle, radius)
    finally:
        session.close()


def test_a_field_line_is_drawn_on_its_circle():
    session = _open("LineProbe", 15, PROBE)
    try:
        pixels = _pixels(session, 0)
        for angle in np.linspace(0, 2 * np.pi, 13)[:-1]:
            on = (1.5 * np.cos(angle), 1.5 * np.sin(angle))
            assert _red(_at_pixel(pixels, *on)), angle
            for radius in (1.3, 1.7):
                off = (radius * np.cos(angle), radius * np.sin(angle))
                assert not _red(_at_pixel(pixels, *off)), (angle, radius)
    finally:
        session.close()


# Instants on the 15 fps grid: between two frames a running drawing shows
# the earlier frame, as a render does.
@pytest.mark.parametrize("t", [F(0), F(2, 5), F(14, 15)])
def test_a_wave_on_a_row_of_dots_and_on_a_line_is_drawn_where_it_puts_them(t):
    session = _open("RowProbe", 15, PROBE)
    try:
        pixels = _pixels(session, t)
        for x in np.linspace(-3, 3, 13):
            height = 0.5 * np.cos(np.pi * x - 1.5 * np.pi * float(t))
            assert _red(_at_pixel(pixels, x, height)), (x, "dot")
            assert not _red(_at_pixel(pixels, x, height + 0.25)), (x, "above the dot")
            assert not _red(_at_pixel(pixels, x, height - 0.25)), (x, "below the dot")
            if abs(x) == 3:
                # A pixel on the line's end is half covered by its butt.
                continue
            assert _red(_at_pixel(pixels, x, 1.5 + height)), (x, "line")
            assert not _red(_at_pixel(pixels, x, 1.8 + height)), (x, "above the line")
    finally:
        session.close()


def _interiors(
    polygons: np.ndarray, width: int, height: int, margin: float
) -> list[tuple[np.ndarray, np.ndarray]]:
    """The pixels (rows, columns) whose centres lie inside each polygon,
    ``margin`` pixels or more from its edges and inside no other polygon.
    """
    frame_width = 8 * width / height
    scale = height / 8

    def to_pixels(points: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [(points[:, 0] + frame_width / 2) * scale, (4 - points[:, 1]) * scale]
        )

    corners = [to_pixels(polygon[0::4]) for polygon in polygons]
    covered = np.zeros((height, width), dtype=np.int32)
    inside_of = []
    for corner in corners:
        low = np.floor(corner.min(axis=0)).astype(int)
        high = np.ceil(corner.max(axis=0)).astype(int)
        cols, rows = np.meshgrid(
            np.arange(max(low[0], 0), min(high[0] + 1, width)),
            np.arange(max(low[1], 0), min(high[1] + 1, height)),
        )
        px, py = cols.ravel() + 0.5, rows.ravel() + 0.5
        a, b = corner, np.roll(corner, -1, axis=0)
        crossing = ((a[:, 1, None] > py) != (b[:, 1, None] > py)) & (
            px
            < (b[:, 0, None] - a[:, 0, None])
            * (py - a[:, 1, None])
            / (b[:, 1, None] - a[:, 1, None] + 1e-300)
            + a[:, 0, None]
        )
        inside = crossing.sum(axis=0) % 2 == 1
        edge = b - a
        share = np.clip(
            (
                (px - a[:, 0, None]) * edge[:, 0, None]
                + (py - a[:, 1, None]) * edge[:, 1, None]
            )
            / (edge[:, 0, None] ** 2 + edge[:, 1, None] ** 2),
            0,
            1,
        )
        distance = np.hypot(
            px - (a[:, 0, None] + share * edge[:, 0, None]),
            py - (a[:, 1, None] + share * edge[:, 1, None]),
        ).min(axis=0)
        rows_in, cols_in = rows.ravel()[inside], cols.ravel()[inside]
        covered[rows_in, cols_in] += 1
        keep = inside & (distance >= margin)
        inside_of.append((rows.ravel()[keep], cols.ravel()[keep]))
    return [(r[covered[r, c] == 1], c[covered[r, c] == 1]) for r, c in inside_of]


def _band_difference(bands: int) -> tuple[float, int, int]:
    """The largest CIEDE2000 difference, over every arrow's interior pixels,
    between the colour arrows in ``bands`` bands are drawn in and the colour
    of each arrow's own length; and how many arrows have interior pixels, of
    how many.
    """
    width, height = 1920, 1080
    session = _open(f"Bands{bands}", 15, {"pixel_width": width, "pixel_height": height})
    try:
        pixels = _pixels(session, 0)
        arrows = next(
            m for m in session.scene.mobjects if type(m).__name__ == "FieldVectors"
        )
        sampling = arrows._field_sampling
        feet = _feet(sampling)
        values = np.asarray(arrows.source.read("v", feet, F(0)).values)
        lengths = np.linalg.norm(values, axis=1)
        polygons = _polygons(feet, values * sampling[6], sampling[3])
        own = to_bytes(arrows._field_coloring.evaluate(lengths))[:, :3]
        worst, measured = 0.0, 0
        for (rows, cols), colour in zip(
            _interiors(polygons, width, height, margin=1.0), own, strict=True
        ):
            if not len(rows):
                continue
            measured += 1
            drawn = pixels[rows, cols, :3]
            found = ciede2000(lab(drawn), lab(np.broadcast_to(colour, drawn.shape)))
            worst = max(worst, float(found.max()))
        return worst, measured, len(feet)
    finally:
        session.close()


def test_the_arrows_default_count_of_bands_is_the_fewest_that_keeps_every_arrow_s_colour():
    # The rule: the fewest of 32, 64 and 128 bands with which no arrow's
    # interior is 2.3 or more in CIEDE2000 from its own length's colour.
    assert DEFAULT_BANDS == 64
    worst, measured, count = _band_difference(64)
    assert measured >= 0.9 * count
    assert worst < 2.3, worst
    fewer, measured, _ = _band_difference(32)
    assert measured >= 0.9 * count
    assert fewer >= 2.3, fewer
