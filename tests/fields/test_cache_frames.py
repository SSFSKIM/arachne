"""A cache drawn: the engine's ``moving-bump`` cache shown by the field
drawings, its bump where its declared speed puts it within one pixel, its
values answered by the point query within the cache's own tolerance, its
quantities, and a play that reads past it refused by name.
"""

from __future__ import annotations

from fractions import Fraction as F
from pathlib import Path

import numpy as np
import pytest

from arachne.assets import load_asset
from arachne.assets.fixtures.caches import BUMP
from arachne.lint.codes import CODES
from arachne.quantities import PointProbe, value_at
from arachne.server.dispatch import Dispatcher
from arachne.server.protocol import REFUSED, RpcError
from arachne.session import Session
from arachne.timeline import admission

from . import cache_scenes
from .cache_scenes import FRAME

SCENES = Path(cache_scenes.__file__)
#: Pixels a unit, and the frame's half width and half height in units.
SCALE = 50
HALF_WIDTH = FRAME["pixel_width"] / SCALE / 2
HALF_HEIGHT = FRAME["pixel_height"] / SCALE / 2
#: One pixel, in units.
PIXEL = 1 / SCALE


def _open(scene: str, rate: int = 15, size=FRAME) -> Session:
    admission.DEMOTED.clear()
    return Session.open(SCENES, scene, config={**size, "frame_rate": rate})


def _grey(session: Session, t) -> np.ndarray:
    """The frame at ``t`` as the values its grey shows, 0 to 1."""
    pixels = np.asarray(session.frame(F(t)).convert("RGBA"))
    return pixels[:, :, 0].astype(float) / 255


def _centre(values: np.ndarray, near: float) -> tuple[float, float]:
    """The bump's centre in a grey frame: the mean position weighted by the
    values within three widths of ``near`` along x, over the picture's rows.
    """
    rows, columns = values.shape
    xs = (np.arange(columns) + 0.5) / SCALE - HALF_WIDTH
    ys = HALF_HEIGHT - (np.arange(rows) + 0.5) / SCALE
    inside_x = np.abs(xs - near) <= 3 * BUMP.sigma
    inside_y = np.abs(ys) < 1
    window = values[np.ix_(inside_y, inside_x)]
    grid_x, grid_y = np.meshgrid(xs[inside_x], ys[inside_y])
    total = window.sum()
    return float((grid_x * window).sum() / total), float(
        (grid_y * window).sum() / total
    )


@pytest.fixture(scope="module")
def picture():
    session = _open("BumpPicture")
    yield session
    session.close()


def _drawing_id(session: Session, t=0) -> str:
    """The stable id of the one drawing of a cache in ``session`` at ``t``."""
    state = session.state_at(t)
    (found,) = [
        node.id
        for node in state.nodes
        if any(q.name == "cache.time" for q in state.quantities.get(node.id, ()))
    ]
    return found


#: Instants of a 15 frames-a-second render, each on one of the cache's
#: steps, and, at 60, instants between them.
ON_STEPS = (F(0), F(2, 3), F(4, 3), F(2), F(8, 3), F(4))
BETWEEN = (F(1, 60), F(1, 30), F(37, 60), F(121, 60), F(239, 60))


def test_the_bump_is_where_its_declared_speed_puts_it_within_one_pixel(picture):
    for t in ON_STEPS:
        expected = BUMP.centre(float(t))[0]
        x, y = _centre(_grey(picture, t), expected)
        assert abs(x - expected) <= PIXEL, (t, x, expected)
        assert abs(y) <= PIXEL, (t, y)


def test_between_steps_the_bump_moves_on_within_one_pixel():
    session = _open("BumpPicture", 60)
    try:
        for t in BETWEEN:
            expected = BUMP.centre(float(t))[0]
            x, _ = _centre(_grey(session, t), expected)
            assert abs(x - expected) <= PIXEL, (t, x, expected)
    finally:
        session.close()


def test_a_draw_in_a_process_that_has_not_mapped_the_cache_maps_it_checked(picture):
    """What a draw worker or a process that never made the source does: it
    opens, digests and maps the file inside the reviewed read
    (``tests/helpers/draw_reads.py``, ``CHECKED_READS``).
    """
    from arachne.assets import caches

    with caches._LOCK:
        caches._MAPS.clear()
        caches._DIGESTED.clear()
    t = F(7, 15)
    expected = BUMP.centre(float(t))[0]
    x, _ = _centre(_grey(picture, t), expected)
    assert abs(x - expected) <= PIXEL
    assert caches._MAPS


def test_frames_two_rates_share_are_the_same_bytes(picture):
    fast = _open("BumpPicture", 60)
    try:
        for t in (F(0), F(1, 3), F(2), F(4)):
            assert np.array_equal(
                np.asarray(picture.frame(t)), np.asarray(fast.frame(t))
            ), t
    finally:
        fast.close()


def test_the_query_answers_the_cache_s_value_within_its_tolerance(picture):
    channel = load_asset("fixture:moving-bump").manifest.cache.channel("density")
    assert channel.tolerance is not None
    drawing = _drawing_id(picture)
    rng = np.random.default_rng(5)
    worst = 0.0
    # Instants on ticks between the cache's steps, and points between its
    # samples near the bump, where the values change most.
    for tick in (1, 3, 7, 61, 130, 238):
        t = F(tick, 60)
        centre = BUMP.centre(float(t))
        for _ in range(8):
            point = centre + rng.uniform(-0.6, 0.6, 2)
            (found,) = value_at(
                picture.record, t, [PointProbe(drawing, "density", tuple(point))]
            )
            assert (found.result, found.interpolation) == ("value", "linear")
            assert len(found.cells) == 4
            expected = float(BUMP.density(point, float(t)))
            worst = max(worst, abs(found.value - expected))
            assert abs(found.value - expected) <= channel.tolerance, (t, point)
    # The probes reach the error the tolerance bounds, not only its noise.
    assert worst > channel.tolerance / 50


def test_a_drawing_of_a_cache_reports_its_time_step_and_spacing(picture):
    drawing = _drawing_id(picture)
    # A frame of the 15 a second render, between two of the cache's steps
    # for none: its steps are a fifteenth of a second apart too.
    found = {q.name: q.value for q in picture.state_at(F(26, 15)).quantities[drawing]}
    assert found["cache.time"] == found["field.time"] == pytest.approx(26 / 15)
    assert found["cache.step"] == pytest.approx(1 / 15)
    assert found["cache.spacing"] == pytest.approx((0.1, 0.1))
    units = {q.name: q.unit for q in picture.state_at(0).quantities[drawing]}
    assert (units["cache.time"], units["cache.step"], units["cache.spacing"]) == (
        "s",
        "s",
        "u",
    )


def test_a_scene_of_cache_drawings_is_a_cpu_frame(picture):
    assert picture.route == "cpu"


def test_a_late_slow_clock_maps_scene_time_to_cache_time():
    session = _open("SlowBump", size={"pixel_width": 96, "pixel_height": 48})
    try:
        drawing = _drawing_id(session, 1)
        for t, cache_time in ((1, 0), (6, 2.5), (9, 4)):
            found = {q.name: q.value for q in session.state_at(t).quantities[drawing]}
            assert found["cache.time"] == pytest.approx(cache_time), t
    finally:
        session.close()


def test_a_cache_held_still_shows_and_answers_its_held_step():
    session = _open("HeldOnALastStep", size={"pixel_width": 96, "pixel_height": 48})
    try:
        drawing = _drawing_id(session, 1)
        for t in (3, 4.5, 6):
            found = {q.name: q.value for q in session.state_at(t).quantities[drawing]}
            assert found["cache.time"] == pytest.approx(3), t
        point = tuple(BUMP.centre(3.0))
        (found,) = value_at(
            session.record, F(5), [PointProbe(drawing, "density", point)]
        )
        assert found.value == pytest.approx(1.0, abs=1e-6)
    finally:
        session.close()


def test_arrows_of_a_cache_end_at_its_vectors(tmp_path):
    session = _open("BumpArrows", size={"pixel_width": 96, "pixel_height": 48})
    try:
        arrows = session.scene.arrows
        time = arrows._field_time
        place = arrows.placement
        drawn = [b for b in arrows.submobjects if len(np.asarray(b.points)) > 4]
        count = 0
        for band in drawn:
            polygons = np.asarray(band.points).reshape(-1, 28, 3)
            feet = (polygons[:, 0] + polygons[:, 24]) / 2 - place[:, 3]
            tips = polygons[:, 12] - place[:, 3]
            # The feet are samples of the cache: its values there are the
            # closed form's, to the 32-bit floats' rounding.
            expected = BUMP.flux(feet[:, :2], float(time))
            assert np.allclose(
                tips[:, :2] - feet[:, :2], expected, atol=1e-6, rtol=1e-6
            )
            assert np.all(tips[:, 2] == feet[:, 2])
            count += len(polygons)
        assert count > 0
    finally:
        session.close()


# A play past the cache


def _refused(tmp_path: Path, scene: str) -> RpcError:
    server = Dispatcher()
    config = {
        "pixel_width": 96,
        "pixel_height": 48,
        "media_dir": str(tmp_path / "media"),
    }
    with pytest.raises(RpcError) as raised:
        server.handle("open", {"file": str(SCENES), "scene": scene, "config": config})
    return raised.value


def _line(tag: str) -> int:
    for number, line in enumerate(SCENES.read_text().splitlines(), start=1):
        if line.rstrip().endswith(f"# @{tag}"):
            return number
    raise LookupError(tag)


def _too_short(error: RpcError, line: int) -> dict:
    assert error.code == REFUSED, error.data
    finding = error.data["finding"]
    assert finding["code"] == "cache.too_short"
    assert finding["severity"] == "error"
    assert finding["fix"] == CODES["cache.too_short"].fix
    assert finding["line"] == line
    detail = finding["detail"]
    assert detail["asset"] == "moving-bump"
    assert detail["duration"] == 4.0
    assert detail["object"]
    return detail


def test_a_play_one_tick_longer_than_the_cache_is_refused_at_its_line(tmp_path):
    error = _refused(tmp_path, "RunsPastTheCache")
    detail = _too_short(error, _line("past-the-cache"))
    assert detail["t"] == float(F(241, 60))
    assert detail["cache_time"] == float(F(241, 60))
    assert "past its last step" in error.data["finding"]["message"]


def test_a_drawing_made_before_the_cache_s_first_step_is_refused(tmp_path):
    error = _refused(tmp_path, "StartsBeforeTheCache")
    detail = _too_short(error, _line("before"))
    assert (detail["t"], detail["cache_time"]) == (0.0, -1.0)
    assert "before its first step" in error.data["finding"]["message"]
