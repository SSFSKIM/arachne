"""The moved set: how far each drawable's own box moved between two frames,
read from the record at the size asked, the same on Cairo and on the core;
the footprints Cairo's replay knows whole; and the comparator's stale test
reading both: a painted parent standing still, an object hidden in part,
an illustration on twos and one boiled give no finding, and a frame held
over is stale.

Frames here are 480 x 270 over CE's 8-unit frame height: 33.75 pixels a
unit.
"""

from __future__ import annotations

import math
import textwrap
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("arachne_compare")

from arachne_compare import compare

from arachne.timeline import footprint

from . import moved_scenes, reported_scenes

SCENES = Path(moved_scenes.__file__)
REPORTED = Path(reported_scenes.__file__)

FRAME = {"pixel_width": 480, "pixel_height": 270, "frame_rate": 15}
#: At every tick of the scene's clock, as an illustration on twos is drawn.
EVERY_TICK = {**FRAME, "frame_rate": 60}
#: Pixels a unit, at 480 x 270.
UNIT = 33.75
#: How far a side of a box may stand from where a translation puts it.
NEAR = 0.05


def _id(session, t, type_name: str) -> str:
    (node,) = [n for n in session.state_at(t).nodes if n.type == type_name]
    return node.id


def _session(session_of, scene: str, path: str, settings=FRAME, file=SCENES):
    if path == "core":
        pytest.importorskip("arachne_core")
        return session_of(scene, file, **settings, draw_path="core")
    return session_of(scene, file, **settings)


def _instants(session) -> list[Fraction]:
    """The instants of the session's frames as a render writes them."""
    _, instants, _ = footprint._render_grid(session)
    return list(instants)


def _moves(session) -> list[dict[str, float]]:
    """The moved set of each pair of consecutive frames."""
    instants = _instants(session)
    return [
        dict(footprint.moved_between(session, a, b))
        for a, b in zip(instants, instants[1:], strict=False)
    ]


def _maps(session, path: str):
    if path == "core":
        maps = footprint.ReportedMaps(session, session)
    else:
        maps = footprint.ReplayMaps(session, session)
    return maps, maps.frames["candidate"]


def _verdict(maps, frames, key: str):
    """The comparison of a session with itself, every frame read, the
    stale test given the moved set.
    """
    return compare(
        frames,
        frames,
        mode="same",
        maps=maps,
        changed=maps.changed,
        moved=maps.moved,
        plays=maps.frames["candidate"].plays,
        fps=maps.frames["candidate"].fps,
        seed=0,
        key=key,
        sampled=range(len(frames)),
    )


def test_a_still_parent_stands_while_the_dot_it_holds_moves(session_of):
    """The square's own box stands; the dot's moves by its shift a frame."""
    session = session_of("StillParent", SCENES, **FRAME)
    parent, dot = _id(session, 0, "Square"), _id(session, 0, "Dot")
    moves = _moves(session)
    assert len(moves) == 7
    per_frame = moved_scenes.SHIFT / moved_scenes.RUN / 15 * UNIT
    for moved in moves:
        assert moved[parent] == 0.0
        assert moved[dot] == pytest.approx(per_frame, abs=NEAR)


@pytest.mark.parametrize("path", ["cairo", "core"])
def test_a_surface_stands_while_a_dot_it_holds_moves_apart(session_of, path):
    """The surface's faces are its drawable; the dot it holds is another:
    the surface's move is its faces', none, and compared with itself the
    scene has no finding, though the surface is known whole on the core.
    """
    session = _session(session_of, "SurfaceWithChild", path)
    surface, dot = _id(session, 0, "Surface"), _id(session, 0, "Dot")
    per_frame = 1.5 / moved_scenes.RUN / 15 * UNIT
    for moved in _moves(session):
        assert moved[surface] == 0.0
        assert moved[dot] == pytest.approx(per_frame, abs=NEAR)
    maps, frames = _maps(session, path)
    verdict = _verdict(maps, frames, "surface")
    assert {f.code for f in verdict.findings} == set()


def test_a_drawable_outside_the_frame_at_both_frames_has_not_moved(session_of):
    """Kept to the frame, a box wholly outside it at both instants is no
    box at all, wherever its sides went.
    """
    session = session_of("OffFrame", SCENES, **FRAME)
    away = min(
        (n for n in session.state_at(0).nodes if n.type == "Square"),
        key=lambda n: n.screen_box[0],
    ).id
    moves = _moves(session)
    assert moves
    assert all(moved[away] == 0.0 for moved in moves)


PICTURED = """\
from arachne import *


class OverAPicture(Scene):
    def construct(self):
        self.camera.background_image = {image!r}
        self.camera.init_background()
        square = Square(side_length=1, color=RED, fill_opacity=1, stroke_width=0)
        self.add(square.move_to(LEFT * 3))
        self.play(square.animate.shift(RIGHT * 3), run_time=0.5, rate_func=linear)
"""


def test_a_square_moved_over_a_background_picture_is_untested(tmp_path, session_of):
    """Over a picture the camera paints behind everything, the pixels a
    replay's removal changes need not be all of a drawable's picture: no
    footprint is known whole, so the moved square is untested, not judged.
    """
    rows = np.linspace(0, 255, 270, dtype=np.uint8)[:, None]
    picture = np.zeros((270, 480, 4), dtype=np.uint8)
    picture[..., 0] = rows
    picture[..., 1] = np.linspace(0, 255, 480, dtype=np.uint8)[None, :]
    picture[..., 3] = 255
    image = tmp_path / "picture.png"
    Image.fromarray(picture, mode="RGBA").save(image)
    scene = tmp_path / "pictured.py"
    scene.write_text(textwrap.dedent(PICTURED.format(image=str(image))))
    session = session_of("OverAPicture", scene, **FRAME)
    square = _id(session, 0, "Square")
    maps, frames = _maps(session, "cairo")
    first = maps.map("candidate", 0, None)
    assert first.objects[square].mask.any()
    assert first.objects[square].whole is None
    verdict = _verdict(maps, frames, "pictured")
    assert {f.code for f in verdict.findings} == set()
    assert verdict.counts["stale_untested"] == len(frames) - 1


@pytest.mark.parametrize(
    ("scene", "settings", "file"),
    [
        ("StillParent", FRAME, SCENES),
        ("SurfaceWithChild", FRAME, SCENES),
        ("OffFrame", FRAME, SCENES),
        ("Overlapping", FRAME, SCENES),
        ("Stepped", EVERY_TICK, SCENES),
        ("Boiled", EVERY_TICK, SCENES),
        ("StillMoved", FRAME, SCENES),
        ("Orbited", FRAME, REPORTED),
    ],
)
def test_the_moved_set_is_the_same_on_both_paths(session_of, scene, settings, file):
    """Asked of a session the core draws, the moved set is the one a
    session of the same scene on Cairo gives, pair for pair.
    """
    cairo = _session(session_of, scene, "cairo", settings, file)
    core = _session(session_of, scene, "core", settings, file)
    on_cairo = _moves(cairo)
    assert _moves(core) == on_cairo
    assert any(value > 0 for moved in on_cairo for value in moved.values())


def test_a_move_is_read_at_the_size_asked(session_of):
    """The lone square moves down only: at 854 x 480 its move is the one at
    480 x 270 scaled by the frames' heights.
    """
    session = session_of("Overlapping", SCENES, **FRAME)
    lone = _overlapping_ids(session)["lone"]
    a, b = Fraction(2, 15), Fraction(3, 15)
    executed = footprint.moved_between(session, a, b)[lone]
    assert executed == pytest.approx(1 / moved_scenes.RUN / 15 * UNIT, abs=NEAR)
    larger = footprint.moved_between(session, a, b, "low_quality")[lone]
    assert larger == pytest.approx(executed * 480 / 270, abs=NEAR)


def test_a_still_s_move_is_its_place_s(session_of):
    """The one frame of a still is on display at both instants: its move is
    where it is, never a change of content.
    """
    session = session_of("StillMoved", SCENES, **FRAME)
    still = _id(session, 0, "Still")
    per_frame = moved_scenes.SHIFT / moved_scenes.RUN / 15 * UNIT
    for moved in _moves(session):
        assert math.isfinite(moved[still])
        assert moved[still] == pytest.approx(per_frame, abs=NEAR)


def _overlapping_ids(session) -> dict[str, str]:
    """The three squares of :class:`~.moved_scenes.Overlapping` by role."""
    squares = sorted(
        (n for n in session.state_at(0).nodes if n.type == "Square"),
        key=lambda n: n.screen_box[0],
    )
    lone, lower, upper = squares
    return {"lone": lone.id, "lower": lower.id, "upper": upper.id}


@pytest.mark.parametrize("path", ["cairo", "core"])
def test_a_moved_object_hidden_in_part_is_untested(session_of, path):
    """The lower square moves under the upper one at every frame: it is
    never known whole, so counted untested and in no finding; the lone
    square moves, is known whole and repainted, and is nothing.
    """
    session = _session(session_of, "Overlapping", path)
    ids = _overlapping_ids(session)
    maps, frames = _maps(session, path)
    first = maps.map("candidate", 0, None)
    assert first is not None
    assert first.objects[ids["lone"]].whole is True
    assert first.objects[ids["lower"]].whole is not True
    if path == "cairo":
        # Its box meets the lower square's: not known.
        assert first.objects[ids["upper"]].whole is None
    verdict = _verdict(maps, frames, "overlap")
    assert {f.code for f in verdict.findings} == set()
    assert verdict.counts["stale_untested"] == len(frames) - 1
    moves = _moves(session)
    assert all(moved[ids["upper"]] == 0.0 for moved in moves)
    assert all(moved[ids["lower"]] >= 1 for moved in moves)


@pytest.mark.parametrize("path", ["cairo", "core"])
def test_an_illustration_on_twos_moves_only_at_its_drawings(session_of, path):
    """Drawn 12 times a second at 60 frames a second, the square's move is
    nothing inside a drawing and a drawing's shift across a boundary; the
    comparison finds nothing, neither flicker nor stale.
    """
    session = _session(session_of, "Stepped", path, EVERY_TICK)
    square = _id(session, 0, "Square")
    moves = _moves(session)
    assert len(moves) == 29
    step = 60 // moved_scenes.DRAWINGS
    drawing = moved_scenes.SHIFT / moved_scenes.RUN / moved_scenes.DRAWINGS * UNIT
    for j, moved in enumerate(moves, start=1):
        if j % step:
            assert moved[square] == 0.0, j
        else:
            assert moved[square] == pytest.approx(drawing, abs=NEAR), j
    maps, frames = _maps(session, path)
    verdict = _verdict(maps, frames, "stepped")
    assert {f.code for f in verdict.findings} == set()
    assert verdict.verdict == "pass"


@pytest.mark.parametrize("path", ["cairo", "core"])
def test_a_boiled_illustration_changes_at_each_boil_step_and_is_no_flicker(
    session_of, path
):
    """Boiled 20 times a second, the square is a recorded change at each
    boil step, between its drawings too; compared with itself, nothing is
    flicker and nothing is stale.
    """
    session = _session(session_of, "Boiled", path, EVERY_TICK)
    square = _id(session, 0, "Square")
    instants = _instants(session)
    rate = moved_scenes.BOIL.rate
    boiled = 0
    for a, b in zip(instants, instants[1:], strict=False):
        if math.floor(a * rate) != math.floor(b * rate):
            assert square in footprint.changed_between(session, a, b).ids, b
            boiled += 1
    assert boiled >= 9
    maps, frames = _maps(session, path)
    verdict = _verdict(maps, frames, "boiled")
    assert {f.code for f in verdict.findings} == set()
    assert verdict.verdict == "pass"


class _Held(footprint.ReportedMaps):
    """Frame :attr:`held` drawn from the state of the frame before: its
    pixels and its map are that frame's, as a painter that missed the
    frame's state would give them.
    """

    held = 7

    def _entry(self, side, frame):
        return super()._entry(side, frame - 1 if frame == self.held else frame)


def test_a_frame_painted_from_the_state_before_is_stale(session_of):
    """The square slides 22.5 pixels a frame; at the held frame it is
    painted where it was: stale there, and nothing else.
    """
    pytest.importorskip("arachne_core")
    session = session_of("Sliding", REPORTED, **FRAME, draw_path="core")
    square = _id(session, 0, "Square")
    clean = footprint.ReportedMaps(session, session)
    verdict = _verdict(clean, clean.frames["candidate"], "held")
    assert verdict.verdict == "pass"
    held = _Held(session, session)
    verdict = _verdict(held, held.frames["candidate"], "held")
    assert {f.code for f in verdict.findings} == {"gate.stale"}
    (finding,) = verdict.findings
    assert finding.frame == _Held.held
    assert finding.object == square
    assert finding.detail["move"] == pytest.approx(10 / 15 * UNIT, abs=NEAR)


def test_the_maps_moved_sets_are_the_record_s_and_draw_nothing(session_of):
    """Each map source's moved set is :func:`moved_between`'s; the core's
    draws no frame.
    """
    pytest.importorskip("arachne_core")
    from arachne.frame_ir.core_painter import CorePainter

    cairo = session_of("Overlapping", SCENES, **FRAME)
    replay = footprint.ReplayMaps(cairo, cairo)
    instants = _instants(cairo)
    for i in range(1, len(instants)):
        assert replay.moved(i - 1, i) == footprint.moved_between(
            cairo, instants[i - 1], instants[i]
        )
    core = session_of("Overlapping", SCENES, **FRAME, draw_path="core")
    reported = footprint.ReportedMaps(core, core)
    for frame in range(footprint.ReportedMaps.keep + 2):
        assert reported.map("candidate", frame, None) is not None
    drawn = CorePainter.drawn_total
    found = [reported.moved(i - 1, i) for i in range(1, len(instants))]
    reported.changed(0, 1)
    assert CorePainter.drawn_total == drawn
    assert found == [
        footprint.moved_between(core, instants[i - 1], instants[i])
        for i in range(1, len(instants))
    ]
