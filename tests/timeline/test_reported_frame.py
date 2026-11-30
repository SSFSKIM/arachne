"""A frame drawn by the core with the core's own report of that draw: the
object map is read from which leaves the core composited at each pixel, a
frame's pixels and its map always come from one draw, what cannot be
answered so is refused by name, and the comparator finds a missing object
from the maps. The changed set is the record's on every draw path.

Frames here are mostly 480 x 270 over CE's 8-unit frame height: 33.75 pixels
a unit, the origin at the corner shared by pixels (239, 134) and (240, 135).
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("arachne_compare")
pytest.importorskip("arachne_core")

from arachne_compare import compare

from arachne.timeline import footprint

from ..frame_ir import camera_scenes
from . import footprint_scenes, reported_scenes

SCENES = Path(reported_scenes.__file__)
FOOTPRINT_SCENES = Path(footprint_scenes.__file__)
CAMERA_SCENES = Path(camera_scenes.__file__)

#: Large enough for a cluster to need 26 pixels (0.02% of the frame).
FRAME = {"pixel_width": 480, "pixel_height": 270, "frame_rate": 15}
CORE = {**FRAME, "draw_path": "core"}

RED = (255, 0, 0)
BLUE = (0, 0, 255)
YELLOW = (255, 255, 0)


def _id(session, t, type_name: str) -> str:
    (node,) = [n for n in session.state_at(t).nodes if n.type == type_name]
    return node.id


def _canvas(found, shape) -> np.ndarray:
    """A footprint's mask over the whole frame."""
    canvas = np.zeros(shape, dtype=bool)
    x0, y0, x1, y1 = found.box
    canvas[y0:y1, x0:x1] = found.mask
    return canvas


def _near(pixels: np.ndarray, colour, tolerance: int = 8) -> np.ndarray:
    return np.all(
        np.abs(pixels[..., :3].astype(int) - np.array(colour)) <= tolerance, axis=2
    )


def test_each_frame_s_map_describes_its_own_pixels(session_of):
    """Frames asked out of order, again after others, and at instants whose
    frames the session keeps: each answer's footprint of the square lies
    where its own pixels show the square, and its pixels are the session's
    frame there. The painter's last draw before each answer was of another
    instant.
    """
    session = session_of("Sliding", SCENES, **CORE)
    early, middle, late = (Fraction(k, 15) for k in (2, 7, 12))
    square = _id(session, middle, "Square")
    for t in (early, middle, late):
        session.frame(t)  # kept for reuse
    seqs = []
    boxes = {}
    for t in (late, early, late, middle, early):
        session.frame(t)  # its kept pixels, drawing nothing
        found = footprint.reported_frame(session, t)
        assert found.provenance["fresh"] is True
        assert found.provenance["instant"] == t
        assert found.provenance["painter"] == "core"
        np.testing.assert_array_equal(found.pixels, np.asarray(session.frame(t)))
        where = _canvas(found.map.objects[square], found.pixels.shape[:2])
        shows = _near(found.pixels, RED)
        assert shows.sum() > 500
        assert not (shows & ~where).any()
        assert shows[where].mean() > 0.8
        boxes.setdefault(t, set()).add(found.map.objects[square].box)
        seqs.append(found.seq)
    assert all(len(found) == 1 for found in boxes.values())
    assert len(set().union(*boxes.values())) == 3
    assert seqs == sorted(set(seqs))


def test_the_plane_in_front_owns_each_side_of_a_crossing(session_of):
    session = session_of("Crossed", SCENES, **CORE)
    t = Fraction(0)
    red, blue = _id(session, t, "Square"), _id(session, t, "Rectangle")
    found = footprint.reported_frame(session, t)
    shape = found.pixels.shape[:2]
    on_red = _canvas(found.map.objects[red], shape)
    on_blue = _canvas(found.map.objects[blue], shape)
    left, right = (135, 210), (135, 270)
    assert on_red[left]
    assert not on_blue[left]
    assert on_blue[right]
    assert not on_red[right]
    assert _near(found.pixels, RED)[left]
    assert _near(found.pixels, BLUE)[right]
    # Each footprint stops at the line where the planes meet.
    rows = slice(100, 170)
    assert np.flatnonzero(on_red[rows].any(axis=0)).max() <= 241
    assert np.flatnonzero(on_blue[rows].any(axis=0)).min() >= 238
    assert found.map.complete


def test_a_thin_line_s_footprint_is_where_the_frame_shows_it(session_of):
    session = session_of("Thin", SCENES, **CORE)
    t = Fraction(0)
    line = _id(session, t, "Line")
    found = footprint.reported_frame(session, t)
    where = _canvas(found.map.objects[line], found.pixels.shape[:2])
    shows = np.any(found.pixels[..., :3] != found.pixels[0, 0, :3], axis=2)
    assert where.any()
    assert np.array_equal(where, shows)
    assert where.sum(axis=0).max() <= 3


def test_a_missing_thin_object_is_missing_and_a_hidden_one_is_empty(session_of):
    """A scene and its variant without a short thin line, compared through
    the core's maps: the line alone is missing. The square wholly behind
    the wall is examined and empty, not whole, and in no finding.
    """
    reference = session_of("Walled", SCENES, **CORE)
    candidate = session_of("WalledWithoutLine", SCENES, **CORE)
    maps = footprint.ReportedMaps(reference, candidate)
    first = maps.reported("reference", 0).map
    other = maps.reported("candidate", 0).map
    differ = set(first.objects) ^ set(other.objects)
    assert len(differ) == 1, (sorted(first.objects), sorted(other.objects))
    (dropped,) = differ
    assert dropped == _id(reference, 0, "Line")
    hidden = first.objects[_id(reference, 0, "Rectangle")]
    assert hidden.examined
    assert hidden.empty
    assert hidden.whole is False
    assert first.objects[_id(reference, 0, "Square")].whole is True
    # The candidate, opened after the reference, renumbered the process's
    # origins: the reference's stream names its slots otherwise than its map.
    assert maps.reported("reference", 0).provenance["table_ids_agree"] is False
    assert maps.reported("candidate", 0).provenance["table_ids_agree"] is True
    verdict = compare(
        maps.frames["reference"],
        maps.frames["candidate"],
        mode="same",
        maps=maps,
        changed=maps.changed,
        plays=maps.plays,
        fps=maps.fps,
        seed=0,
        key="reported",
    )
    assert {f.code for f in verdict.findings} == {"gate.presence.missing"}
    assert {f.object for f in verdict.findings} == {dropped}
    assert not maps.refused


def test_an_opaque_label_owns_its_pixels_and_a_translucent_one_shares_them(
    session_of,
):
    session = session_of("Labelled", SCENES, **CORE)
    t = Fraction(0)
    surface = _id(session, t, "Surface")
    opaque, clear = _id(session, t, "Square"), _id(session, t, "Rectangle")
    found = footprint.reported_frame(session, t)
    shape = found.pixels.shape[:2]
    on = {
        name: _canvas(found.map.objects[name], shape)
        for name in (surface, opaque, clear)
    }
    under_opaque, under_clear = (118, 189), (118, 291)
    assert on[opaque][under_opaque]
    assert not on[surface][under_opaque]
    assert on[clear][under_clear]
    assert on[surface][under_clear]
    assert found.overlay == {opaque, clear}


def test_the_core_s_frame_alone_differs_only_under_the_overlay(session_of):
    """Labels fixed in the frame are painted by Cairo over the core's frame:
    the core's frame alone differs from the frame only where they lie, and
    is the frame where there is no overlay.
    """
    session = session_of("Labelled", SCENES, **CORE)
    t = Fraction(0)
    found = footprint.reported_frame(session, t)
    shape = found.pixels.shape[:2]
    assert found.core_pixels.shape == found.pixels.shape
    under = np.zeros(shape, dtype=bool)
    for name in found.overlay:
        under |= _canvas(found.map.objects[name], shape)
    differs = np.any(found.core_pixels != found.pixels, axis=2)
    assert differs.any()
    assert not (differs & ~under).any()
    opaque = _canvas(found.map.objects[_id(session, t, "Square")], shape)
    inside = opaque[1:-1, 1:-1] & opaque[:-2, 1:-1] & opaque[2:, 1:-1]
    inside &= opaque[1:-1, :-2] & opaque[1:-1, 2:]
    assert differs[1:-1, 1:-1][inside].all()
    plain = footprint.reported_frame(session_of("Crossed", SCENES, **CORE), t)
    assert not plain.overlay
    np.testing.assert_array_equal(plain.core_pixels, plain.pixels)


def test_the_core_s_own_map_shows_what_the_overlay_covers(session_of):
    """Under an opaque label fixed in the frame, the map gives the pixels to
    the label; the core's own map, of the core's frame alone from the same
    draw, gives them to the surface, whose colour the core's frame holds
    there. A frame with no overlay has one map.
    """
    session = session_of("Labelled", SCENES, **CORE)
    t = Fraction(0)
    surface, opaque = _id(session, t, "Surface"), _id(session, t, "Square")
    found = footprint.reported_frame(session, t)
    shape = found.pixels.shape[:2]
    # Under the label, and beside it on the same face of the surface.
    under, beside = (118, 189), (118, 203)
    assert not _canvas(found.map.objects[surface], shape)[under]
    on_core = _canvas(found.core_map.objects[surface], shape)
    assert on_core[under]
    assert on_core[beside]
    label = found.core_map.objects.get(opaque)
    assert label is None or label.empty
    assert _near(found.pixels, YELLOW)[under]
    assert not _near(found.core_pixels, YELLOW)[under]
    assert _near(found.core_pixels, found.core_pixels[beside][:3])[under]
    plain = footprint.reported_frame(session_of("Crossed", SCENES, **CORE), t)
    assert plain.core_map is plain.map


def test_a_whole_capture_of_a_camera_drawn_from_its_captures_is_reported(
    session_of,
):
    session = session_of("PatchedSolids", CAMERA_SCENES, **CORE)
    t = Fraction(1, 5)
    found = footprint.reported_frame(session, t)
    assert found.provenance["live_whole"] is True
    # Each capture hands the camera's stream a delta: every one is kept, in
    # order, the last the frame's.
    seqs = [delta.seq for delta in found.deltas]
    assert len(seqs) == found.provenance["deltas"]
    assert len(seqs) > 1
    assert seqs == list(range(seqs[0], seqs[0] + len(seqs)))
    assert found.deltas[-1] is found.delta
    # Described from the camera's own capture, a surface's faces are drawn
    # one by one: each face is a drawable.
    (surface,) = [n for n in session.state_at(t).nodes if n.type == "Surface"]
    drawn = [
        name
        for name in (surface.id, *surface.children)
        if name in found.map.objects and found.map.objects[name].mask.any()
    ]
    assert drawn, sorted(found.map.objects)


def test_a_partial_capture_is_refused_by_name(session_of, monkeypatch):
    """Planted: the live painter never records a capture as whole, as when
    a capture is drawn over an earlier picture. No record reaches a layered
    capture: a frame drawn from the record writes the camera's array only by
    its own resets and captures, and a camera's code writing it as it
    captures sends the scene to its own draw or refuses it.
    """
    from arachne.frame_ir.core_painter import CorePainter

    monkeypatch.setattr(
        CorePainter,
        "whole",
        property(lambda self: not self.live, lambda self, value: None),
    )
    session = session_of("PatchedSolids", CAMERA_SCENES, **CORE)
    with pytest.raises(footprint.ReportUnavailable) as refused:
        footprint.reported_frame(session, Fraction(1, 5))
    assert refused.value.reason == "partial_capture"
    # What the refused draw handed the core is kept: the stream replayed
    # from every draw's deltas has no gap.
    handed = refused.value.deltas
    assert handed
    with pytest.raises(footprint.ReportUnavailable) as following:
        footprint.reported_frame(session, Fraction(4, 15))
    assert following.value.deltas[0].seq == handed[-1].seq + 1
    maps = footprint.ReportedMaps(session, session)
    assert maps.map("candidate", 3, None) is None
    assert maps.refused[("candidate", 3)] == "partial_capture"
    assert maps.frames["candidate"].frame(3).shape == (270, 480, 4)


def test_frames_without_a_report_of_their_own_are_refused_by_name(session_of):
    cairo = session_of("Sliding", SCENES, **FRAME)
    with pytest.raises(footprint.ReportUnavailable) as refused:
        footprint.reported_frame(cairo, Fraction(0))
    assert refused.value.reason == "not_core"
    with pytest.raises(footprint.ReportUnavailable):
        footprint.ReportedMaps(cairo, cairo)
    zoomed = session_of("Zoomed", FOOTPRINT_SCENES, draw_path="core")
    with pytest.raises(footprint.ReportUnavailable) as refused:
        footprint.reported_frame(zoomed, Fraction(0))
    assert refused.value.reason == "multi_camera"
    # A restored instant is drawn by a painter made for it alone.
    updated = session_of("UpdatedDot", FOOTPRINT_SCENES, **CORE)
    (play,) = updated.record.plays
    t = play.start + play.duration * Fraction(3, 7)
    assert updated.state_at(t).answer == "restored"
    with pytest.raises(footprint.ReportUnavailable) as refused:
        footprint.reported_frame(updated, t)
    assert refused.value.reason == "no_report"


def test_a_surface_s_faces_are_parts_when_asked(session_of):
    session = session_of("Labelled", SCENES, **CORE)
    t = Fraction(0)
    surface = _id(session, t, "Surface")
    plain = footprint.reported_frame(session, t).map
    assert not [name for name, part in plain.objects.items() if part.parent]
    found = footprint.reported_frame(session, t, parts=True)
    faces = {
        name: part
        for name, part in found.map.objects.items()
        if name.startswith(f"{surface}/")
    }
    assert len(faces) == 16
    assert all(part.parent == surface for part in faces.values())
    assert found.map.objects[surface].parent is None
    shape = found.pixels.shape[:2]
    union = np.zeros(shape, dtype=bool)
    for part in faces.values():
        union |= _canvas(part, shape)
    assert np.array_equal(union, _canvas(found.map.objects[surface], shape))


@pytest.mark.parametrize(
    ("scene", "path"),
    [("MovingSurface", FOOTPRINT_SCENES), ("Orbited", SCENES)],
)
def test_the_changed_set_is_the_same_on_both_paths(session_of, scene, path):
    """Asked of a session the core draws, the changed set is the one a
    session of the same scene on Cairo gives, pair for pair.
    """
    cairo = session_of(scene, path, frame_rate=15)
    core = session_of(scene, path, frame_rate=15, draw_path="core")
    frames = footprint.SessionFrames(cairo)
    first = footprint.reported_frame(core, frames.instant(0))
    assert first.provenance["painter"] == "core"
    with pytest.raises(footprint.ReplayUnsupported, match="core"):
        footprint.SessionFrames(core)
    found = []
    for i in range(1, len(frames)):
        a, b = frames.instant(i - 1), frames.instant(i)
        on_cairo = footprint.changed_between(cairo, a, b)
        assert footprint.changed_between(core, a, b) == on_cairo
        found.append(on_cairo)
    assert any(pair.ids for pair in found)
    if scene == "Orbited":
        assert any(pair.camera for pair in found)


def test_a_drawable_with_a_piece_outside_the_frame_is_not_whole(session_of):
    """A rectangle's piece inside the frame is clear of its edges and hidden
    nowhere; its other piece lies outside: its picture is not known whole.
    """
    session = session_of("Stray", SCENES, **CORE)
    t = Fraction(0)
    found = footprint.reported_frame(session, t).map
    stray = found.objects[_id(session, t, "Rectangle")]
    assert stray.mask.any()
    assert stray.whole is False
    assert found.objects[_id(session, t, "Square")].whole is True
    # A cloud's box of what it paints is of its points on the frame only.
    clouded = session_of("StrayCloud", SCENES, **CORE)
    cloud = footprint.reported_frame(clouded, t).map.objects[
        _id(clouded, t, "PMobject")
    ]
    assert cloud.mask.any()
    assert cloud.whole is False


def test_a_surface_hidden_in_part_by_another_object_is_not_whole(session_of):
    """A sphere's back faces hidden by its own front faces leave it whole;
    its bottom cap hidden by a plane below its centre, though its top shows
    at every pixel it covers, it is not.
    """
    t = Fraction(0)
    alone = session_of("Globe", SCENES, **CORE)
    sphere = _id(alone, t, "Sphere")
    assert footprint.reported_frame(alone, t).map.objects[sphere].whole is True
    cut = session_of("GlobeCut", SCENES, **CORE)
    found = footprint.reported_frame(cut, t).map.objects[_id(cut, t, "Sphere")]
    assert found.mask.any()
    assert found.whole is False


def test_a_changed_set_draws_nothing(session_of):
    """Asked for frames no longer kept, the changed set reconciles its ids
    with the maps already reported and draws no frame again.
    """
    from arachne.frame_ir.core_painter import CorePainter

    session = session_of("Sliding", SCENES, **CORE)
    maps = footprint.ReportedMaps(session, session)
    for frame in range(footprint.ReportedMaps.keep + 2):
        assert maps.map("candidate", frame, None) is not None
    drawn = CorePainter.drawn_total
    maps.changed(0, 1)
    assert CorePainter.drawn_total == drawn


def test_a_named_error_raised_mid_draw_stays_an_error(session_of, monkeypatch):
    """Raised after the draw handed the core a delta, a named error is not
    taken for a refusal before drawing, whose frame would lose that delta.
    """
    from arachne.frame_ir.core_painter import CorePainter
    from arachne.lint.raised import RaisedFinding

    session = session_of("Sliding", SCENES, **CORE)
    draw = CorePainter.draw

    def interrupted(self, delta, **given):
        draw(self, delta, **given)
        raise RaisedFinding("annotation.anchor_unknown", "raised mid-draw")

    monkeypatch.setattr(CorePainter, "draw", interrupted)
    with pytest.raises(RaisedFinding):
        footprint.reported_frame(session, Fraction(0))


def test_a_single_session_s_map_names_slots_as_its_deltas_do(session_of):
    session = session_of("Sliding", SCENES, **CORE)
    table: dict[int, str] = {}
    for k in (0, 4, 9):
        found = footprint.reported_frame(session, Fraction(k, 15))
        table.update((slot, name) for slot, name, _ in found.delta.objects)
        assert set(found.map.objects) <= set(table.values())
        (only,) = found.deltas
        assert only is found.delta
        assert found.provenance["table_ids_agree"] is True


def test_a_camera_drawing_a_surface_face_by_face_shows_no_flicker(session_of):
    """Drawn from the camera's own captures, the rotating surface's faces are
    the maps' drawables where the record names the surface: compared with
    itself, nothing is flicker.
    """
    session = session_of(
        "PatchedSolids",
        CAMERA_SCENES,
        pixel_width=192,
        pixel_height=108,
        frame_rate=15,
        draw_path="core",
    )
    maps = footprint.ReportedMaps(session, session)
    frames = maps.frames["candidate"]
    verdict = compare(
        frames,
        frames,
        mode="same",
        maps=maps,
        changed=maps.changed,
        plays=maps.plays,
        fps=maps.fps,
        seed=0,
        key="live",
    )
    assert not maps.refused
    assert verdict.counts["flicker_unjudged"] < len(verdict.sampled)
    assert "gate.flicker" not in {f.code for f in verdict.findings}


def test_a_scene_whose_code_refuses_drawing_is_refused_by_name(session_of):
    session = session_of("Refused", SCENES, **CORE)
    with pytest.raises(footprint.ReportUnavailable) as refused:
        footprint.reported_frame(session, Fraction(0))
    assert refused.value.reason == "record_refused"
    with pytest.raises(footprint.ReportUnavailable) as refused:
        footprint.ReportedMaps(session, session)
    assert refused.value.reason == "record_refused"


def test_a_quality_of_another_size_is_refused_and_leaves_the_session_as_it_was(
    session_of,
):
    session = session_of("Sliding", SCENES, **CORE)
    camera = session.scene.renderer.camera
    with pytest.raises(footprint.ReportUnavailable) as refused:
        footprint.reported_frame(session, Fraction(0), "low_quality")
    assert refused.value.reason == "quality"
    assert (camera.pixel_height, camera.pixel_width) == (270, 480)
    with pytest.raises(footprint.ReportUnavailable):
        footprint.ReportedMaps(session, session, "low_quality")
    found = footprint.reported_frame(session, Fraction(0))
    assert found.provenance["painter"] == "core"
    assert found.pixels.shape == (270, 480, 4)


def test_replay_names_the_path_a_session_draws_on(session_of):
    """Asked for ``auto``, a 3D scene draws on the core: refused by that
    name.
    """
    session = session_of("Sliding", SCENES, **FRAME, draw_path="auto")
    with pytest.raises(footprint.ReplayUnsupported, match="'core'"):
        footprint.SessionFrames(session)
