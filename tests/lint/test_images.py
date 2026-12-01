"""The image section of the lint: a framed image held to the layout checks,
and its credit held on screen.

A framed image (a group whose ``framed_image`` is True) opens into an
opaque panel (its plate's box, else its image's) and its caption and credit
as the texts they are, all of one top level, so its members never pair. The
panel takes part in contact, the frame's edge and paint order over text:
an image painted over a text covers it, a text painted over the image is a
label and passes. ``image.credit`` fails a credit too small to read,
invisible, removed, no longer under its image or cut by the view, and a
retrieved image (one with a sidecar) shown outside a frame;
``image.upscaled`` an image shown past 1.5 times its own pixels. Each in the
closing sweep and the hold watch, as the reference checks on Manim CE ask
them for the same scenes.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from arachne.lint import lint
from arachne.lint.codes import CODES
from arachne.lint.parts import Parts
from arachne.lint.rules._units import measured_units

from . import image_scenes
from .conftest import line_of
from .image_scenes import photo as photo_array

SCENES = Path(image_scenes.__file__)
IMAGE = ("image.credit", "image.upscaled")


@pytest.fixture
def run(session_of):
    """Lint an image scene: its sweep, and the rules it armed."""

    def lint_scene(name, **kwargs):
        session = session_of(name, SCENES, frame_rate=15)
        return lint(session, rules="armed", **kwargs)

    return lint_scene


def _final(session_of, name) -> Parts:
    session = session_of(name, SCENES, frame_rate=15)
    seen: list[Parts] = []

    def keep(context):
        seen.extend(context.parts)
        return ()

    lint(session, rules=(keep,), at=[session.record.duration])
    (last,) = seen
    return last


def _codes(result, held=None):
    return [f.code for f in result.findings if held is None or f.held is held]


def _images(result, held=None):
    return [
        f
        for f in result.findings
        if f.code in IMAGE and (held is None or f.held is held)
    ]


# -- the codes ------------------------------------------------------------------------


def test_the_image_codes():
    credit, upscaled = CODES["image.credit"], CODES["image.upscaled"]
    assert (credit.severity, credit.cls) == ("error", "Clearance")
    assert (upscaled.severity, upscaled.cls) == ("error", "Clearance")
    assert {"aspect", "clock_margin"} <= set(credit.detail)
    assert {"ratio", "clock_margin"} <= set(upscaled.detail)


# -- the parts a framed image opens into ----------------------------------------------


def test_a_framed_image_opens_into_a_panel_and_its_texts_of_one_top_level(session_of):
    parts = _final(session_of, "FramedWithCaption")
    units = measured_units(parts)
    [panel] = [u for u in units if u.unit.framed is not None]
    texts = [u for u in units if u.text]
    assert panel.region
    assert not panel.text
    assert panel.unit.type == "Framed"
    assert panel.unit.scene_line == line_of("framed", SCENES)
    assert sorted(u.said for u in texts) == [
        "A portrait, about 1840",
        image_scenes.CREDIT,
    ]
    assert {u.root for u in units} == {panel.root}
    # The panel is the plate's box (the outer box), drawn under the image.
    plate = next(p for p in parts.parts if p.type == "RoundedRectangle")
    assert panel.outer == pytest.approx(plate.screen_box)
    assert {leaf.draw for leaf in panel.leaves} == {"path", "image"}


def test_without_a_plate_the_panel_is_the_image_box(session_of):
    parts = _final(session_of, "FramedWithoutPlate")
    [panel] = [u for u in measured_units(parts) if u.unit.framed is not None]
    image = next(p for p in parts.parts if p.kind == "image")
    assert [leaf.draw for leaf in panel.leaves] == ["image"]
    assert panel.outer == pytest.approx(image.screen_box)


def test_a_framed_image_inside_a_group_still_opens(session_of):
    units = measured_units(_final(session_of, "FramedInAGroup"))
    assert any(u.unit.framed is not None for u in units)
    assert image_scenes.CREDIT in [u.said for u in units if u.text]


def test_a_framed_image_with_its_caption_on_its_own_passes(run):
    # Its caption and credit never pair, with each other or with the panel.
    assert run("FramedWithCaption").findings == ()


# -- the closing sweep: layout ----------------------------------------------------------


def test_a_framed_image_cut_by_the_frame_s_edge_fails(run):
    result = run("FramedAtTheTopEdge")
    [edge] = [f for f in result.findings if f.code == "clip.frame_edge"]
    assert edge.detail["edge"] == "top"
    assert [o.kind for o in edge.objects] == ["Framed"]


def test_a_framed_image_parked_off_the_frame_is_excused_by_a_bare_exemption(run):
    assert "clip.frame_edge" not in _codes(run("FramedAtTheTopEdgeExempted"))


def test_a_framed_image_painted_over_a_text_covers_it(run):
    [found] = run("FramedOverText").findings
    assert (found.code, found.severity) == ("occlusion.glyph", "error")
    assert found.objects[0].label_or_text == "underneath"
    assert found.objects[1].kind == "Framed"


def test_a_label_painted_over_the_image_passes(run):
    assert run("LabelOverTheImage").findings == ()


def test_the_panel_paints_where_its_plate_and_image_paint(run):
    # Over the image by z_index and under the credit: visibly over the
    # picture, so it passes; under the image, it is covered.
    assert run("LabelOverTheImageUnderTheCredit").findings == ()
    assert _codes(run("LabelUnderTheImage")) == ["occlusion.glyph"]


def test_text_on_the_credit_fails_as_any_two_texts_do(run):
    [found] = run("TextOnTheCredit").findings
    assert found.code == "overlap.text"
    assert {o.label_or_text for o in found.objects} == {
        image_scenes.CREDIT,
        "on the credit",
    }


def test_a_framed_image_touching_a_shape_fails(run):
    [found] = run("FramedTouchingASquare").findings
    assert found.code == "contact.held"
    assert {o.kind for o in found.objects} == {"Framed", "Square"}


def test_a_shape_clear_of_it_passes(run):
    assert run("FramedClearOfASquare").findings == ()


# -- the closing sweep: image.credit and image.upscaled -----------------------------------


def test_a_credit_scaled_under_the_floor_fails(run):
    [found] = _images(run("CreditTooSmall"))
    assert (found.code, found.detail["aspect"]) == ("image.credit", "small")
    assert found.detail["height_px"] < 14
    assert "14 px" in found.message
    assert [o.kind for o in found.objects] == ["Framed"]


def test_a_credit_at_the_house_size_passes_the_floor(run):
    assert _images(run("CreditAtTheHouseSize")) == []


def test_a_credit_faded_out_while_the_image_stays_fails(run):
    [found] = _images(run("CreditInvisible"))
    assert found.detail["aspect"] == "invisible"
    assert "invisible" in found.message


def test_a_credit_taken_out_of_its_frame_fails(run):
    [found] = _images(run("CreditTakenOutOfItsFrame"))
    assert found.detail["aspect"] == "removed"
    assert "removed" in found.message


def test_a_credit_removed_from_the_scene_leaves_a_retrieved_image_uncredited(run):
    assert _codes(run("CreditRemovedFromTheScene")) == ["image.credit"]


@pytest.mark.parametrize(
    "name", ["CreditMovedDown", "CreditMovedAside", "CreditMovedUp"]
)
def test_a_credit_moved_away_from_its_image_fails(run, name):
    [found] = _images(run(name))
    assert found.detail["aspect"] == "detached"
    assert "under its image" in found.message


def test_a_credit_moved_into_the_image_s_bottom_band_is_detached(run):
    [found] = _images(run("CreditInTheImageBottomBand"))
    assert found.detail["aspect"] == "detached"
    assert "over the picture" in found.message


def test_a_retrieved_image_outside_a_frame_fails(run):
    [found] = _images(run("BareImageWithASidecar"))
    assert (found.code, found.detail["aspect"]) == ("image.credit", "bare")
    assert "FramedImage" in found.message
    assert [o.kind for o in found.objects] == ["ImageMobject"]


def test_an_image_with_its_sidecar_file_beside_it_is_retrieved(
    run, tmp_path, monkeypatch
):
    path = tmp_path / "photo.png"
    Image.fromarray(image_scenes.photo(300, 200)).save(path)
    Path(f"{path}.json").write_text(json.dumps({"credit_line": image_scenes.CREDIT}))
    monkeypatch.setenv("IMAGE_SCENES_DIR", str(tmp_path))
    [found] = _images(run("BareImageWithASidecarFile"))
    assert found.detail["aspect"] == "bare"
    assert "photo.png" in found.message


def test_an_image_with_no_sidecar_stays_unmeasured(run):
    assert run("BareImageWithoutASidecar").findings == ()


def test_the_credit_cannot_be_exempted(run):
    assert _codes(run("CreditTooSmallExempted")) == ["image.credit"]
    # Nor by the caller's exemptions: no selector silences a credit.
    result = run("CreditTooSmall", exempt=["name:f"])
    assert _codes(result) == ["image.credit"]


def test_an_image_off_screen_asks_nothing_of_its_credit(run):
    assert _images(run("FramedOffScreen")) == []


@pytest.mark.parametrize(
    ("name", "fails"), [("Upscaled", True), ("NotQuiteUpscaled", False)]
)
def test_an_image_upscaled_past_the_limit_fails(run, name, fails):
    found = _images(run(name))
    assert [f.code for f in found] == (["image.upscaled"] if fails else [])
    if fails:
        assert found[0].detail["ratio"] == pytest.approx(1.6, abs=0.01)


def test_upscale_reads_the_pixels_kept_after_the_crop(run):
    assert [f.code for f in _images(run("UpscaledAfterTheCrop"))] == ["image.upscaled"]


def test_in_3d_only_the_fixed_in_frame_layer_is_asked(run):
    loose = run("LooseIn3D")
    assert _images(loose) == []
    assert "clip.frame_edge" not in _codes(loose)
    fixed = run("FixedIn3D")
    [found] = _images(fixed)
    assert found.code == "image.credit"
    assert found.objects[0].source_line == line_of("fixed", SCENES)


# -- the hold watch -------------------------------------------------------------------


def test_hold_a_shrunk_credit_then_restored_is_caught(run):
    result = run("HoldCreditShrunk")
    [held] = _images(result, held=True)
    assert (held.code, held.detail["aspect"]) == ("image.credit", "small")
    assert _codes(result, held=False) == []


def test_hold_a_credit_faded_out_while_the_image_stays_is_caught(run):
    result = run("HoldCreditFaded")
    [held] = _images(result, held=True)
    assert held.code == "image.credit"
    # Faded out, the credit is taken from the scene, which leaves the
    # framed image's other members on their own: its picture is shown bare,
    # from the fade's end, whatever instant the clock reaches it at.
    assert held.detail["aspect"] == "bare"
    assert held.t_start >= 2


def test_hold_a_credit_moved_away_and_back_is_caught(run):
    result = run("HoldCreditMovedAndBack")
    [held] = _images(result, held=True)
    assert "under its image" in held.message
    assert _codes(result, held=False) == []


def test_hold_a_retrieved_image_shown_bare_is_caught(run):
    [held] = _images(run("HoldBareImageShown"), held=True)
    assert held.detail["aspect"] == "bare"


def test_hold_an_upscaled_image_is_caught(run):
    assert [f.code for f in _images(run("HoldUpscaled"), held=True)] == [
        "image.upscaled"
    ]


def test_hold_a_framed_image_half_off_the_frame_is_caught(run):
    held = [f for f in run("HoldHalfOffTheFrame").findings if f.held]
    assert [f.code for f in held] == ["clip.frame_edge"]
    assert held[0].objects[0].kind == "Framed"


def test_hold_a_framed_image_shown_and_faded_out_whole_is_clean(run):
    assert run("HoldFadedOutWhole").findings == ()


def test_hold_a_pan_that_crops_a_framed_image_is_caught(run):
    result = run("HoldPanCrops")
    assert "clip.frame_edge" in _codes(result, held=True)
    assert _codes(result, held=False) == []


def test_hold_a_push_in_that_crops_the_credit_out_of_view_is_caught(run):
    result = run("PushInCropsTheCredit")
    [held] = [f for f in result.findings if f.held]
    assert (held.code, held.detail["aspect"]) == ("image.credit", "cropped")
    assert "left the camera's view" in held.message
    assert _codes(result, held=False) == []


def test_hold_a_shallow_push_in_that_keeps_the_credit_is_silent(run):
    assert run("ShallowPushIn").findings == ()


def test_a_credit_cut_by_the_home_frame_is_caught_through_an_exemption(run):
    result = run("CreditCutAtHome")
    for held in (True, False):
        found = [f for f in result.findings if f.held is held]
        assert [f.code for f in found] == ["image.credit"], held
        assert found[0].detail["aspect"] == "cropped"
        assert "frame" in found[0].message


def test_a_framed_image_faded_out_whole_is_silent(run):
    assert run("FadedOutWholeIsSilent").findings == ()


# -- where a framed image's panel is, and what reads it ------------------------------


def test_the_panel_is_its_plate_while_the_plate_shows(run):
    assert "clip.frame_edge" not in _codes(run("ImageOverhangsItsPlate"))


def test_in_3d_the_panel_s_own_source_decides_whether_it_is_asked(run):
    assert _images(run("OnlyTheImageFixedIn3D")) == []


def test_an_unplated_panel_is_the_box_of_all_four_corners(run):
    assert "clip.frame_edge" in _codes(run("UnplatedTurnedPastTheTop"))


def test_the_credit_is_held_to_the_image_s_layout_even_transparent(run):
    assert _images(run("ImageHiddenItsCreditUnder")) == []


def test_the_credit_is_read_from_the_framed_image_s_own_member(run):
    assert _images(run("ACopyOfTheCreditUnderneath")) == []


def test_a_zoomed_display_is_no_picture(run):
    assert _images(run("ZoomedDisplayWithProvenance")) == []
    assert run("ZoomedDisplayAsAFramedImage").findings == ()


def test_a_static_raster_alone_gives_its_pixel_size():
    from arachne import ImageMobject
    from arachne.lint.framed import raster_size

    class Refuses:
        @property
        def pixel_array(self):
            raise RuntimeError("no frame on display")

    assert raster_size(Refuses()) is None
    assert raster_size(ImageMobject(photo_array(30, 20))) == (30, 20)


def test_hold_an_upscale_held_while_carried_in_is_excused_with_its_frame(run):
    assert _images(run("HoldUpscaledArrivingExempted")) == []


def test_pixels_are_counted_on_the_frame_s_1080_rows_in_portrait(session_of):
    session = session_of(
        "CreditSmallInPortrait",
        SCENES,
        frame_rate=15,
        pixel_width=54,
        pixel_height=96,
        frame_width=4.5,
        frame_height=8.0,
    )
    [found] = [f for f in lint(session, rules="armed").findings if f.code in IMAGE]
    assert found.detail["aspect"] == "small"
    assert found.detail["height_px"] == pytest.approx(12.15, abs=0.2)


# -- one geometry for the panel, and paint that shows --------------------------------


def test_a_turned_unplated_panel_covers_text_inside_its_corners(run):
    assert "occlusion.glyph" in _codes(run("UnplatedTurnedOverText"))


def test_hold_an_image_slid_inside_its_plate_does_not_leave(run):
    assert "clip.frame_edge" not in _codes(run("HoldImageSlidOverItsPlate"))


def test_a_plate_collapsed_to_a_point_does_not_show(run):
    assert "clip.frame_edge" in _codes(run("PlateCollapsedImageCrossing"))


def test_a_credit_collapsed_to_a_point_is_invisible(run):
    found = _images(run("CreditCollapsed"))
    assert [f.detail["aspect"] for f in found] == ["invisible"]
