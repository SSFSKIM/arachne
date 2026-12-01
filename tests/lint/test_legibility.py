"""Text over images: ``image.legibility``, and a bare image in the sweep.

A text drawn over a picture reads when each of its glyphs at least
8 px tall (at 1080 rows) stands 3:1 or more, by WCAG's contrast, against
what is laid behind it there: the picture's pixels under the glyph, over
the scene's background where the picture is not opaque, and every fill
drawn between them (the text's own background rectangle among them). The
median per glyph decides; any glyph under the floor fails the text, as a
warning. A text whose halo masks reads as backed. A zoomed display, and
anything outside a ThreeDCamera's fixed layer, is not asked.

A bare image (one no framed image holds) takes part in the sweep only when
painted over a text, where it covers it (``occlusion.glyph``); it touches,
leaves the frame and sits beside things unasked.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from arachne.lint import lint
from arachne.lint.codes import CODES

from . import legibility_scenes

SCENES = Path(legibility_scenes.__file__)


@pytest.fixture
def run(session_of):
    def lint_scene(name, **kwargs):
        session = session_of(name, SCENES, frame_rate=15)
        return lint(session, rules="armed", **kwargs)

    return lint_scene


def _legibility(result, *, held=None):
    return [
        f
        for f in result.findings
        if f.code == "image.legibility" and (held is None or f.held == held)
    ]


def _codes(result):
    return sorted({f.code for f in result.findings})


def test_the_code_is_a_warning():
    entry = CODES["image.legibility"]
    assert (entry.severity, entry.cls) == ("warning", "Clearance")
    assert entry.detail == ("contrast", "height_px", "clock_margin")


def test_white_text_on_a_white_picture_fails(run):
    [found] = _legibility(run("WhiteOnWhite"))
    assert found.detail["contrast"] == pytest.approx(1.0, abs=0.01)
    assert found.detail["height_px"] >= 8
    assert [o.kind for o in found.objects] == ["Text", "ImageMobject"]
    assert "Read me" in found.message


def test_white_text_on_a_black_picture_passes(run):
    assert run("WhiteOnBlack").findings == ()


def test_the_floor_is_three_to_one(run):
    [found] = _legibility(run("WhiteOnLightGrey"))
    assert 2.0 < found.detail["contrast"] < 3.0
    assert run("WhiteOnMidGrey").findings == ()


def test_dark_text_on_a_light_picture_passes(run):
    assert run("BlackOnWhite").findings == ()


def test_glyphs_under_eight_pixels_are_not_asked(run):
    assert run("TinyWhiteOnWhite").findings == ()


def test_each_glyph_reads_its_own_pixels(run):
    [found] = _legibility(run("AcrossTheHalves"))
    assert found.objects[0].label_or_text == "Left"


def test_a_turned_stretched_picture_is_read_where_it_shows_each_pixel(run):
    [found] = _legibility(run("TurnedAndStretched"))
    assert found.objects[0].label_or_text == "Right"
    assert run("TurnedAndStretchedClear").findings == ()


def test_a_backing_drawn_between_reads_as_laid_behind(run):
    assert run("BackedByItsRectangle").findings == ()
    assert run("BackedByAPanelBetween").findings == ()


def test_a_fill_away_from_the_text_backs_nothing(run):
    assert _codes(run("APanelBeside")) == ["image.legibility"]


def test_a_halo_reads_as_backed(run):
    assert run("Haloed").findings == ()


def test_a_faded_picture_is_laid_over_the_background(run):
    [found] = _legibility(run("BlackOnFadedWhite"))
    assert 2.0 < found.detail["contrast"] < 3.0


def test_a_framed_picture_is_read_too(run):
    [found] = _legibility(run("WhiteOnAFramedPicture"))
    assert found.objects[1].kind == "Group"


def test_a_bare_exemption_naming_the_text_silences_it(run):
    assert _legibility(run("ExemptedWhiteOnWhite")) == []


def test_in_3d_only_the_fixed_layer_is_asked(run):
    assert run("WhiteOnWhiteIn3D").findings == ()
    assert _codes(run("WhiteOnWhiteFixedIn3D")) == ["image.legibility"]


def test_a_zoomed_display_is_not_asked(run):
    assert _legibility(run("OverAZoomedDisplay")) == []


def test_a_picture_whose_pixels_cannot_be_read_is_not_measured():
    from arachne.lint.framed import pixels_of

    class Refuses:
        @property
        def pixel_array(self):
            raise RuntimeError("no frame on display")

    class Drawn:
        pixel_array = np.zeros((2, 3, 4), dtype=np.uint8)

    assert pixels_of(Refuses()) is None
    assert pixels_of(object()) is None
    assert pixels_of(Drawn()).shape == (2, 3, 4)


# -- a bare image in the sweep -------------------------------------------------------


def test_a_bare_image_painted_over_a_text_covers_it(run):
    [found] = run("BareImageOverText").findings
    assert found.code == "occlusion.glyph"
    assert [o.kind for o in found.objects] == ["Text", "ImageMobject"]


def test_a_bare_image_s_cover_is_a_warning_and_says_all_it_says(run):
    [found] = run("BareImageOverText").findings
    assert (found.code, found.severity) == ("occlusion.glyph", "warning")
    assert set(found.detail) == {"covered"}
    assert found.detail["covered"] > 0
    assert found.message.startswith("text 'underneath' is drawn under ImageMobject")


def test_a_bare_image_held_over_a_text_is_a_held_warning(run):
    found = [f for f in run("HoldBareImageParkedOverALabel").findings if f.held]
    assert [(f.code, f.severity) for f in found] == [("occlusion.glyph", "warning")]
    [held] = found
    assert held.t_end - held.t_start >= 1
    assert [o.kind for o in held.objects] == ["Text", "ImageMobject"]
    assert "covered" in held.detail
    assert held.message.startswith("on screen ")
    assert "text 'underneath' is drawn under ImageMobject" in held.message


def test_a_retrieved_image_s_cover_stays_an_error(run):
    [found] = [
        f
        for f in run("RetrievedBareImageOverText").findings
        if f.code == "occlusion.glyph"
    ]
    assert found.severity == "error"


def test_a_shape_s_cover_stays_an_error(run):
    [found] = run("FilledSquareOverText").findings
    assert (found.code, found.severity) == ("occlusion.glyph", "error")


def test_a_bare_image_covers_a_text_only_where_its_pixels_paint(run):
    assert run("BareImageClearOverText").findings == ()
    assert [f.code for f in run("BareImageOpaqueOverText").findings] == [
        "occlusion.glyph"
    ]


def test_a_bare_image_is_asked_nothing_else(run):
    assert run("BareImageTouchingASquare").findings == ()
    assert run("BareImageOffTheEdge").findings == ()
    assert run("TextBesideABareImage").findings == ()


def test_a_label_grouped_with_its_picture_is_still_read(run):
    assert _codes(run("BareImageGroupedWithItsLabel")) == ["image.legibility"]


# -- the hold watch -----------------------------------------------------------------


def test_hold_a_label_left_over_a_white_picture_is_caught(run):
    [held] = _legibility(run("HoldWhiteOverWhite"), held=True)
    assert held.t_end - held.t_start >= 1


def test_hold_a_label_passing_over_is_not(run):
    assert _legibility(run("HoldWhitePassingOverWhite"), held=True) == []


def test_hold_a_bare_image_is_no_shape_that_leaves_or_strands_a_label(run):
    assert run("HoldBareImageSlidesHalfOff").findings == ()
    assert run("HoldLabelBesideABareImageThatLeaves").findings == ()


# -- what lies behind a glyph, read in paint order ----------------------------------


def test_a_clear_picture_shows_the_picture_under_it(run):
    [found] = _legibility(run("WhiteUnderAClearPicture"))
    # The clear picture is 1/255 opaque black: all but white behind.
    assert found.detail["contrast"] == pytest.approx(1.0, abs=0.02)
    assert run("BlackUnderAClearPicture").findings == ()


def test_a_translucent_picture_is_laid_over_the_fill_under_it(run):
    assert run("BlackOnATranslucentPictureOverWhite").findings == ()


def test_a_picture_is_read_only_where_its_corners_hold_a_glyph(run):
    [found] = _legibility(run("WhiteBesideATurnedPicture"))
    assert found.detail["contrast"] == pytest.approx(1.0, abs=0.01)


def test_a_halo_is_read_in_its_own_colour(run):
    assert run("Haloed").findings == ()
    assert _codes(run("WhiteHaloOnWhite")) == ["image.legibility"]


def test_a_gradient_between_is_not_read(run):
    assert run("WhiteOverAGradientOnWhite").findings == ()


def test_hold_reads_each_frame_s_own_pixels(run):
    [held] = _legibility(run("HoldWhiteOnWhiteRecolouredBlack"), held=True)
    assert held.t_end - held.t_start >= 1
    assert _legibility(run("HoldWhiteOnBlackRecolouredWhite"), held=True) == []


# -- a bare image covers only where it paints over a glyph's ink ---------------------


def test_a_speck_in_a_letter_s_counter_covers_nothing(run):
    assert run("SpeckInTheCounterOfAnO").findings == ()


def test_a_turned_bare_image_covers_text_inside_its_corners(run):
    assert "occlusion.glyph" in _codes(run("TurnedBareImageOverText"))


def test_a_point_cloud_over_text_is_unmeasured_as_before(run, session_of):
    assert run("PointCloudOverText").findings == ()
    session = session_of("PointCloudOverText", SCENES, frame_rate=15)
    seen = []

    def keep(context):
        seen.extend(context.parts)
        return ()

    lint(session, rules=(keep,), at=[session.record.duration])
    clouds = [
        leaf for part in seen[0].parts for leaf in part.leaves if leaf.draw == "points"
    ]
    assert clouds
    assert all(leaf.unit is None for leaf in clouds)


# -- occlusion reads paint on paint ----------------------------------------------------


def test_a_speck_on_a_letter_s_fill_covers_it(run):
    assert [f.code for f in run("FilledIUnderASpeck").findings] == ["occlusion.glyph"]


def test_a_speck_inside_an_outlined_letter_covers_nothing(run):
    assert run("StrokedIUnderASpeck").findings == ()


def test_a_picture_is_mapped_through_its_four_corners(run):
    assert run("LabelBesideATrapezoid").findings == ()
    assert [f.code for f in run("LabelInsideATrapezoid").findings] == [
        "occlusion.glyph"
    ]


def test_a_gradient_that_paints_at_any_stop_is_not_read(run):
    assert run("WhiteOverAGradientClearAtFirst").findings == ()


def test_in_3d_a_projected_picture_is_not_asked_beside_a_fixed_one(run):
    assert _legibility(run("FixedLabelOverAProjectedPicture")) == []


def test_a_picture_over_an_outlined_letter_s_stroke_covers_it(run):
    assert [f.code for f in run("StrokedHUnderAStill").findings] == ["occlusion.glyph"]


def test_an_off_centre_trapezoid_covers_a_label_inside_it(run):
    assert [f.code for f in run("LabelInsideAnOffCentreTrapezoid").findings] == [
        "occlusion.glyph"
    ]


def test_an_off_centre_trapezoid_is_what_lies_behind_a_label(run):
    assert run("WhiteOverAnOffCentreBlackTrapezoid").findings == ()
