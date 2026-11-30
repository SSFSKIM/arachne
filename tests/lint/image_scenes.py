"""Scenes for the image section of the lint: a framed image, held to the
layout checks as an opaque panel with its caption and credit as texts, and
its credit held on screen; a retrieved image shown outside a frame; and
text over a picture, which must read against it, and a bare image, asked
only when painted over a text.

``Framed`` is the test's own framed image: a group that declares itself one
by the attribute contract the lint reads (``framed_image``, ``image``,
``caption``, ``credit``, ``plate``, ``sidecar``, ``margin``,
``built_image_height``, and ``image.path``), laid out as a framed image is:
the caption one margin under the image, the credit half a margin under the
caption (or the image), a plate one margin round them all. Each scene sweeps
at its end (:func:`~arachne.lint.bridge.sweep`); the hold scenes arm the
temporal rules first (:func:`~arachne.lint.bridge.arm`).
"""

from __future__ import annotations

import os

import numpy as np

from arachne import (
    BLACK,
    DOWN,
    LEFT,
    ORIGIN,
    PI,
    RIGHT,
    UP,
    WHITE,
    FadeIn,
    FadeOut,
    Group,
    ImageMobject,
    MovingCameraScene,
    Rectangle,
    RoundedRectangle,
    Scene,
    Square,
    Text,
    ThreeDScene,
    VGroup,
    ZoomedScene,
)
from arachne.lint.bridge import arm, sweep

CREDIT = "A. Painter / Example Archive"


def photo(width: int = 1200, height: int = 800) -> np.ndarray:
    """A two-tone picture of ``width`` by ``height`` pixels."""
    pixels = np.full((height, width, 3), 90, dtype=np.uint8)
    pixels[:, : width // 2, 2] = 200
    return pixels


def _line(words, size, colour, above, gap, left):
    """One line of light text, ``size`` points tall, ``gap`` under ``above``
    and flush with ``left``'s left edge.
    """
    line = Text(words, font_size=size).set_color(colour)
    line.next_to(above, DOWN, buff=gap)
    return line.align_to(left, LEFT)


class Framed(Group):
    """A framed image: plate, image, caption and credit, built at the origin."""

    def __init__(
        self,
        pixels=None,
        *,
        caption=None,
        credit=CREDIT,
        plate=True,
        margin=0.15,
        height=None,
        crop=None,
        path="photo.png",
    ):
        pixels = photo() if pixels is None else pixels
        if crop is not None:
            h, w = pixels.shape[:2]
            left, top, right, bottom = crop
            pixels = pixels[
                round(top * h) : round(bottom * h), round(left * w) : round(right * w)
            ]
        image = ImageMobject(np.ascontiguousarray(pixels))
        image.path = path
        image.height = 4.0 if height is None else height
        self.margin = margin
        self.built_image_height = float(image.height)
        self.sidecar = {
            "source_url": "https://example.org/picture",
            "author": "A. Painter",
            "license": "PD",
            "credit_line": credit,
            "retrieved_at": "2026-11-03T10:00:00Z",
            "pixel_size": [int(pixels.shape[1]), int(pixels.shape[0])],
        }
        image.sidecar = self.sidecar
        self.framed_image = True
        self.image = image
        above = image
        self.caption = None
        if caption:
            self.caption = _line(caption, 24, "#E8E8E8", image, margin, image)
            above = self.caption
        self.credit = _line(credit, 16, "#A0A4AA", above, margin / 2, image)
        content = Group(image, *([self.caption] if self.caption else []), self.credit)
        self.plate = None
        if plate:
            self.plate = RoundedRectangle(
                corner_radius=0.12,
                width=content.width + 2 * margin,
                height=content.height + 2 * margin,
                fill_color="#16181D",
                fill_opacity=1.0,
                stroke_width=0,
            ).move_to(content)
        members = [m for m in (self.plate, image, self.caption, self.credit) if m]
        super().__init__(*members)
        self.move_to(ORIGIN)


# -- the parts a framed image opens into ----------------------------------------


class FramedWithCaption(Scene):
    def construct(self):
        f = Framed(caption="A portrait, about 1840")  # @framed
        self.add(f)
        self.wait(0.25)
        sweep(text_gap=0.3)


class FramedWithoutPlate(Scene):
    def construct(self):
        f = Framed(plate=False)  # @unplated
        self.add(f)
        self.wait(0.25)
        sweep()


class FramedInAGroup(Scene):
    def construct(self):
        f = Framed(height=3.0)
        self.add(Group(f, Text("beside", font_size=30).to_edge(LEFT)))
        self.wait(0.25)
        sweep()


# -- the closing sweep: layout ----------------------------------------------------


class FramedAtTheTopEdge(Scene):
    exempted = False

    def construct(self):
        f = Framed(height=3.0).shift(UP * 2.6)
        self.add(f)
        self.wait(0.25)
        sweep(exempt=[f] if self.exempted else [])


class FramedAtTheTopEdgeExempted(FramedAtTheTopEdge):
    exempted = True


class FramedOverText(Scene):
    def construct(self):
        label = Text("underneath", font_size=36)
        f = Framed(height=3.0)
        self.add(label, f)
        self.wait(0.25)
        sweep()


class LabelOverTheImage(Scene):
    def construct(self):
        f = Framed(height=3.0)
        label = Text("the engine", font_size=30).move_to(f.image)
        self.add(f, label)
        self.wait(0.25)
        sweep()


class LabelOverTheImageUnderTheCredit(Scene):
    """A label over the image by z_index, the credit higher still."""

    under = False

    def construct(self):
        f = Framed(height=3.0)
        f.credit.set_z_index(2)
        label = Text("the engine", font_size=30).move_to(f.image)
        label.set_z_index(-1 if self.under else 1)
        self.add(f, label)
        self.wait(0.25)
        sweep()


class LabelUnderTheImage(LabelOverTheImageUnderTheCredit):
    under = True


class TextOnTheCredit(Scene):
    def construct(self):
        f = Framed(height=3.0)
        label = Text("on the credit", font_size=24).move_to(f.credit)
        self.add(f, label)
        self.wait(0.25)
        sweep()


class FramedTouchingASquare(Scene):
    def construct(self):
        f = Framed(height=3.0)
        square = Square(side_length=1.0, fill_opacity=1.0)
        square.move_to(f.plate.get_corner(UP + RIGHT))
        self.add(f, square)
        self.wait(0.25)
        sweep()


class FramedClearOfASquare(Scene):
    def construct(self):
        f = Framed(height=3.0).shift(LEFT * 2.5)
        square = Square(side_length=1.0, fill_opacity=1.0).shift(RIGHT * 5)
        self.add(f, square)
        self.wait(0.25)
        sweep()


# -- the closing sweep: image.credit and image.upscaled ----------------------------


class CreditTooSmall(Scene):
    exempted = False

    def construct(self):
        f = Framed().scale(0.5)
        self.add(f)
        self.wait(0.25)
        sweep(exempt=[f] if self.exempted else [])


class CreditTooSmallExempted(CreditTooSmall):
    exempted = True


class CreditAtTheHouseSize(Scene):
    def construct(self):
        self.add(Framed(height=2.0))
        self.wait(0.25)
        sweep()


class CreditInvisible(Scene):
    def construct(self):
        f = Framed()
        f.credit.set_opacity(0)
        self.add(f)
        self.wait(0.25)
        sweep()


class CreditTakenOutOfItsFrame(Scene):
    def construct(self):
        f = Framed()
        f.remove(f.credit)
        self.add(f)
        self.wait(0.25)
        sweep()


class CreditRemovedFromTheScene(Scene):
    def construct(self):
        f = Framed()
        self.add(f)
        self.remove(f.credit)
        self.wait(0.25)
        sweep()


class CreditMovedDown(Scene):
    move = DOWN * 1.5

    def construct(self):
        f = Framed(height=3.0)
        f.credit.shift(self.move)
        self.add(f)
        self.wait(0.25)
        sweep()


class CreditMovedAside(CreditMovedDown):
    move = RIGHT * 4


class CreditMovedUp(CreditMovedDown):
    move = UP * 1.0


class CreditInTheImageBottomBand(Scene):
    def construct(self):
        f = Framed(height=3.0)
        f.credit.shift(UP * (f.image.get_bottom()[1] + 0.25 - f.credit.get_top()[1]))
        self.add(f)
        self.wait(0.25)
        sweep()


class BareImageWithASidecar(Scene):
    def construct(self):
        image = ImageMobject(photo(300, 200))
        image.path = "loose.png"
        image.sidecar = {"credit_line": CREDIT, "pixel_size": [300, 200]}
        self.add(image)
        self.wait(0.25)
        sweep()


class BareImageWithASidecarFile(Scene):
    """An image loaded from a file with its sidecar beside it, in the
    directory ``IMAGE_SCENES_DIR`` names.
    """

    def construct(self):
        image = ImageMobject(os.path.join(os.environ["IMAGE_SCENES_DIR"], "photo.png"))
        image.height = 3.0
        self.add(image)
        self.wait(0.25)
        sweep()


class BareImageWithoutASidecar(Scene):
    def construct(self):
        image = ImageMobject(photo(300, 200))
        image.height = 3.0
        self.add(image, Text("over it", font_size=30))
        self.wait(0.25)
        sweep()


class FramedOffScreen(Scene):
    def construct(self):
        f = Framed().scale(0.5).shift(RIGHT * 20)
        self.add(f)
        self.wait(0.25)
        sweep(exempt=[f])


class Upscaled(Scene):
    """A 300 by 200 image shown at ``ratio`` times its rows at 1080."""

    ratio = 1.6

    def construct(self):
        self.add(Framed(photo(300, 200), height=self.ratio * 200 * 8.0 / 1080))
        self.wait(0.25)
        sweep()


class NotQuiteUpscaled(Upscaled):
    ratio = 1.4


class UpscaledAfterTheCrop(Scene):
    def construct(self):
        self.add(Framed(height=6.0, crop=(0.0, 0.0, 0.5, 0.5)))
        self.wait(0.25)
        sweep()


class LooseIn3D(ThreeDScene):
    """A framed image the camera projects: no image check asks it."""

    def construct(self):
        self.add(Framed().scale(0.5).shift(RIGHT * 6))
        self.wait(0.25)
        sweep()


class FixedIn3D(ThreeDScene):
    def construct(self):
        loose = Framed().scale(0.5).shift(RIGHT * 6)
        fixed = Framed().scale(0.5)  # @fixed
        self.add(loose)
        self.add_fixed_in_frame_mobjects(fixed)
        self.wait(0.25)
        sweep()


# -- where a framed image's panel is, and what reads it ------------------------------


class ImageOverhangsItsPlate(Scene):
    """The image slid past the frame's right edge inside a plate that stays
    centred: the panel is the plate's box, which the frame holds.
    """

    def construct(self):
        f = Framed(height=3.0)
        f.image.shift(RIGHT * 6)
        self.add(f)
        self.wait(0.25)
        sweep()


class OnlyTheImageFixedIn3D(ThreeDScene):
    """The plate projects and only the image is fixed in the frame: the
    panel is the plate's, which is not fixed, so nothing is asked.
    """

    def construct(self):
        f = Framed().scale(0.5)
        self.add(f)
        # The camera's own layer, so the framed image stays whole.
        self.renderer.camera.add_fixed_in_frame_mobjects(f.image)
        self.wait(0.25)
        sweep()


class UnplatedTurnedPastTheTop(Scene):
    """A square picture without a plate, turned an eighth of a turn, its top
    corner past the top edge: the panel is the box of all four corners.
    """

    def construct(self):
        f = Framed(photo(400, 400), plate=False, height=3.0)
        f.rotate(PI / 4)
        f.shift(UP * (4.0 - f.image.get_top()[1] + 0.5))
        self.add(f)
        self.wait(0.25)
        sweep()


class ImageHiddenItsCreditUnder(Scene):
    """Only the image is made transparent: the credit still sits under
    where the image is laid out.
    """

    def construct(self):
        f = Framed(height=3.0)
        f.image.set_opacity(0)
        self.add(f)
        self.wait(0.25)
        sweep()


class ACopyOfTheCreditUnderneath(Scene):
    """A copy of the credit drawn first at the same spot: the frame's own
    credit is still on screen and visible.
    """

    def construct(self):
        f = Framed(height=3.0)
        self.add(f.credit.copy(), f)
        self.wait(0.25)
        sweep()


class ZoomedDisplayWithProvenance(ZoomedScene):
    """A zoomed display that carries a sidecar: no picture, no credit asked."""

    def construct(self):
        self.add(Square(1.0))
        self.activate_zooming(animate=False)
        self.zoomed_display.sidecar = {}
        self.wait(0.25)
        sweep()


class ZoomedDisplayAsAFramedImage(ZoomedScene):
    """A group marked as a framed image whose image is a zoomed display, with
    no plate and no credit: no image rule reads a display, so no panel.
    """

    def construct(self):
        self.add(Square(1.0))
        self.activate_zooming(animate=False)
        display = self.zoomed_display
        self.remove(display)
        holder = Group(display)
        holder.framed_image = True
        holder.image = display
        holder.plate = holder.caption = holder.credit = None
        holder.sidecar = {"credit_line": CREDIT, "pixel_size": [2, 2]}
        holder.margin = 0.15
        holder.built_image_height = float(display.height)
        self.add(holder)
        self.wait(0.25)
        sweep()


class HoldUpscaledArrivingExempted(Scene):
    """An enlarged framed image carried off the frame and back, exempted:
    the hold that opens while it comes back is excused with it.
    """

    def construct(self):
        arm()
        f = Framed(photo(300, 200), height=3.0)
        self.add(f)
        self.play(f.animate.shift(RIGHT * 12), run_time=0.5)
        self.play(f.animate.move_to(ORIGIN), run_time=2.0)
        self.wait(1.0)
        sweep(exempt=[f])


class CreditSmallInPortrait(Scene):
    """A portrait frame (4.5 by 8 units): the credit's tallest glyph is 0.09
    units, 12 px of the frame's 1080 rows.
    """

    def construct(self):
        f = Framed(height=3.0)
        f.scale(0.09 / max(glyph.height for glyph in f.credit.submobjects))
        self.add(f)
        self.wait(0.25)
        sweep()


def collapse(mob):
    """Every point of ``mob``'s family at its centre: it paints, but nothing
    a viewer sees.
    """
    centre = mob.get_center()
    for member in mob.family_members_with_points():
        member.points = np.repeat([centre], len(member.points), axis=0)
    return mob


class UnplatedTurnedOverText(Scene):
    """A square picture without a plate, turned an eighth of a turn, painted
    over a word 0.7 units above its centre: inside the picture's diamond.
    """

    def construct(self):
        word = Text("hid", font_size=24).shift(UP * 0.7)
        f = Framed(photo(400, 400), plate=False, height=3.0)
        f.shift(-f.image.get_center()).rotate(PI / 4, about_point=ORIGIN)
        self.add(word, f)
        self.wait(0.25)
        sweep()


class PlateCollapsedImageCrossing(Scene):
    """The plate collapsed to a point while the picture crosses the frame's
    right edge: the panel is the picture's.
    """

    def construct(self):
        f = Framed(height=3.0).shift(RIGHT * 5)
        collapse(f.plate)
        self.add(f)
        self.wait(0.25)
        sweep()


class CreditCollapsed(Scene):
    def construct(self):
        f = Framed(height=3.0)
        collapse(f.credit)
        self.add(f)
        self.wait(0.25)
        sweep()


# -- the hold watch -----------------------------------------------------------------


class HoldCreditShrunk(Scene):
    def construct(self):
        arm()
        f = Framed()
        self.play(FadeIn(f), run_time=0.5)
        self.play(f.animate.scale(0.5), run_time=0.5)
        self.wait(2.0)
        self.play(f.animate.scale(2.0), run_time=0.5)
        self.wait(0.5)
        sweep()


class HoldCreditFaded(Scene):
    def construct(self):
        arm()
        f = Framed()
        self.play(FadeIn(f), run_time=0.5)
        self.wait(1.0)
        self.play(FadeOut(f.credit), run_time=0.5)
        self.wait(2.0)
        self.remove(*self.mobjects)


class HoldCreditMovedAndBack(Scene):
    def construct(self):
        arm()
        f = Framed(height=3.0)
        self.play(FadeIn(f), run_time=0.5)
        self.play(f.credit.animate.shift(DOWN * 1.5), run_time=0.5)
        self.wait(2.0)
        self.play(f.credit.animate.shift(UP * 1.5), run_time=0.5)
        self.wait(0.5)
        sweep()


class HoldBareImageShown(Scene):
    def construct(self):
        arm()
        image = ImageMobject(photo(300, 200))
        image.sidecar = {"credit_line": CREDIT, "pixel_size": [300, 200]}
        self.add(image)
        self.wait(2.0)
        self.remove(image)


class HoldUpscaled(Scene):
    def construct(self):
        arm()
        f = Framed(photo(300, 200), height=2.0)
        self.add(f)
        self.wait(0.5)
        self.play(f.animate.scale(1.5), run_time=0.5)
        self.wait(2.0)
        self.play(f.animate.scale(1 / 1.5), run_time=0.5)
        self.wait(0.5)


class HoldHalfOffTheFrame(Scene):
    def construct(self):
        arm()
        f = Framed(height=3.0).shift(RIGHT * 5.5)
        self.add(f)
        self.wait(2.0)
        self.play(f.animate.move_to(ORIGIN), run_time=0.5)
        self.wait(0.5)


class HoldFadedOutWhole(Scene):
    def construct(self):
        arm()
        f = Framed(caption="A portrait, about 1840")
        label = Text("Ada", font_size=30).move_to(f.image)
        self.play(FadeIn(f), run_time=1.0)
        self.play(FadeIn(label), run_time=0.5)
        self.wait(2.0)
        self.play(FadeOut(label), FadeOut(f), run_time=1.0)
        self.wait(0.5)
        sweep(text_gap=0.3)


class HoldPanCrops(MovingCameraScene):
    def construct(self):
        arm()
        f = Framed(height=3.0)
        self.add(f)
        self.wait(0.5)
        self.play(self.camera.frame.animate.shift(RIGHT * 5.5), run_time=0.5)
        self.wait(2.0)
        self.play(self.camera.frame.animate.shift(LEFT * 5.5), run_time=0.5)
        self.wait(0.5)
        sweep()


class PushInCropsTheCredit(MovingCameraScene):
    scale = 0.6
    toward_top = True

    def construct(self):
        arm()
        f = Framed(height=3.0)
        self.add(f)
        self.wait(0.5)
        self.camera.frame.save_state()
        target = f.image.get_top() if self.toward_top else f
        self.play(
            self.camera.frame.animate.scale(self.scale).move_to(target), run_time=0.5
        )
        self.wait(2.0)
        self.play(self.camera.frame.animate.restore(), run_time=0.5)
        self.wait(0.5)
        sweep()


class ShallowPushIn(PushInCropsTheCredit):
    scale = 0.85
    toward_top = False


class CreditCutAtHome(Scene):
    def construct(self):
        arm()
        f = Framed(height=3.0).to_edge(DOWN, buff=0).shift(DOWN * 0.3)
        self.add(f)
        self.wait(2.0)
        sweep(exempt=[f])


class FadedOutWholeIsSilent(Scene):
    def construct(self):
        arm()
        f = Framed(caption="A portrait, about 1840")
        self.play(FadeIn(f), run_time=0.5)
        self.wait(2.0)
        self.play(FadeOut(f), run_time=1.0)
        self.wait(1.5)
        sweep()


class HoldImageSlidOverItsPlate(Scene):
    """The image alone slid right inside a plate held wholly in the frame,
    near its right edge: the panel (the plate) never leaves.
    """

    def construct(self):
        arm()
        f = Framed(height=3.0)
        f.shift(RIGHT * (7.0 - f.plate.get_right()[0]))
        self.add(f)
        self.wait(0.5)
        self.play(f.image.animate.shift(RIGHT * 0.7), run_time=0.5)
        self.wait(2.0)
        sweep()


# -- text over a picture: image.legibility -------------------------------------------


def field(value: int, width: int = 160, height: int = 90) -> np.ndarray:
    """A flat grey field of ``value`` (0 black, 255 white)."""
    return np.full((height, width, 3), value, dtype=np.uint8)


def halves(width: int = 160, height: int = 90) -> np.ndarray:
    """White on the left half, black on the right."""
    pixels = np.zeros((height, width, 3), dtype=np.uint8)
    pixels[:, : width // 2] = 255
    return pixels


def picture(pixels: np.ndarray, height: float = 4.0) -> ImageMobject:
    image = ImageMobject(pixels)
    image.height = height
    return image


def words(said: str = "Read me", size: int = 48, colour=WHITE) -> Text:
    return Text(said, font_size=size).set_color(colour)


class _Over(Scene):
    """``said`` in ``colour`` over a picture of ``pixels``."""

    pixels = field(255)
    colour = WHITE
    said = "Read me"
    size = 48

    def construct(self):
        self.add(picture(self.pixels), words(self.said, self.size, self.colour))
        self.wait(0.25)
        sweep()


class WhiteOnWhite(_Over):
    pass


class WhiteOnBlack(_Over):
    pixels = field(0)


class WhiteOnLightGrey(_Over):
    """White on grey 170: about 2.3:1."""

    pixels = field(170)


class WhiteOnMidGrey(_Over):
    """White on grey 120: about 4.4:1."""

    pixels = field(120)


class BlackOnWhite(_Over):
    colour = BLACK


class TinyWhiteOnWhite(Scene):
    """Every glyph under 8 px tall at 1080 rows: the word scaled to 0.04
    units (5.4 px) whatever font draws it.
    """

    def construct(self):
        self.add(picture(field(255)), words("tiny").scale_to_fit_height(0.04))
        self.wait(0.25)
        sweep()


class AcrossTheHalves(Scene):
    """A word over the white half and a word over the black half: the first
    fails, by its own glyphs.
    """

    def construct(self):
        image = picture(halves())
        on_white = words("Left").move_to(image.get_center() + LEFT * 1.8)
        on_black = words("Right").move_to(image.get_center() + RIGHT * 1.8)
        self.add(image, on_white, on_black)
        self.wait(0.25)
        sweep()


class TurnedAndStretched(Scene):
    """The halves turned half a turn and stretched: white now on the right,
    where the word sits.
    """

    def construct(self):
        image = picture(halves(), height=3.0).rotate(PI).stretch(1.5, 0)
        self.add(image, words("Right").move_to(image.get_center() + RIGHT * 2.2))
        self.wait(0.25)
        sweep()


class TurnedAndStretchedClear(Scene):
    def construct(self):
        image = picture(halves(), height=3.0).rotate(PI).stretch(1.5, 0)
        self.add(image, words("Left").move_to(image.get_center() + LEFT * 2.2))
        self.wait(0.25)
        sweep()


class BackedByItsRectangle(Scene):
    def construct(self):
        label = words()
        label.add_background_rectangle(color=BLACK, opacity=0.75)
        self.add(picture(field(255)), label)
        self.wait(0.25)
        sweep()


class BackedByAPanelBetween(Scene):
    def construct(self):
        image = picture(field(255))
        label = words()
        panel = Rectangle(width=4, height=1.2).set_fill(BLACK, 0.75).set_stroke(width=0)
        # A card: the label on its own dark panel, one group.
        self.add(image, VGroup(panel, label))
        self.wait(0.25)
        sweep()


class APanelBeside(Scene):
    """A dark panel drawn between the picture and the text, but away from
    the text: it backs nothing.
    """

    def construct(self):
        image = picture(field(255))
        panel = Rectangle(width=2, height=1).set_fill(BLACK, 1.0).set_stroke(width=0)
        self.add(image, panel.shift(DOWN * 1.5), words())
        self.wait(0.25)
        sweep()


class Haloed(Scene):
    def construct(self):
        label = words().set_stroke(BLACK, width=8, background=True)
        self.add(picture(field(255)), label)
        self.wait(0.25)
        sweep()


class BlackOnFadedWhite(Scene):
    """A white picture at 0.3 over the black background: black text on it
    reads at about 2.5:1.
    """

    def construct(self):
        self.add(picture(field(255)).set_opacity(0.3), words(colour=BLACK))
        self.wait(0.25)
        sweep()


class WhiteOnAFramedPicture(Scene):
    def construct(self):
        f = Framed(pixels=field(255, 300, 200), height=3.0)
        self.add(f, words().move_to(f.image))
        self.wait(0.25)
        sweep()


class ExemptedWhiteOnWhite(Scene):
    def construct(self):
        label = words()
        self.add(picture(field(255)), label)
        self.wait(0.25)
        sweep(exempt=[label])


class WhiteOnWhiteIn3D(ThreeDScene):
    """A loose picture and text the camera projects: neither is asked."""

    def construct(self):
        self.add(picture(field(255)), words())
        self.wait(0.25)
        sweep()


class WhiteOnWhiteFixedIn3D(ThreeDScene):
    def construct(self):
        self.add_fixed_in_frame_mobjects(picture(field(255)), words())
        self.wait(0.25)
        sweep()


class OverAZoomedDisplay(ZoomedScene):
    """A white field zoomed into a display, a white word over the display:
    the display is the scene seen again, not a picture, and is not asked.
    """

    def construct(self):
        self.add(picture(field(255), height=8.0).shift(LEFT * 9))
        self.zoomed_camera.frame.move_to(LEFT * 9)
        self.activate_zooming(animate=False)
        display = self.zoomed_display
        self.add(words("zoomed", 36).move_to(display))
        self.wait(0.25)
        sweep()


# -- a bare image in the sweep -------------------------------------------------------


class BareImageOverText(Scene):
    def construct(self):
        self.add(words("underneath", 36), picture(field(120), height=3.0))
        self.wait(0.25)
        sweep()


def clear_on_top(width: int = 160, height: int = 90) -> np.ndarray:
    """Opaque grey below, wholly transparent above the middle row."""
    pixels = np.zeros((height, width, 4), dtype=np.uint8)
    pixels[height // 2 :] = (120, 120, 120, 255)
    return pixels


class BareImageClearOverText(Scene):
    """A picture drawn over a text where the picture is transparent: it
    paints nothing over the glyphs.
    """

    def construct(self):
        image = picture(clear_on_top(), height=3.0)
        self.add(words("underneath", 36).shift(UP * 0.75), image)
        self.wait(0.25)
        sweep()


class BareImageOpaqueOverText(Scene):
    def construct(self):
        image = picture(clear_on_top(), height=3.0)
        self.add(words("underneath", 36).shift(DOWN * 0.75), image)
        self.wait(0.25)
        sweep()


class BareImageTouchingASquare(Scene):
    def construct(self):
        image = picture(field(120), height=2.0)
        square = Square(1.0).set_fill(WHITE, 1.0).next_to(image, RIGHT, buff=0)
        self.add(image, square)
        self.wait(0.25)
        sweep()


class BareImageOffTheEdge(Scene):
    def construct(self):
        self.add(picture(field(120), height=3.0).shift(UP * 3.5))
        self.wait(0.25)
        sweep()


class TextBesideABareImage(Scene):
    def construct(self):
        image = picture(field(120), height=2.0)
        self.add(image, words("beside", 30).next_to(image, RIGHT, buff=0.02))
        self.wait(0.25)
        sweep()


class BareImageGroupedWithItsLabel(Scene):
    """The label over its own picture, one group: it is still read."""

    def construct(self):
        image = picture(field(255))
        self.add(Group(image, words()))
        self.wait(0.25)
        sweep()


# -- the hold watch -----------------------------------------------------------------


class HoldWhiteOverWhite(Scene):
    def construct(self):
        arm()
        image = picture(field(255))
        label = words().shift(DOWN * 3.2)
        self.add(image, label)
        self.wait(0.5)
        self.play(label.animate.shift(UP * 3.2), run_time=0.5)
        self.wait(1.5)
        self.play(label.animate.shift(DOWN * 3.2), run_time=0.5)
        self.wait(0.5)
        sweep()


class HoldWhitePassingOverWhite(Scene):
    """The label crosses the picture without stopping: under the hold."""

    def construct(self):
        arm()
        image = picture(field(255), height=2.0)
        label = words().shift(LEFT * 6)
        self.add(image, label)
        self.play(label.animate.shift(RIGHT * 12), run_time=1.0)
        self.wait(0.5)
        sweep()


class HoldBareImageSlidesHalfOff(Scene):
    """A bare image wholly in the frame slides half off it and stays: a
    shape that left, were it one.
    """

    def construct(self):
        arm()
        image = picture(field(120), height=2.0)
        self.add(image)
        self.wait(0.5)
        self.play(image.animate.shift(RIGHT * 6.5), run_time=0.5)
        self.wait(2.0)
        sweep()


class HoldLabelBesideABareImageThatLeaves(Scene):
    """A short label beside a bare image, which moves away without it: a
    label left behind, were the image a shape.
    """

    def construct(self):
        arm()
        image = picture(field(120), height=2.0)
        label = words("Fig", 30).next_to(image, RIGHT, buff=0.1)
        self.add(image, label)
        self.wait(0.5)
        self.play(image.animate.shift(LEFT * 4), run_time=0.5)
        self.wait(2.0)
        sweep()
