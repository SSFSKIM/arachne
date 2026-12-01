"""Scenes for text over pictures: whether a text drawn over a picture reads
against what is laid behind it (``image.legibility``), and how a bare image
(one no framed image holds) takes part in the sweep, which is only where it
paints over a text.

Every picture is an array made here. Each scene sweeps at its end
(:func:`~arachne.lint.bridge.sweep`); the hold scenes arm the temporal rules
first (:func:`~arachne.lint.bridge.arm`).
"""

from __future__ import annotations

import numpy as np

from arachne import (
    BLACK,
    DOWN,
    LEFT,
    PI,
    RIGHT,
    UP,
    WHITE,
    Group,
    ImageMobject,
    PointCloudDot,
    Rectangle,
    Scene,
    Square,
    Text,
    ThreeDScene,
    VGroup,
    ZoomedScene,
)
from arachne.lint.bridge import arm, sweep

CREDIT = "A. Painter / Example Archive"


def framed(image: ImageMobject) -> Group:
    """``image`` with a credit under it, a group marked as a framed image."""
    credit = Text(CREDIT, font_size=16).set_color("#A0A4AA")
    credit.next_to(image, DOWN, buff=0.075).align_to(image, LEFT)
    group = Group(image, credit)
    group.framed_image = True
    group.image, group.credit = image, credit
    group.plate = group.caption = None
    rows, columns = image.pixel_array.shape[:2]
    group.sidecar = {"credit_line": CREDIT, "pixel_size": [columns, rows]}
    image.sidecar = group.sidecar
    group.margin = 0.15
    group.built_image_height = float(image.height)
    return group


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
        f = framed(picture(field(255, 300, 200), height=3.0))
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


# -- what lies behind a glyph, in paint order ---------------------------------------


def rgba(value: int, alpha: int, width: int = 160, height: int = 90) -> np.ndarray:
    """A flat field of grey ``value`` at ``alpha`` (0 to 255)."""
    pixels = np.empty((height, width, 4), dtype=np.uint8)
    pixels[..., :3] = value
    pixels[..., 3] = alpha
    return pixels


class _UnderAClearPicture(Scene):
    """An opaque white picture under one all but clear (alpha 1 of 255)
    where the label is.
    """

    colour = WHITE

    def construct(self):
        self.add(
            picture(field(255)),
            picture(rgba(0, 1), height=3.0),
            words(colour=self.colour),
        )
        self.wait(0.25)
        sweep()


class WhiteUnderAClearPicture(_UnderAClearPicture):
    pass


class BlackUnderAClearPicture(_UnderAClearPicture):
    colour = BLACK


class BlackOnATranslucentPictureOverWhite(Scene):
    """A dark picture at half opacity over a white panel: grey behind the
    black label, which reads.
    """

    def construct(self):
        backing = Rectangle(width=8, height=5).set_fill(WHITE, 1.0).set_stroke(width=0)
        # One group, so the label and the panel are not a pair.
        self.add(Group(backing, picture(rgba(60, 128)), words(colour=BLACK)))
        self.wait(0.25)
        sweep()


class WhiteBesideATurnedPicture(Scene):
    """A white picture under a black one turned an eighth of a turn, whose
    box reaches the label but whose corners do not: the label lies on the
    white one.
    """

    def construct(self):
        top = picture(field(0), height=2.0).rotate(PI / 4).move_to(RIGHT * 2 + UP * 1.5)
        label = words("ab", 24).move_to(RIGHT * 2 + UP * 1.5 + LEFT * 1.1 + UP * 1.1)
        self.add(picture(field(255), height=8.0), top, label)
        self.wait(0.25)
        sweep()


class WhiteHaloOnWhite(Scene):
    """A wide opaque halo the colour of the picture: it backs nothing."""

    def construct(self):
        label = words().set_stroke(WHITE, width=8, background=True)
        self.add(picture(field(255)), label)
        self.wait(0.25)
        sweep()


class WhiteOverAGradientOnWhite(Scene):
    """A panel filled with a gradient between the picture and the label:
    what it lays behind each glyph is not read, so nothing is asked.
    """

    def construct(self):
        panel = Rectangle(width=5, height=1.5).set_stroke(width=0)
        panel.set_fill([WHITE, BLACK], 1.0)
        self.add(Group(picture(field(255)), panel, words()))
        self.wait(0.25)
        sweep()


class _RecolouredBeforeRemoval(Scene):
    """A label held two seconds over a picture recoloured at the last frame
    before the picture is taken away: the hold reads each frame's pixels.
    """

    start = 255
    end = 0

    def construct(self):
        arm()
        image = picture(field(self.start))
        self.add(image, words())
        self.wait(2.0)
        image.set_color(BLACK if self.end == 0 else WHITE)
        self.wait(1 / 15)
        self.remove(image)
        self.wait(0.5)
        sweep()


class HoldWhiteOnWhiteRecolouredBlack(_RecolouredBeforeRemoval):
    pass


class HoldWhiteOnBlackRecolouredWhite(_RecolouredBeforeRemoval):
    start = 0
    end = 255


# -- a bare image covers only where it paints over a glyph's ink ---------------------


def speck(size: int = 100, dot: int = 16) -> np.ndarray:
    """A clear square with an opaque grey speck at its centre."""
    pixels = np.zeros((size, size, 4), dtype=np.uint8)
    low = size // 2 - dot // 2
    pixels[low : low + dot, low : low + dot] = (120, 120, 120, 255)
    return pixels


class SpeckInTheCounterOfAnO(Scene):
    """A clear picture with a speck wholly inside the counter of a large O,
    drawn over it: it paints nothing over the letter.
    """

    def construct(self):
        letter = Text("O", font_size=144)
        self.add(letter, picture(speck(), height=1.0).move_to(letter))
        self.wait(0.25)
        sweep()


class TurnedBareImageOverText(Scene):
    """A square picture turned an eighth of a turn, painted over a word 0.7
    units above its centre: inside its corners.
    """

    def construct(self):
        word = words("hid", 24).shift(UP * 0.7)
        image = picture(field(120, 400, 400), height=3.0).rotate(PI / 4)
        self.add(word, image)
        self.wait(0.25)
        sweep()


class PointCloudOverText(Scene):
    """A point cloud drawn over a word: no sweep measures a point cloud."""

    def construct(self):
        word = words("under", 36)
        self.add(word, PointCloudDot(radius=1.0, density=20).move_to(word))
        self.wait(0.25)
        sweep()


# -- occlusion reads paint on paint ----------------------------------------------------


class _IUnderASpeck(Scene):
    """A clear picture whose small speck lies wholly inside the stem of a
    large I, away from its edges, drawn over it.
    """

    filled = True

    def construct(self):
        letter = Text("I", font_size=200)
        if not self.filled:
            letter.set_fill(opacity=0).set_stroke(WHITE, width=2)
        self.add(letter, picture(speck(dot=12), height=1.0).move_to(letter))
        self.wait(0.25)
        sweep()


class FilledIUnderASpeck(_IUnderASpeck):
    pass


class StrokedIUnderASpeck(_IUnderASpeck):
    """The I drawn as an outline only: the speck lies on no paint of it."""

    filled = False


class LabelBesideATrapezoid(Scene):
    """An opaque picture whose corners make a trapezoid (its right side
    slants in), and a label beside that side, where a parallelogram through
    three of its corners would reach.
    """

    def construct(self):
        label = words("ab", 24).move_to(RIGHT * 1.2 + DOWN * 1.4)
        image = picture(field(120))
        image.points = np.array(
            [[-2.0, 2.0, 0.0], [2.0, 2.0, 0.0], [-2.0, -2.0, 0.0], [0.0, -2.0, 0.0]]
        )
        self.add(label, image)
        self.wait(0.25)
        sweep()


class LabelInsideATrapezoid(Scene):
    def construct(self):
        label = words("ab", 24).move_to(LEFT * 0.5 + DOWN * 1.4)
        image = picture(field(120))
        image.points = np.array(
            [[-2.0, 2.0, 0.0], [2.0, 2.0, 0.0], [-2.0, -2.0, 0.0], [0.0, -2.0, 0.0]]
        )
        self.add(label, image)
        self.wait(0.25)
        sweep()


class WhiteOverAGradientClearAtFirst(Scene):
    """A panel whose gradient is clear at its first stop and opaque black at
    its last, between a white picture and a white label: not read.
    """

    def construct(self):
        panel = Rectangle(width=5, height=1.5).set_stroke(width=0)
        panel.set_fill([WHITE, BLACK], [0.0, 1.0])
        self.add(Group(picture(field(255)), panel, words()))
        self.wait(0.25)
        sweep()


class FixedLabelOverAProjectedPicture(ThreeDScene):
    """A white label fixed in the frame over a white picture the camera
    projects, and an unrelated picture fixed in the frame elsewhere: the
    projected picture is not asked.
    """

    def construct(self):
        self.add(picture(field(255)))
        aside = picture(field(255), height=1.0).move_to(RIGHT * 5 + UP * 3)
        self.add_fixed_in_frame_mobjects(aside, words())
        self.wait(0.25)
        sweep()


class StrokedHUnderAStill(Scene):
    """An opaque picture drawn over the whole of a large H that is only
    outlined, by a stroke so narrow that no point of a grid across the
    letter's box falls on it. It is scaled up once drawn: a text set that
    large draws no glyph on every host.
    """

    def construct(self):
        letter = Text("H", font_size=200).scale(1.9)
        letter.set_fill(opacity=0).set_stroke(WHITE, width=2)
        self.add(letter, picture(field(128), height=4.0).move_to(letter))
        self.wait(0.25)
        sweep()


#: An off-centre trapezoid narrowing to the left, its sides meeting
#: between it and the scene's origin (CE's image order).
OFF_CENTRE = np.array(
    [[3.0, 1.0, 0.0], [6.5, 3.0, 0.0], [3.0, -1.0, 0.0], [6.5, -3.0, 0.0]]
)


class LabelInsideAnOffCentreTrapezoid(Scene):
    """An opaque off-centre trapezoid drawn over a label inside it."""

    def construct(self):
        label = words("ab", 24).move_to(RIGHT * 5)
        image = picture(field(120))
        image.points = OFF_CENTRE.copy()
        self.add(label, image)
        self.wait(0.25)
        sweep()


class WhiteOverAnOffCentreBlackTrapezoid(Scene):
    """A white label over a black off-centre trapezoid, itself over a white
    picture: what lies behind the label is the trapezoid's black.
    """

    def construct(self):
        ground = picture(field(255), height=7.0).move_to(RIGHT * 4.5)
        black = picture(field(0))
        black.points = OFF_CENTRE.copy()
        self.add(ground, black, words("ab", 48).move_to(RIGHT * 5))
        self.wait(0.25)
        sweep()


# -- how severe a cover is, by what covers -------------------------------------------


class RetrievedBareImageOverText(Scene):
    """A bare image that carries a sidecar, painted over a text."""

    def construct(self):
        image = picture(field(120), height=3.0)
        image.sidecar = {"credit_line": CREDIT, "pixel_size": [160, 90]}
        self.add(words("underneath", 36), image)
        self.wait(0.25)
        sweep()


class FilledSquareOverText(Scene):
    def construct(self):
        self.add(words("underneath", 36), Square(3.0).set_fill(BLACK, 1.0))
        self.wait(0.25)
        sweep()


class HoldBareImageParkedOverALabel(Scene):
    """A bare image comes to rest over a label, stays, then leaves."""

    def construct(self):
        arm()
        label = words("underneath", 36)
        image = picture(field(120), height=3.0).shift(RIGHT * 9)
        self.add(label, image)
        self.wait(0.25)
        self.play(image.animate.shift(LEFT * 9), run_time=0.5)
        self.wait(1.5)
        self.play(image.animate.shift(RIGHT * 9), run_time=0.5)
        self.wait(0.25)
        sweep()
