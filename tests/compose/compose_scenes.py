"""Scenes whose objects hold GPU-only capabilities at chosen points of their
scripts, for the compose tests.
"""

from __future__ import annotations

import os

import numpy as np

from arachne import (
    BLUE,
    DOWN,
    LEFT,
    RED,
    RIGHT,
    UP,
    WHITE,
    Circle,
    Create,
    Dot,
    FadeIn,
    Group,
    ImageMobject,
    Mobject,
    Rectangle,
    Scene,
    Square,
    Triangle,
    ValueTracker,
    VGroup,
    VMobject,
    ZoomedScene,
    config,
)
from arachne.camera.camera import Camera
from arachne.compose.layer import LayerSpec, set_focus, set_layer
from arachne.routing import declare
from arachne.timeline.execution import Reexecute
from tests.diagram.zoom_out_scenes import ZoomPastAPicture
from tests.renderer.workers_scenes import (
    CameraImageGot,
    FrameGot,
    FrameRead,
    FrameReadFirst,
    SkippedCentreSnapshot,
    SkippedStaticFrameGot,
)


class LastPlay(Scene):
    """Three plays; with ``switch`` set, the second is coloured otherwise and
    the circle shown in the last holds a blur. The first play is the same
    either way.
    """

    switch = False

    def construct(self):
        self.play(Create(Square()))
        dot = Dot(color=RED if self.switch else BLUE)
        self.play(FadeIn(dot))
        circle = Circle()
        if self.switch:
            declare(circle, "effect.blur")
        self.play(FadeIn(circle))


class AfterLastPlay(Scene):
    """A capability set on a shown object once its last play has ended."""

    def construct(self):
        square = Square()
        self.play(Create(square))
        self.play(square.animate.shift([1, 0, 0]))
        declare(square, "effect.soft_mask")


class NoPlay(Scene):
    """A declared object added, with no play at all."""

    def construct(self):
        square = Square()
        declare(square, "layer.depth")
        self.add(square)


class HashDot(Dot):
    """A dot whose class defines ``__hash__``: drawing it runs the scene's
    code, so the record draws nothing and its frames are drawn as it runs.
    """

    def __hash__(self):
        return object.__hash__(self)


class Live(Scene):
    """A scene drawn as it runs, whose dot holds a capability."""

    def construct(self):
        dot = HashDot()
        declare(dot, "effect.blur")
        self.play(FadeIn(dot))


class DeclaredUnseen(Scene):
    """A capability declared on a square never shown, and a few plays of a
    dot: nothing drawn holds a capability.
    """

    def construct(self):
        declare(Square(), "effect.blur")
        dot = Dot()
        self.add(dot)
        for _ in range(4):
            self.play(dot.animate.shift(RIGHT), run_time=0.5)


class Plain(Scene):
    """Nothing declared."""

    def construct(self):
        self.play(Create(Square()))
        self.play(FadeIn(Circle()))


# Scenes whose objects are layers of their own (the layer seam).


class EffectLast(Scene):
    """A square, then a circle blurred in the last play only; with
    ``effect`` unset the circle is not a layer, and the scene uses nothing
    new.
    """

    effect = True

    def construct(self):
        self.play(Create(Square()))  # @effect-last-first
        circle = Circle()
        if self.effect:
            set_layer(circle, LayerSpec(blur=0.2))
        self.play(FadeIn(circle))  # @effect-last-blur


class EffectLastRemoved(EffectLast):
    """:class:`EffectLast` with its effect removed."""

    effect = False


class BlurredEdge(Scene):
    """A white half-plane blurred by ``sigma`` scene units: its edge, at
    x = 0, is a step blurred to a declared width.
    """

    sigma = 0.25

    def construct(self):
        plane = Rectangle(
            width=20, height=20, fill_color=WHITE, fill_opacity=1, stroke_width=0
        ).shift(10 * LEFT)
        set_layer(plane, LayerSpec(blur=self.sigma))
        self.add(plane)
        self.wait(0.2)


#: A translucent colour, straight RGBA.
TINT = (200, 120, 40, 128)


def tinted_still(width: int, height: int) -> ImageMobject:
    """A still of one translucent colour covering the frame exactly, drawn
    with nearest resampling.
    """
    pixels = np.empty((height, width, 4), dtype=np.uint8)
    pixels[:] = TINT
    still = ImageMobject(pixels, scale_to_resolution=height)
    still.set_resampling_algorithm(0)
    return still


class TintedStill(Scene):
    """The translucent still over the frame; with ``hidden_layer`` set, a
    blurred layer painting nothing puts the scene on the gpu route.
    """

    hidden_layer = True

    def construct(self):
        from arachne import config

        self.add(tinted_still(config.pixel_width, config.pixel_height))
        if self.hidden_layer:
            unseen = Dot(fill_opacity=0, stroke_width=0)
            set_layer(unseen, LayerSpec(blur=0.1))
            self.add(unseen)
        self.wait(0.2)


class TintedStillAlone(TintedStill):
    """:class:`TintedStill` with no layer: drawn by the camera alone."""

    hidden_layer = False


class MovingMask(Scene):
    """A white square cut out by a circle never added to the scene, which
    moves between plays; and a frame showing a dot, never added, which moves
    likewise.
    """

    def construct(self):
        square = Square(side_length=6, fill_color=WHITE, fill_opacity=1)
        mask = Circle(radius=1, fill_opacity=1).shift(2 * LEFT)
        set_layer(square, LayerSpec(mask=mask, mask_feather=0.1))
        frame = Rectangle(width=3, height=2, stroke_width=0).shift(3 * UP + 4 * RIGHT)
        dot = Dot(radius=0.8, color=RED).shift(2 * LEFT)
        set_layer(frame, LayerSpec(window=(dot,)))
        self.add(square, frame)
        self.wait(0.5)
        mask.shift(4 * RIGHT)
        dot.shift(4 * RIGHT)
        self.wait(0.5)


class LayerComesAndGoes(Scene):
    """A square, plain, then blurred, then blurred more, then plain again,
    each for one wait.
    """

    def construct(self):
        square = Square(side_length=3, fill_color=WHITE, fill_opacity=1)
        self.add(square)
        self.wait(0.5)
        set_layer(square, LayerSpec(blur=0.1))
        self.wait(0.5)
        set_layer(square, LayerSpec(blur=0.3))
        self.wait(0.5)
        set_layer(square, None)
        self.wait(0.5)


class Nested(Scene):
    """A layer within another's family, which only a window may hold."""

    def construct(self):
        inner = Circle()
        set_layer(inner, LayerSpec(blur=0.1))
        group = VGroup(Square(), inner)
        set_layer(group, LayerSpec(blur=0.2))
        self.add(group)
        self.wait(0.2)


class LiveLayer(Scene):
    """A scene drawn as it runs, holding a blurred layer."""

    def construct(self):
        dot = HashDot()
        set_layer(dot, LayerSpec(blur=0.1))
        self.play(FadeIn(dot))


class LiveLayerFound(Scene):
    """A scene drawn as it runs, holding a blurred layer, whose code also
    found what refuses drawing it.
    """

    def construct(self):
        from arachne.lint.raised import found

        found("annotation.anchor_unknown", "an anchor no rig has")  # @found
        dot = HashDot()
        set_layer(dot, LayerSpec(blur=0.1))
        self.play(FadeIn(dot))


SHIFT = 0.0


class ReboundLayer(Scene):
    """An updater reading a module global the scene rebinds between plays,
    so an instant of the first play is answered by a forward run; the
    circle shown in the last play is blurred.
    """

    def construct(self):
        global SHIFT
        SHIFT = 0.0
        tracker = ValueTracker(0)
        dot = Dot().add_updater(lambda m: m.set_x(tracker.get_value() + SHIFT))
        self.add(dot)
        self.play(tracker.animate.set_value(2), run_time=1)
        SHIFT = 1.0
        self.play(tracker.animate.set_value(0), run_time=1)
        circle = Circle().shift(DOWN)
        set_layer(circle, LayerSpec(blur=0.2))
        self.play(FadeIn(circle))


class MixedMask(Scene):
    """A white square cut out by a mask of two kinds: a circle at the left
    and an opaque image at the right.
    """

    def construct(self):
        square = Square(side_length=7, fill_color=WHITE, fill_opacity=1)
        pixels = np.full((8, 8, 4), 255, dtype=np.uint8)
        still = ImageMobject(pixels, scale_to_resolution=32).shift(2 * RIGHT)
        still.set_resampling_algorithm(0)
        mask = Group(Circle(radius=1, fill_opacity=1).shift(2 * LEFT), still)
        set_layer(square, LayerSpec(mask=mask))
        self.add(square)
        self.wait(0.2)


class FocusInWindow(Scene):
    """A frame showing a white square at depth 0, through a window, under a
    focus that moves from it to depth 3 between two waits.
    """

    def construct(self):
        inner = Square(side_length=6, fill_color=WHITE, fill_opacity=1)
        set_layer(inner, LayerSpec(depth=0))
        frame = Rectangle(width=8, height=4.5, stroke_width=0)
        set_layer(frame, LayerSpec(window=(inner,)))
        self.add(frame)
        set_focus(self.camera, 0, 0.5)
        self.wait(0.5)
        set_focus(self.camera, 3, 0.5)
        self.wait(0.5)


class MaskShownToo(Scene):
    """:class:`MovingMask`'s square and mask, the mask also added to the
    scene: it is still painted only through the square.
    """

    shown = True

    def construct(self):
        square = Square(side_length=6, fill_color=WHITE, fill_opacity=1)
        mask = Circle(radius=1, color=RED, fill_opacity=1).shift(2 * LEFT)
        set_layer(square, LayerSpec(mask=mask))
        self.add(square)
        if self.shown:
            self.add(mask)
        self.wait(0.2)


class MaskNotShown(MaskShownToo):
    """:class:`MaskShownToo` without the mask added."""

    shown = False


class WindowMaskShownToo(Scene):
    """A frame whose window shows a white square cut out by a circle. With
    ``shown`` the circle is added to the scene too; with ``listed`` it is
    listed in the window beside the square. Either way it is painted only
    through the square.
    """

    shown = True
    listed = False

    def construct(self):
        inner = Square(side_length=6, fill_color=WHITE, fill_opacity=1)
        mask = Circle(radius=1, color=RED, fill_opacity=1).shift(2 * LEFT)
        set_layer(inner, LayerSpec(mask=mask))
        frame = Rectangle(width=8, height=4.5, stroke_width=0)
        window = (inner, mask) if self.listed else (inner,)
        set_layer(frame, LayerSpec(window=window))
        self.add(frame)
        if self.shown:
            self.add(mask)
        self.wait(0.2)


class WindowMaskListed(WindowMaskShownToo):
    """The circle listed in the window beside the square it cuts out."""

    shown = False
    listed = True


class WindowMaskNotShown(WindowMaskShownToo):
    """The circle neither added nor listed."""

    shown = False


class ZoomPastAPictureOnGpu(ZoomPastAPicture):
    """:class:`~tests.diagram.zoom_out_scenes.ZoomPastAPicture`, the zoom
    fading the picture it cuts and the return bringing it back, with a
    blurred layer painting nothing, which puts the scene on the gpu route.
    """

    def construct(self):
        unseen = Dot(fill_opacity=0, stroke_width=0)
        set_layer(unseen, LayerSpec(blur=0.1))
        self.add(unseen)
        super().construct()


# Renders routed from the complete record.

#: The environment variable :class:`BlurredLater`'s switch reads: a session
#: and a server execute this file afresh, and read it as a render does.
BLUR_LATER = "ARACHNE_TEST_BLUR_LATER"


class BlurredLater(Scene):
    """A square drawn in, then a circle faded in. With its switch on (the
    environment's :data:`BLUR_LATER` set to ``1``) the circle is blurred,
    and nothing else differs: the first play is the same either way.
    """

    def construct(self):
        self.play(Create(Square()))
        circle = Circle()
        if os.environ.get(BLUR_LATER) == "1":
            set_layer(circle, LayerSpec(blur=0.2))
        self.play(FadeIn(circle))


class SquareDrawnIn(Scene):
    """:class:`BlurredLater`'s first play alone."""

    def construct(self):
        self.play(Create(Square()))


class Sectioned(Scene):
    """Three plays in two sections: the first alone, then two."""

    def construct(self):
        square = Square()
        self.play(Create(square), run_time=0.2)
        self.next_section("second")
        self.play(square.animate.shift(RIGHT), run_time=0.2)
        self.play(FadeIn(Circle()), run_time=0.2)


class BlurredInTwoPlays(Scene):
    """A blurred circle faded in, then moved: two plays on the ``gpu``
    route.
    """

    def construct(self):
        circle = Circle()
        set_layer(circle, LayerSpec(blur=0.2))
        self.play(FadeIn(circle), run_time=0.2)
        self.play(circle.animate.shift(RIGHT), run_time=0.2)


class SectionedBlur(Scene):
    """A play, then a second section whose play fades in a blurred circle."""

    def construct(self):
        self.play(Create(Square()), run_time=0.2)
        self.next_section("second")
        circle = Circle()
        set_layer(circle, LayerSpec(blur=0.2))
        self.play(FadeIn(circle), run_time=0.2)


def blurred_last(scene: Scene) -> None:
    """A last play of ``scene``: a circle holding a blur faded in."""
    circle = Circle(radius=0.4)
    declare(circle, "effect.blur")
    scene.play(FadeIn(circle), run_time=0.2)


class FrameGotThenBlur(FrameGot):
    """:class:`~tests.renderer.workers_scenes.FrameGot`, then a blur."""

    def construct(self):
        super().construct()
        blurred_last(self)


class SkippedStaticFrameGotThenBlur(SkippedStaticFrameGot):
    """:class:`~tests.renderer.workers_scenes.SkippedStaticFrameGot`, then a
    blur.
    """

    def construct(self):
        super().construct()
        blurred_last(self)


class CameraImageGotThenBlur(CameraImageGot):
    """:class:`~tests.renderer.workers_scenes.CameraImageGot`, then a blur."""

    def construct(self):
        super().construct()
        blurred_last(self)


class FrameWrittenThenBlur(Scene):
    """A play, a frame the script writes itself, then a blur."""

    def construct(self):
        self.play(Create(Square()), run_time=0.2)
        self.renderer.add_frame(np.array(self.camera.background))
        blurred_last(self)


class FrameReadThenBlur(FrameRead):
    """:class:`~tests.renderer.workers_scenes.FrameRead`, then a blur."""

    def construct(self):
        super().construct()
        blurred_last(self)


class FrameReadFirstThenBlur(FrameReadFirst):
    """:class:`~tests.renderer.workers_scenes.FrameReadFirst`, then a blur."""

    def construct(self):
        super().construct()
        blurred_last(self)


class SkippedCentreSnapshotThenBlur(SkippedCentreSnapshot):
    """:class:`~tests.renderer.workers_scenes.SkippedCentreSnapshot`, then a
    blur.
    """

    def construct(self):
        super().construct()
        blurred_last(self)


#: What a scene's script read of a camera's picture, by scene class name.
PICTURES: dict[str, np.ndarray] = {}


class ZoomedPictureReadThenBlur(ZoomedScene):
    """A zoomed scene's display shown while a dot moves under the zoomed
    camera, whose picture the script then reads (a camera the scene's
    camera paints into), then a blur.
    """

    def construct(self):
        dot = Dot(radius=0.3)
        self.add(dot)
        self.activate_zooming(animate=False)
        self.play(dot.animate.shift(0.2 * RIGHT), run_time=0.2)
        PICTURES[type(self).__name__] = self.zoomed_camera.pixel_array.copy()
        blurred_last(self)


class CameraReplacedThenBlur(Scene):
    """A play, then the script puts a camera of its own making in the
    renderer's place, then a blur.
    """

    def construct(self):
        self.play(Create(Square()), run_time=0.2)
        self.renderer.camera = Camera()
        blurred_last(self)


class CameraCodeMidScript(Scene):
    """Three plays; the scene's code replaces how the camera picks what it
    draws (on the camera, or on its class) for the second alone, leaving
    the circle out, and puts the engine's back after it. With ``live`` set,
    the script reads a frame before its first play, so that every play is
    drawn as it runs, as the plays were drawn as the script called them.
    """

    on_class = False
    live = False

    def construct(self):
        if type(self).live:
            self.renderer.get_frame()
        square, circle = Square(), Circle(radius=0.5, color=BLUE)
        self.add(square, circle)
        self.play(square.animate.shift(LEFT), run_time=0.2)
        camera = self.camera

        def without_circle(mobjects, *args, **kwargs):
            shown = Camera.get_mobjects_to_display(camera, mobjects, *args, **kwargs)
            return [mob for mob in shown if mob is not circle]

        engine = Camera.get_mobjects_to_display
        try:
            if type(self).on_class:
                Camera.get_mobjects_to_display = _without(engine, circle)
            else:
                camera.get_mobjects_to_display = without_circle
            self.play(square.animate.shift(RIGHT), run_time=0.2)
        finally:
            Camera.get_mobjects_to_display = engine
            vars(camera).pop("get_mobjects_to_display", None)
        self.play(circle.animate.shift(UP), run_time=0.2)


def _without(engine, left_out):
    """A ``get_mobjects_to_display`` for a camera class: ``engine``'s, with
    ``left_out`` left out.
    """

    def without(self, mobjects, *args, **kwargs):
        shown = engine(self, mobjects, *args, **kwargs)
        return [mob for mob in shown if mob is not left_out]

    return without


class CameraCodeAfterTheLastPlay(Scene):
    """Two plays; once the last has run, the scene's code leaves the camera
    leaving the circle out. With ``live`` set, as
    :class:`CameraCodeMidScript`'s.
    """

    live = False

    def construct(self):
        if type(self).live:
            self.renderer.get_frame()
        square, circle = Square(), Circle(radius=0.5, color=BLUE)
        self.add(square, circle)
        self.play(square.animate.shift(LEFT), run_time=0.2)
        self.play(circle.animate.shift(UP), run_time=0.2)
        camera = self.camera
        engine = Camera.get_mobjects_to_display

        def without_circle(mobjects, *args, **kwargs):
            shown = engine(camera, mobjects, *args, **kwargs)
            return [mob for mob in shown if mob is not circle]

        camera.get_mobjects_to_display = without_circle


class CachingTurnedOn(Scene):
    """A play drawn with caching off, then the script turns caching on and
    plays twice alike, from the same state: the second play's key is the
    first's.
    """

    def construct(self):
        square = Square()
        self.add(square)
        self.play(square.animate.set_color(RED), run_time=0.2)
        config.disable_caching = False
        self.play(square.animate.set_color(RED), run_time=0.2)
        self.play(square.animate.set_color(RED), run_time=0.2)


class TornDown(Scene):
    """Two plays; its tear_down adds a triangle, which a still shows."""

    def construct(self):
        self.play(Create(Square()), run_time=0.2)
        self.play(FadeIn(Circle(radius=0.5)), run_time=0.2)

    def tear_down(self):
        self.add(Triangle(color=RED))


class TornDownAfterOnePlay(TornDown):
    """:class:`TornDown`'s first play alone, torn down alike."""

    def construct(self):
        self.play(Create(Square()), run_time=0.2)


class BlurredLaterTornDown(BlurredLater):
    """:class:`BlurredLater`, torn down: a triangle added."""

    def tear_down(self):
        self.add(Triangle(color=RED))


class LiveThenAgain(Scene):
    """Three plays. With ``again`` set, the first execution reads a frame
    after the first play, which makes it live, then asks to be executed
    again with the second play drawn as it runs; the execution again reads
    no frame.
    """

    again = False

    def construct(self):
        self.play(Create(Square()), run_time=0.2)
        if type(self).again:
            type(self).again = False
            self.renderer.get_frame()
            raise Reexecute(1, "the test executes the scene again")
        self.play(FadeIn(Circle(radius=0.5)), run_time=0.2)
        self.play(FadeIn(Dot()), run_time=0.2)


class CameraChosenInSetupThenBlur(Scene):
    """A camera of the engine's put in the renderer's place in ``setup``,
    before any play, then :class:`BlurredLater`'s plays with the blur on.
    """

    def setup(self):
        self.renderer.camera = Camera()

    def construct(self):
        self.play(Create(Square()), run_time=0.2)
        blurred_last(self)


class CameraSwappedMidScript(Scene):
    """A play, then the script puts a camera of its own with a red
    background in the renderer's place, then a play. With ``live`` set, as
    :class:`CameraCodeMidScript`'s.
    """

    live = False

    def construct(self):
        if type(self).live:
            self.renderer.get_frame()
        square = Square()
        self.add(square)
        self.play(square.animate.shift(LEFT), run_time=0.2)
        self.renderer.camera = Camera(background_color=RED)
        self.play(square.animate.shift(RIGHT), run_time=0.2)


class DisplayEntryReplaced(Scene):
    """A square moves; then the script makes the camera's display of
    vectorized mobjects draw nothing, and the square moves again. The play
    before waited, so it is drawn once the next begins, with the display
    table as the engine made it. With ``live`` set, as
    :class:`CameraCodeMidScript`'s.
    """

    live = False

    def construct(self):
        if type(self).live:
            self.renderer.get_frame()
        square = Square()
        self.add(square)
        self.play(square.animate.shift(LEFT), run_time=0.2)
        self.camera.display_funcs[VMobject] = lambda batch, pixel_array: batch
        self.play(square.animate.shift(RIGHT), run_time=0.2)


def _paints_red(batch, pixel_array):
    """Code a scene can put in place of the plain display entry's: it paints
    the whole picture red.
    """
    pixel_array[:, :, 0] = 255
    return batch


class PlainEntryCodePatched(Scene):
    """A point-sized plain mobject beside a square that moves; then the
    script takes the plain mobject away, puts its own code in the camera's
    display of plain mobjects, which every camera shares, and the square
    moves again: drawn as called, that code never runs. The play before
    waited, so it is drawn once the next begins, with the entry's code as
    the engine made it. The script puts the entry's code back as it ends.
    With ``live`` set, as :class:`CameraCodeMidScript`'s.
    """

    live = False

    def construct(self):
        if type(self).live:
            self.renderer.get_frame()
        marker = Mobject().set_points(np.array([[0.0, 0.0, 0.0]]))
        square = Square()
        self.add(marker, square)
        self.play(square.animate.shift(LEFT), run_time=0.2)
        self.remove(marker)
        plain = self.camera.display_funcs[Mobject]
        engine = plain.__code__
        plain.__code__ = _paints_red.__code__
        try:
            self.play(square.animate.shift(RIGHT), run_time=0.2)
        finally:
            plain.__code__ = engine


class DisplayPatchedAndLeft(ZoomedScene):
    """A zoomed display shown while a dot moves; then the script makes the
    zoomed camera draw nothing and takes its display off the scene's
    camera (which the record can't draw on: the render is live from the
    next play), and the dot moves again. With ``live`` set, as
    :class:`CameraCodeMidScript`'s.
    """

    live = False

    def construct(self):
        if type(self).live:
            self.renderer.get_frame()
        dot = Dot(radius=0.3)
        self.add(dot)
        self.activate_zooming(animate=False)
        self.play(dot.animate.shift(0.2 * RIGHT), run_time=0.2)
        self.zoomed_camera.get_mobjects_to_display = lambda mobjects, *a, **k: []
        self.renderer.camera.image_mobjects_from_cameras.remove(self.zoomed_display)
        self.play(dot.animate.shift(0.2 * LEFT), run_time=0.2)
