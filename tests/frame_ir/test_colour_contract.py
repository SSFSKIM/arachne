"""The colour and compositing contract, read from real scenes on the core.

``core/tests/composite.rs`` holds the contract with synthetic producers. Here
it is read from scenes made with the engine's API and drawn as a render
draws them (``draw_path=core``, the soft light at its default parameters):
each pixel is held to the arithmetic the contract states, worked out here
from the scene's colours, light and geometry, not to a golden frame.

- 3D is lit in linear light: a shaded face's colour is decoded from sRGB,
  scaled by the soft light's share there, and encoded again.
- 2D paint is blended as Cairo blends it, in encoded space: what the core
  composites (a translucent surface over an opaque one, a stroke or a glyph
  in space over or under a surface) and what Cairo draws over the core's
  frame (a label and a bar fixed in frame).
- The transparent pass takes fragments from producers other than meshes:
  every 3D record the engine extracts is a path (a surface's faces, a
  stroke, a glyph) or a point cloud, and a translucent stroke and glyph
  crossing a translucent surface resolve by depth on each side of it.

The scene looks straight down (CE's default orientation), its light on the
axis under the sheet's centre, so every corner of the sheet's one face takes
the same share of light and the arithmetic needs no interpolation.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from arachne import (
    DEGREES,
    UP,
    Line,
    ManimColor,
    Rectangle,
    Square,
    Surface,
    Text,
    ThreeDScene,
)

from ..timeline.conftest import render

pytest.importorskip("arachne_core")

FPS = 15
WIDTH, HEIGHT = 640, 360
#: Pixels per scene unit: CE's frame is 8 units high.
SCALE = HEIGHT / 8

GROUND = "#3070C0"
SHEET, SHEET_OPACITY = "#E08030", 0.5
STROKE, STROKE_OPACITY = "#40E070", 0.7
GLYPH, GLYPH_OPACITY = "#F0E040", 0.7
LABEL = "#FFFFFF"
BAR, BAR_OPACITY = "#C03060", 0.5

#: The sheet's half side, at z = 0; the light, under its centre; the eye,
#: where CE's projection puts it looking straight down.
HALF = 3.0
LIGHT = (0.0, 0.0, -1.0)
EYE = (0.0, 0.0, 20.0)
#: The ground's centre: a level square under everything, off the light's axis.
GROUND_CENTRE = (1.0, 1.0, -2.0)
#: The stroke's row and the glyphs' row, on the sheet; the bar's and label's
#: centres, fixed in frame over the sheet, apart from both.
STROKE_Y, GLYPH_Y = 2.0, -2.0
BAR_CENTRE, LABEL_CENTRE = (-1.8, 0.0), (1.8, 0.0)
BAR_SIZE = (1.6, 1.0)


class LitSheet(ThreeDScene):
    """A translucent sheet over an opaque ground, both lit by the soft light;
    a translucent stroke and translucent glyphs placed in space, each rising
    through the sheet; a label and a translucent bar fixed in frame over it.
    ``parts`` names what the scene adds, so its twins leave parts out.
    """

    parts = ("ground", "sheet", "stroke", "glyphs", "overlay")

    def construct(self):
        self.set_camera_orientation(phi=0 * DEGREES, theta=-90 * DEGREES)
        self.camera.light_source.move_to(np.array(LIGHT))
        if "ground" in self.parts:
            ground = Square(side_length=30, fill_color=GROUND, fill_opacity=1.0)
            ground.set_stroke(width=0).move_to(np.array(GROUND_CENTRE))
            self.add(ground.set_shade_in_3d(True))
        if "sheet" in self.parts:
            self.add(
                Surface(
                    lambda u, v: np.array([u, v, 0.0]),
                    u_range=[-HALF, HALF],
                    v_range=[-HALF, HALF],
                    resolution=(1, 1),
                    checkerboard_colors=False,
                    fill_color=SHEET,
                    fill_opacity=SHEET_OPACITY,
                    stroke_width=0,
                )
            )
        if "stroke" in self.parts:
            self.add(
                Line(
                    [-4.0, STROKE_Y, -1.0],
                    [4.0, STROKE_Y, 1.0],
                    color=STROKE,
                    stroke_width=24,
                    stroke_opacity=STROKE_OPACITY,
                )
            )
        if "glyphs" in self.parts:
            glyphs = Text("MWM", font_size=144, color=GLYPH, fill_opacity=GLYPH_OPACITY)
            glyphs.set(width=4.0).rotate(30 * DEGREES, axis=UP)
            self.add(glyphs.move_to(np.array([0.0, GLYPH_Y, 0.0])))
        if "overlay" in self.parts:
            bar = Rectangle(
                width=BAR_SIZE[0],
                height=BAR_SIZE[1],
                fill_color=BAR,
                fill_opacity=BAR_OPACITY,
                stroke_width=0,
            ).move_to(np.array([*BAR_CENTRE, 0.0]))
            label = Text("Fixed", font_size=72, color=LABEL)
            label.move_to(np.array([*LABEL_CENTRE, 0.0]))
            self.add_fixed_in_frame_mobjects(bar, label)
        self.wait(1 / FPS)


def _twin(*parts: str) -> type:
    return type(f"LitSheet_{'_'.join(parts)}", (LitSheet,), {"parts": parts})


_FRAMES: dict[tuple[str, ...], np.ndarray] = {}


def _frame(*parts: str) -> np.ndarray:
    """The one frame of the scene with ``parts``, drawn as a render draws it."""
    if parts not in _FRAMES:
        _, frames = render(
            _twin(*parts),
            FPS,
            draw_path="core",
            pixel_width=WIDTH,
            pixel_height=HEIGHT,
        )
        assert len(frames) == 1
        _FRAMES[parts] = frames[0].astype(np.int64)
    return _FRAMES[parts]


# The contract's arithmetic, written out from what it states.


def _decode(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else math.pow((c + 0.055) / 1.055, 2.4)


def _encode_exact(v: float) -> float:
    return 12.92 * v if v <= 0.0031308 else 1.055 * math.pow(v, 1 / 2.4) - 0.055


_STEPS = 4096
_TABLE = [_encode_exact(i / _STEPS) for i in range(_STEPS + 1)]


def _encode(v: float) -> float:
    """sRGB's encoding as the core reads it, from a table at 4096 steps."""
    at = min(max(v, 0.0), 1.0) * _STEPS
    i = min(int(at), _STEPS - 1)
    return _TABLE[i] + (_TABLE[i + 1] - _TABLE[i]) * (at - i)


def _share(point, normal, ambient: float = 0.5, wrap: float = 1.0) -> float:
    """The soft light's share at ``point`` facing ``normal`` (turned to the
    eye), lit from ``LIGHT``: an ambient floor under a wrapped diffuse term.
    """
    to_eye = [e - p for e, p in zip(EYE, point, strict=True)]
    if sum(n * t for n, t in zip(normal, to_eye, strict=True)) < 0:
        normal = [-n for n in normal]
    to_light = [s - p for s, p in zip(LIGHT, point, strict=True)]
    norm = math.sqrt(sum(t * t for t in to_light))
    cos = sum(n * t / norm for n, t in zip(normal, to_light, strict=True))
    diffuse = max((cos + wrap) / (1 + wrap), 0.0)
    return ambient + (1 - ambient) * diffuse


def _rgb(hex_colour: str) -> list[float]:
    return [float(c) for c in ManimColor(hex_colour).to_rgb()]


def _lit(hex_colour: str, share: float) -> list[float]:
    """A colour lit in linear light: decoded, scaled, encoded."""
    return [_encode(_decode(c) * share) for c in _rgb(hex_colour)]


def _premultiply(rgb: list[float], alpha: float) -> np.ndarray:
    """A solid source as Cairo stores it: premultiplied to 16 bits, rounded,
    then truncated to 8.
    """
    short = lambda d: (int(min(max(d, 0.0), 1.0) * 65535 + 0.5)) >> 8  # noqa: E731
    return np.array([*(short(c * alpha) for c in rgb), short(alpha)], dtype=np.int64)


def _mul(a, b):
    t = a * b + 0x80
    return ((t >> 8) + t) >> 8


def _mul_7f(a, b):
    t = a * b + 0x7F
    return (t + (t >> 8)) >> 8


def _over(src, dst, coverage=255):
    """A premultiplied source over ``dst`` at ``coverage``, as Cairo's ARGB32
    surface composites it: scaled by the coverage, laid over, saturating.
    """
    src = np.asarray(src, dtype=np.int64)
    if coverage != 255:
        src = _mul(src, coverage)
    return np.minimum(src + _mul(np.asarray(dst), 255 - src[..., 3:4]), 255)


def _lerp(src, dst, coverage):
    """An opaque source interpolated toward ``dst`` by ``coverage``, as
    Cairo's span compositor fills with one.
    """
    return np.minimum(
        _mul_7f(np.asarray(src), coverage) + _mul_7f(np.asarray(dst), 255 - coverage),
        255,
    )


GROUND_LIT = _premultiply(_lit(GROUND, _share(GROUND_CENTRE, (0, 0, 1))), 1.0)
#: Every corner of the sheet's face lies as far from the light.
SHEET_SHARE = _share((HALF, HALF, 0.0), (0, 0, 1))
SHEET_LIT = _premultiply(_lit(SHEET, SHEET_SHARE), SHEET_OPACITY)
SHEET_OVER_GROUND = _over(SHEET_LIT, GROUND_LIT)
STROKE_PAINT = _premultiply(_rgb(STROKE), STROKE_OPACITY)
GLYPH_PAINT = _premultiply(_rgb(GLYPH), GLYPH_OPACITY)


def _box(cx: float, cy: float, hx: float, hy: float, inset: int) -> np.ndarray:
    """The pixels of the scene box centred at ``(cx, cy)`` (at z = 0, where
    the projection's factor is 1), ``inset`` pixels in from its edges.
    """
    mask = np.zeros((HEIGHT, WIDTH), bool)
    x0 = round(WIDTH / 2 + (cx - hx) * SCALE) + inset
    x1 = round(WIDTH / 2 + (cx + hx) * SCALE) - inset
    y0 = round(HEIGHT / 2 - (cy + hy) * SCALE) + inset
    y1 = round(HEIGHT / 2 - (cy - hy) * SCALE) - inset
    mask[y0:y1, x0:x1] = True
    return mask


def _equal(frame: np.ndarray, colour: np.ndarray) -> np.ndarray:
    return np.all(frame == colour, axis=-1)


def test_a_shaded_face_is_lit_in_linear_light_and_a_translucent_one_blended_over_it():
    """The ground, a shaded square, takes one colour: its own decoded,
    scaled by the soft light's share at its centre, encoded. The sheet, a
    surface's face at half opacity, is lit the same way at its corners and
    laid over the ground as Cairo lays one premultiplied colour over
    another. The light scaling encoded values instead would land far off.
    """
    encoded = _premultiply([c * SHEET_SHARE for c in _rgb(SHEET)], SHEET_OPACITY)
    assert np.abs(encoded - SHEET_LIT).max() >= 8, "linear and encoded light differ"
    assert 0.6 < SHEET_SHARE < 0.75

    ground = _frame("ground")
    assert _equal(ground, GROUND_LIT).all(), np.unique(ground.reshape(-1, 4), axis=0)

    both = _frame("ground", "sheet")
    inside = _box(0, 0, HALF, HALF, 2)
    outside = ~_box(0, 0, HALF, HALF, -2)
    assert _equal(both[inside], SHEET_OVER_GROUND).all(), np.unique(
        both[inside], axis=0
    )
    assert _equal(both[outside], GROUND_LIT).all()


def _sides(column: int, margin: int) -> tuple[np.ndarray, np.ndarray]:
    left = np.zeros((HEIGHT, WIDTH), bool)
    left[:, : column - margin] = True
    right = np.zeros((HEIGHT, WIDTH), bool)
    right[:, column + margin :] = True
    return left, right


@pytest.mark.parametrize(
    ("part", "paint", "below"),
    [("stroke", STROKE_PAINT, "left"), ("glyphs", GLYPH_PAINT, "right")],
)
def test_a_translucent_path_in_space_crosses_a_translucent_surface_by_depth(
    part, paint, below
):
    """A stroke, and glyphs, placed in space and rising through the sheet
    are paths the transparent pass takes beside the sheet's face: where a
    pixel is wholly the path's (it covers it alone over the ground), the
    path lies under the sheet on one side of the crossing and over it on
    the other, each the encoded blend in that depth order.
    """
    under = _over(SHEET_LIT, _over(paint, GROUND_LIT))
    over = _over(paint, SHEET_OVER_GROUND)
    assert np.abs(under - over).max() > 4, "the two orders draw apart"

    alone = _equal(_frame("ground", part), _over(paint, GROUND_LIT))
    on_sheet = _equal(_frame("ground", "sheet"), SHEET_OVER_GROUND)
    drawn = _frame("ground", "sheet", "stroke", "glyphs")
    # The crossing lies over the scene's x = 0, at the frame's centre column.
    left, right = _sides(WIDTH // 2, 8)
    sides = {"left": left, "right": right}
    for side, want in ((below, under), (({"left", "right"} - {below}).pop(), over)):
        pixels = alone & on_sheet & sides[side]
        assert pixels.sum() > 300, (side, pixels.sum())
        assert _equal(drawn[pixels], want).all(), (
            side,
            np.unique(drawn[pixels], axis=0),
            want,
        )


def _paint_at_one_coverage(drawn, beneath, paint, opaque: bool) -> np.ndarray:
    """Whether each pixel is ``paint`` composited over ``beneath`` at one
    8-bit coverage, by either of Cairo's forms for it (interpolated, for an
    opaque source, or scaled and laid over).
    """
    found = np.zeros(len(drawn), bool)
    for coverage in range(1, 256):
        found |= _equal(drawn, _over(paint, beneath, coverage))
        if opaque:
            found |= _equal(drawn, _lerp(paint, beneath, coverage))
    return found


def test_the_overlay_is_cairo_s_blend_over_the_lit_frame():
    """A label and a translucent bar fixed in frame, drawn by Cairo over
    the core's soft-lit frame: inside the bar, the bar's colour laid over
    the frame beneath in encoded space; inside the label, its own colour;
    every pixel either changes, its edges included, its paint at one
    coverage over the pixel beneath.
    """
    beneath = _frame("ground", "sheet", "stroke", "glyphs")
    drawn = _frame(*LitSheet.parts)
    changed = np.any(drawn != beneath, axis=-1)
    bar_paint = _premultiply(_rgb(BAR), BAR_OPACITY)
    label_paint = _premultiply(_rgb(LABEL), 1.0)

    bar = _box(*BAR_CENTRE, BAR_SIZE[0] / 2, BAR_SIZE[1] / 2, 1)
    assert bar.sum() > 2000
    want = _over(bar_paint, beneath[bar])
    assert _equal(drawn[bar], want).all()
    assert np.abs(want - beneath[bar]).max() > 20, "the bar shows"

    around_bar = _box(*BAR_CENTRE, BAR_SIZE[0] / 2, BAR_SIZE[1] / 2, -1)
    label_area = _box(*LABEL_CENTRE, 1.6, 0.7, 0)
    assert not (changed & ~around_bar & ~label_area).any(), "nothing else changes"
    label = changed & label_area
    assert _equal(drawn[label], label_paint).sum() > 300, "the label's glyphs inside"
    assert _paint_at_one_coverage(
        drawn[label], beneath[label], label_paint, opaque=True
    ).all()
    edge = changed & around_bar & ~bar
    assert _paint_at_one_coverage(
        drawn[edge], beneath[edge], bar_paint, opaque=False
    ).all()
