"""Text over a picture, held to read against it: ``image.legibility``.

A text's glyph is asked when a picture is drawn under it: an image leaf
drawn before the glyph whose box meets the glyph's ink box, the topmost of
those (a zoomed display on top leaves the glyph unasked, as do pixels the
picture's object will not give, :func:`~arachne.lint.framed.pixels_of`,
and a path the reader takes for a picture, which holds none).
What is laid behind the glyph is read at a grid of points across its ink
box: the picture's pixel there (mapped through the picture's corners, so a
turned or stretched picture is read where it shows each pixel) over the
background colour by the pixel's alpha (a picture's opacity is in its
alpha), then every fill drawn between the picture and the glyph that holds
the point, by its opacity, a text's own background rectangle among them.
The glyph's colour, over that by the glyph's own opacity, is held to each
point by WCAG's contrast ratio; the median over the points is the glyph's.

A text fails over a picture when any of its glyphs :data:`MIN_HEIGHT_PX`
tall or more (at :data:`~arachne.lint.codes.THRESHOLD_HEIGHT` rows) stands
under :data:`FLOOR` there; the finding names the text and the picture (its
framed image's panel, or the bare image), and gives the worst glyph's
contrast and height. A text whose halo masks (as a stroke under it is
masked, :func:`~._pairs.haloed`) reads as backed. Under a ThreeDCamera
only a text and a picture fixed in the frame are asked. A bare exemption
naming the text or the picture excuses it.

The picture under a picture is not read: what shows through a transparent
pixel is taken to be the background.
"""

from __future__ import annotations

__all__ = ["FLOOR", "MIN_HEIGHT_PX", "legibility", "legibility_findings"]

from collections.abc import Iterable
from fractions import Fraction
from typing import Any

import numpy as np

from ..findings import Finding
from ..parts import Box, Leaf, Part, Parts
from ._excuse import muted
from ._pairs import haloed
from ._rule import Terms
from ._units import Measured, measured_units
from .images import _asked, _pixels

#: WCAG's contrast floor for large text, which every label in a video is.
FLOOR = 3.0
#: A glyph shorter than this many reference pixels is not asked.
MIN_HEIGHT_PX = 8.0
#: Points read across a glyph's ink box, per side.
SAMPLES = 12

Key = tuple[str, str, str]


def legibility_findings(parts: Parts, terms: Terms) -> list[Finding]:
    """Every text that does not read over a picture at ``parts``' instant."""
    return [finding for _, finding in legibility(parts, terms)]


def legibility(
    parts: Parts, terms: Terms, *, among: Iterable[Measured] | None = None
) -> list[tuple[Key, Finding]]:
    """:func:`legibility_findings`, each keyed by its text and its picture,
    for the texts of the units ``among`` names when given.
    """
    # Every image drawn, a zoomed display (which has no picture) among them:
    # one on top of a glyph leaves it unasked.
    images = [
        leaf
        for part in parts.parts
        for leaf in part.leaves
        if leaf.draw == "image" and _asked(parts, (leaf,))
    ]
    if not images:
        return []
    by_id = {u.id: u for u in measured_units(parts)}
    asked = None if among is None else {u.id for u in among}
    fills = [
        leaf
        for part in parts.parts
        for leaf in part.leaves
        if leaf.fill_color is not None and leaf.fill_opacity > 0
    ]
    rows = _pixels(parts)
    found: list[tuple[Key, Finding]] = []
    # A text as drawn (its part), whichever unit holds it: a text grouped
    # with its own picture is read too.
    for text in parts.parts:
        if text.kind != "text":
            continue
        glyphs = [leaf for leaf in text.leaves if not leaf.plate]
        holder = by_id.get(glyphs[0].unit.id) if glyphs and glyphs[0].unit else None
        if holder is None or (asked is not None and holder.id not in asked):
            continue
        if muted(terms.exempt, holder) or not _asked(parts, text.leaves):
            continue
        if haloed(parts, glyphs):
            continue
        worst: dict[str, tuple[float, float, Leaf]] = {}
        for glyph in glyphs:
            height = (glyph.ink_box[3] - glyph.ink_box[1]) * rows
            if height < MIN_HEIGHT_PX or glyph.fill_color is None:
                continue
            under = [
                leaf
                for leaf in images
                if leaf.order < glyph.order and _meets(leaf.screen_box, glyph.ink_box)
            ]
            if not under:
                continue
            picture = max(under, key=lambda leaf: leaf.order)
            contrast = _contrast(picture, glyph, fills)
            if contrast is None or contrast >= FLOOR:
                continue
            held = worst.get(picture.id)
            if held is None or contrast < held[0]:
                worst[picture.id] = (contrast, height, picture)
        for contrast, height, picture in worst.values():
            # The picture as a finding names it: its framed image's panel,
            # or the bare image.
            shown = by_id.get(picture.unit.id) if picture.unit is not None else None
            if shown is None or muted(terms.exempt, shown):
                continue
            key = ("image.legibility", text.id, shown.id)
            finding = _finding(parts, text, shown, contrast, height)
            found.append((key, finding))
    return found


def _contrast(picture: Leaf, glyph: Leaf, fills: list[Leaf]) -> float | None:
    """The median contrast of ``glyph`` against what is laid behind it
    over ``picture``; ``None`` where the picture shows none of its box or
    gives no pixels.
    """
    shown = picture.picture
    assert glyph.fill_color is not None
    if shown is None:
        return None
    pixels = shown.pixels()
    if pixels is None or len(picture.points) < 3:
        return None
    points = _grid(glyph.ink_box)
    at = _pixel_at(picture.points, pixels.shape, points)
    if at is None:
        return None
    rows, cols, keep = at
    if not keep.any():
        return None
    points, rows, cols = points[keep], rows[keep], cols[keep]
    sampled = pixels[rows, cols].astype(float) / 255.0
    alpha = sampled[:, 3:4] if pixels.shape[2] == 4 else np.ones((len(sampled), 1))
    behind = sampled[:, :3] * alpha + np.asarray(shown.ground) * (1 - alpha)
    for leaf in fills:
        if not picture.order < leaf.order < glyph.order:
            continue
        if not _meets(leaf.ink_box, glyph.ink_box):
            continue
        holds = _holds(leaf, points)
        if not holds.any():
            continue
        assert leaf.fill_color is not None
        laid = np.asarray(leaf.fill_color) * leaf.fill_opacity + behind * (
            1 - leaf.fill_opacity
        )
        behind = np.where(holds[:, None], laid, behind)
    ink = np.asarray(glyph.fill_color) * glyph.fill_opacity + behind * (
        1 - glyph.fill_opacity
    )
    return float(np.median(_ratio(_luminance(ink), _luminance(behind))))


def _grid(box: Box) -> np.ndarray:
    """``SAMPLES`` by ``SAMPLES`` points at the centres of a grid over ``box``."""
    x0, y0, x1, y1 = box
    u = (np.arange(SAMPLES) + 0.5) / SAMPLES
    xs, ys = np.meshgrid(x0 + u * (x1 - x0), y0 + u * (y1 - y0))
    return np.stack([xs.ravel(), ys.ravel()], axis=1)


def _pixel_at(
    corners: np.ndarray, shape: tuple[int, ...], points: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """The row and column of the pixel a picture with ``corners`` (its
    top-left, top-right and bottom-left first, on the screen) shows at each
    of ``points``, and which of them it covers; ``None`` for a picture
    drawn flat to a line.
    """
    origin = corners[0, :2]
    across = corners[1, :2] - origin
    down = corners[2, :2] - origin
    basis = np.column_stack([across, down])
    if abs(np.linalg.det(basis)) < 1e-12:
        return None
    s, t = np.linalg.solve(basis, (points - origin).T)
    keep = (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    height, width = shape[0], shape[1]
    cols = np.clip((s * width).astype(int), 0, width - 1)
    rows = np.clip((t * height).astype(int), 0, height - 1)
    return rows, cols, keep


def _holds(leaf: Leaf, points: np.ndarray) -> np.ndarray:
    """Which of ``points`` the filled path ``leaf`` covers (even-odd)."""
    outline = leaf.outline()
    if outline is None:
        return np.zeros(len(points), dtype=bool)
    starts = outline[:, :-1].reshape(-1, 2)
    ends = outline[:, 1:].reshape(-1, 2)
    x, y = points[:, 0:1], points[:, 1:2]
    (ax, ay), (bx, by) = starts.T[:, None], ends.T[:, None]
    straddles = (ay > y) != (by > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = ax + (y - ay) * (bx - ax) / (by - ay)
    crossings = np.sum(straddles & (x < cross), axis=1)
    return crossings % 2 == 1


def _luminance(rgb: np.ndarray) -> np.ndarray:
    """WCAG's relative luminance of sRGB colours (0 to 1)."""
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    return linear @ np.array([0.2126, 0.7152, 0.0722])


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (np.maximum(a, b) + 0.05) / (np.minimum(a, b) + 0.05)


def _meets(a: Box, b: Box) -> bool:
    return a[0] <= b[2] and b[0] <= a[2] and a[1] <= b[3] and b[1] <= a[3]


def _finding(
    parts: Parts, text: Part, picture: Measured, contrast: float, height: float
) -> Finding:
    t = Fraction(parts.t)
    said = text.text or text.type
    detail: dict[str, Any] = {
        "contrast": round(contrast, 2),
        "height_px": round(height, 1),
    }
    return Finding(
        "image.legibility",
        t,
        t,
        (text.as_object(parts), picture.object),
        message=(
            f"text {said!r} over {picture.unit.type} does not read: a glyph"
            f" {height:.0f} px tall stands {contrast:.2f}:1 against the picture"
            f" behind it, under the {FLOOR:g}:1 a label needs. Back it (a"
            " background rectangle, a halo, a panel), recolour it, or move it"
            " off the picture."
        ),
        detail=detail,
    )
