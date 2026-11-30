"""Text over a picture, held to read against it: ``image.legibility``.

A text's glyph is asked when a picture is drawn under it. What is laid
behind the glyph is read at a grid of points across its ink box: every
picture and every filled path drawn before the glyph, in paint order, over
the background colour (:meth:`._picture.Sampler.behind`). A picture lays
its pixel at a point inside its corners (mapped through them, so a turned
or stretched picture is read where it shows each pixel) by the pixel's
alpha, which holds the picture's opacity; a fill lays its colour where its
outline holds the point, by its opacity, a text's own background rectangle
among them. A point is read only where a picture shows and what lies there
is known: under a layer whose colour is not read (a zoomed display, a
picture whose pixels its object will not give,
:func:`~arachne.lint.framed.pixels_of`, a gradient) a point is skipped,
unless something opaque and known lies over it. A text whose halo masks
(:func:`~._pairs.haloed`) lays the halo's colour behind its glyphs, over
all of that. The glyph's colour, over that by its own opacity, is held to
each point by WCAG's contrast ratio; the median over the points is the
glyph's.

A text fails over a picture when any of its glyphs :data:`MIN_HEIGHT_PX`
tall or more (at :data:`~arachne.lint.codes.THRESHOLD_HEIGHT` rows) stands
under :data:`FLOOR` there; the finding names the text and the picture on
top at most of the glyph's points (its framed image's panel, or the bare
image), and gives the worst glyph's contrast and height. Under a
ThreeDCamera only a text and a picture fixed in the frame are asked. A
bare exemption naming the text or the picture excuses it.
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
from ._picture import Sampler, grid
from ._rule import Terms
from ._units import Measured, measured_units
from .images import _asked, _pixels

#: WCAG's contrast floor for large text, which every label in a video is.
FLOOR = 3.0
#: A glyph shorter than this many reference pixels is not asked.
MIN_HEIGHT_PX = 8.0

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
    # The pictures asked: under a ThreeDCamera only those fixed in the frame.
    # A projected one still lays paint behind a glyph.
    images = [
        leaf
        for part in parts.parts
        for leaf in part.leaves
        if leaf.draw == "image" and _asked(parts, (leaf,))
    ]
    if not images:
        return []
    asked_pictures = {id(leaf) for leaf in images}
    by_id = {u.id: u for u in measured_units(parts)}
    asked = None if among is None else {u.id for u in among}
    ground = next(
        (leaf.picture.ground for leaf in images if leaf.picture is not None),
        (0.0, 0.0, 0.0),
    )
    # Every picture and every filled path, in paint order: what may lie
    # behind a glyph.
    layers = sorted(
        (
            leaf
            for part in parts.parts
            for leaf in part.leaves
            if leaf.draw == "image" or (leaf.draw == "path" and leaf.fill_opacity > 0)
        ),
        key=lambda leaf: leaf.order,
    )
    sampler = Sampler()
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
        own = {id(leaf) for leaf in glyphs}
        halo = haloed(parts, glyphs)
        worst: dict[str, tuple[float, float]] = {}
        for glyph in glyphs:
            height = (glyph.ink_box[3] - glyph.ink_box[1]) * rows
            if height < MIN_HEIGHT_PX or glyph.fill_color is None:
                continue
            if glyph.fill_opacity <= 0:
                continue  # an outlined glyph: its fill lays nothing to read
            if halo and glyph.halo_color is None:
                continue
            under = [
                leaf
                for leaf in layers
                if leaf.order < glyph.order
                and id(leaf) not in own
                and _meets(leaf.screen_box, glyph.ink_box)
            ]
            if not any(id(leaf) in asked_pictures for leaf in under):
                continue
            read = _contrast(sampler, glyph, under, ground, halo, asked_pictures)
            if read is None:
                continue
            contrast, picture = read
            if contrast >= FLOOR:
                continue
            shown = by_id.get(picture.unit.id) if picture.unit is not None else None
            if shown is None:
                continue
            held = worst.get(shown.id)
            if held is None or contrast < held[0]:
                worst[shown.id] = (contrast, height)
        for shown_id, (contrast, height) in worst.items():
            # The picture as a finding names it: its framed image's panel,
            # or the bare image.
            shown = by_id[shown_id]
            if muted(terms.exempt, shown):
                continue
            key = ("image.legibility", text.id, shown.id)
            found.append((key, _finding(parts, text, shown, contrast, height)))
    return found


def _contrast(
    sampler: Sampler,
    glyph: Leaf,
    under: list[Leaf],
    ground: tuple[float, float, float],
    halo: bool,
    asked: set[int],
) -> tuple[float, Leaf] | None:
    """The median contrast of ``glyph`` against what ``under`` lays behind
    it where a picture shows and what lies there is known, and the picture
    on top at most of those points; ``None`` where there are none.
    """
    assert glyph.fill_color is not None
    points = grid(glyph.ink_box)
    behind = sampler.behind(points, under, ground, asked)
    keep = behind.pictured & behind.known
    if not keep.any():
        return None
    colour = behind.colour[keep]
    if halo:
        # A halo that masks lies behind the glyph in its own colour.
        assert glyph.halo_color is not None
        alpha = glyph.halo_opacity
        colour = np.asarray(glyph.halo_color) * alpha + colour * (1 - alpha)
    ink = np.asarray(glyph.fill_color) * glyph.fill_opacity + colour * (
        1 - glyph.fill_opacity
    )
    tops = behind.top[keep]
    picture = under[int(np.bincount(tops[tops >= 0]).argmax())]
    return float(np.median(_ratio(_luminance(ink), _luminance(colour)))), picture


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
