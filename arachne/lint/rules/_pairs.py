"""Every two units on screen at an instant, measured against each other.

What a pair is held to: :attr:`Terms.pad` (they must not touch), and two
texts the declared ``text_gap`` when there is one. A ring drawn around some
but not all of a text's glyphs is that text's own annotation, held only to
touching. A pair is measured as the two are drawn:

- two texts box against box (crowding is a whole-label question);
- a text against a filled shape, each glyph's box against each of the
  shape's leaves' boxes, so a ring between glyphs, or a word in the gap
  between two tiles of one group, reads clear;
- a text against a stroke, the stroke's points against each glyph's ink
  (its outline filled by nonzero winding, plus the stroke the glyph itself
  is drawn with), wherever a point comes within :data:`INK_NEAR` of the
  glyph's box; further off, the box decides;
- a stroke against a filled shape, its points against the shape's leaves'
  boxes; two strokes, point against point.

Pairs built to touch are let pass: two pieces of one top-level mobject;
an axis's line or ticks against anything but text; a grid against anything
but text drawn after it (content on its background); a point-sized marker
against a stroke, or another marker; a stroke touching only at its own
ends (unless the other is text or axis furniture); two strokes drawn along
each other, or a stroke along a filled shape's own outline; an
annotation's leader landing on the object its declared anchor belongs to
as the frame holds it (:attr:`~arachne.lint.parts.Parts.landings`),
crossing that object's outline nowhere but at its landing; a text drawn
over a framed image's panel, a label on the picture; and anything with a
bare image, which is asked only whether it is painted over a text: where
its pixels lay paint over the text's glyphs.

A contact that overlaps (a stroke whose centre line enters a glyph's ink,
or anything else past touching) between a text and something drawn after
its glyphs is ``occlusion.glyph``: a scene's pair does not excuse it, a
bare exemption does. Any other contact is ``overlap.text`` when a text is
in it (``gap.text`` when two texts merely sit closer than the declared gap)
and ``contact.held`` when none is.

Under a ThreeDCamera a pair is measured as projected, and a projected
overlap is a contact only where neither lies wholly in front of the other.
One lies wholly in front of the other when, at the instant sampled, the two
depth ranges along the camera's view direction (each the least and
greatest depth of all its points, every leaf of both projected) are
disjoint by more than :data:`DEPTH_APART`, and the nearer one is painted
after the farther one. It is then layered over the other, as a 3D picture
layers what is nearer, and the pair is no ``contact.held``. A pair whose
depth ranges overlap or come closer than that, or whose paint order puts
the farther one over the nearer one, is measured as any other. A pair with
a text in it never layers, on either side: a text touching a shape, or
another text, crowds it on screen whatever lies in front, as in a flat
picture, so it is still ``overlap.text`` or ``gap.text``, and a text drawn
under something in front of it still ``occlusion.glyph``.

A sweep at the frame a scene closes on asks every contact. In a frame the
scene moves on from (``Terms.mid_scene``) three contacts a viewer reads
clean are let pass: a text laid on a filled shape; a text over a stroke
inside a halo of its own wide and opaque enough to mask it; and a text over
a stroke that a wholly opaque filled shape, drawn between the two, hides
wherever the stroke meets the glyphs (a card the text sits on; never the
text's own background rectangle, which is part of the text).
"""

from __future__ import annotations

__all__ = ["pair_findings"]

import itertools
import math
from collections.abc import Container, Iterable
from fractions import Fraction

import numpy as np

from ..findings import Finding
from ..parts import Box, Leaf, Parts
from ._excuse import muted, paired
from ._geometry import (
    SAMPLE_STEP,
    box_gap,
    closest,
    least_box_gap,
    nearest,
    outline_edges,
    signed_to_box,
    signed_to_outline,
    stroke_samples,
    within,
)
from ._picture import paints_over
from ._rule import Terms
from ._units import Measured, measured_units

#: A shortfall under this is noise: under a pixel at any size.
NOISE = 0.005
#: A stroke point this near a glyph's box is held to the glyph's ink.
INK_NEAR = 0.3
#: How far from a stroke's ends a contact may lie and be its landing.
END_REACH = 0.25
#: The share of one stroke on another that makes it an overlay.
ALONG = 0.6
#: Points each stroke is thinned to when two strokes are compared along.
_ALONG_POINTS = 400
#: A background stroke this wide (before the camera scales it) and this
#: opaque on every glyph masks a stroke under the text.
HALO_WIDTH = 3.0
HALO_OPACITY = 0.9
#: A filled shape this opaque (by its fill's first row) in every leaf
#: hides a stroke drawn under it.
HIDING_OPACITY = 1.0
#: How much nearer the camera (scene units along a ThreeDCamera's axis) all
#: of one thing lies than all of another for it to lie wholly in front: past
#: rounding, so two things in one plane never do.
DEPTH_APART = NOISE


def pair_findings(
    parts: Parts,
    terms: Terms,
    *,
    among: Iterable[Measured] | None = None,
    focus: Container[str] | None = None,
    text_only: bool = False,
) -> list[Finding]:
    """The contacts and covered texts among the units on screen at
    ``parts``' instant: of those ``among`` names when given (a hold
    watch's, less what is leaving), only the pairs with a unit ``focus``
    names (by id) when given, and only those with a text in them with
    ``text_only``.
    """
    pool = measured_units(parts) if among is None else among
    units = [u for u in pool if u.on(parts.frame)]
    found: list[Finding] = []
    for a, b in itertools.combinations(units, 2):
        if focus is not None and a.id not in focus and b.id not in focus:
            continue
        if text_only and not (a.text or b.text):
            continue
        finding = _pair(parts, units, terms, a, b)
        if finding is not None:
            found.append(finding)
    return found


def _pair(
    parts: Parts, units: list[Measured], terms: Terms, a: Measured, b: Measured
) -> Finding | None:
    required = terms.pad
    if terms.text_gap is not None and a.text and b.text:
        required = max(required, terms.text_gap)
    if _annotates(a, b) or _annotates(b, a):
        required = NOISE
    if box_gap(a.outer, b.outer) >= required or _built_to_touch(a, b):
        return None
    bare = muted(terms.exempt, a) or muted(terms.exempt, b)
    excused = bare or paired(terms.exempt, a, b)
    if excused and (a.text == b.text or bare):
        return None
    measured = _measure(a, b)
    if required - measured < NOISE:
        return None
    if _lands(a, b, required) or _along(a, b, required) or _lands_declared(parts, a, b):
        return None
    stroke = _inked_stroke(a, b)
    if stroke is None:
        depth = -measured
        overlaps = depth > NOISE
    else:
        # Held to glyph ink from its centre line, a stroke covers a glyph once
        # that line enters the ink; its paint then lies half its width deeper.
        depth = stroke.reach - measured
        overlaps = measured < 0
    covered = _covering(a, b) if overlaps else None
    if covered is not None and covered[1].bare and not _painted_over(*covered):
        covered = None
    if covered is not None:
        text, over = covered
        return _finding(
            parts,
            "occlusion.glyph",
            (text, over),
            f"text {text.object.label_or_text!r} is drawn under"
            f" {_called(over)}, which lies over its glyphs by {depth:.3f} units.",
            {"covered": round(depth, 4)},
        )
    if excused or _layered(a, b) or _reads_clean(parts, units, terms, a, b, required):
        return None
    if _over_a_panel(a, b) or a.bare or b.bare:
        return None
    shown = f"{_called(a)} and {_called(b)}"
    if not (a.text or b.text):
        return _finding(
            parts,
            "contact.held",
            (a, b),
            f"{shown} touch: {measured:.3f} units apart, against {required:.3f}.",
            {"gap": round(measured, 4), "required": round(required, 4)},
        )
    if a.text and b.text and measured > 0:
        return _finding(
            parts,
            "gap.text",
            (a, b),
            f"{shown} sit {measured:.3f} units apart, closer than the"
            f" {required:.3f} declared for texts.",
            {"gap": round(measured, 4), "required": round(required, 4)},
        )
    return _finding(
        parts,
        "overlap.text",
        (a, b),
        f"{shown} touch: {measured:.3f} units apart, against {required:.3f}.",
        {"overlap": round(-measured, 4)},
    )


def _finding(
    parts: Parts,
    code: str,
    units: tuple[Measured, Measured],
    message: str,
    detail: dict[str, float],
) -> Finding:
    t = Fraction(parts.t)
    return Finding(
        code, t, t, tuple(u.object for u in units), message=message, detail=detail
    )


def _called(unit: Measured) -> str:
    said = unit.object.label_or_text
    return f"{unit.unit.type} {said!r}" if said else unit.unit.type


# Measuring ---------------------------------------------------------------


def _measure(a: Measured, b: Measured) -> float:
    """How far apart ``a`` and ``b`` are; at or below zero, touching."""
    if a.region and b.region:
        if a.text and b.text:
            return box_gap(a.outer, b.outer)
        return least_box_gap(a.boxes, b.boxes)
    for region, path in ((a, b), (b, a)):
        if region.region:
            if region.text:
                return _from_glyphs(path.points, region)
            return min(float(signed_to_box(path.points, g).min()) for g in region.boxes)
    return closest(a.points, b.points)


def _from_glyphs(points: np.ndarray, text: Measured) -> float:
    """How far a stroke's points are from a text's glyph ink.

    A glyph's box, less the stroke the glyph is drawn with, is never
    further than its ink, so glyphs are taken nearest box first, and only
    points within :data:`INK_NEAR` of a box are traced to its ink.
    """
    if not len(points):
        return math.inf
    leaves = text.leaves
    reach = [leaf.line_width / 2 for leaf in leaves]
    to_box = [
        signed_to_box(points, leaf.screen_box) - r
        for leaf, r in zip(leaves, reach, strict=True)
    ]
    best = math.inf
    for index in sorted(range(len(leaves)), key=lambda i: float(to_box[i].min())):
        here = to_box[index]
        if float(here.min()) >= best:
            break
        edges = outline_edges(leaves[index])
        near = here < INK_NEAR
        if edges is not None and near.any():
            here = here.copy()
            here[near] = signed_to_outline(points[near], edges) - reach[index]
        best = min(best, float(here.min()))
    return best


def _annotates(path: Measured, text: Measured) -> bool:
    """A ring drawn around some, not all, of a text's glyphs."""
    if path.region or not text.text or not path.ring:
        return False
    inside = sum(within(leaf.screen_box, path.outer) for leaf in text.leaves)
    return 0 < inside < len(text.leaves)


def _built_to_touch(a: Measured, b: Measured) -> bool:
    if a.id == b.id or a.root == b.root:
        return True
    if a.marker and b.marker:
        return True
    for x, y in ((a, b), (b, a)):
        if x.structural and not y.text:
            return True
        if x.grid and not y.text and y.leaves[0].order > x.top:
            return True
        if x.marker and not y.region and not y.furniture:
            return True
    return False


def _lands(a: Measured, b: Measured, required: float) -> bool:
    """Every contact lies within :data:`END_REACH` of one stroke's ends."""
    for x, y in ((a, b), (b, a)):
        if x.region or y.text or y.furniture:
            continue
        gaps = (
            signed_to_box(x.points, y.outer)
            if y.region
            else nearest(x.points, y.points)
        )
        hits = x.points[gaps < required]
        if len(hits) and float(nearest(hits, x.ends).max()) <= END_REACH:
            return True
    return False


def _lands_declared(parts: Parts, a: Measured, b: Measured) -> bool:
    """One is a leader the frame declares and the other a piece of its
    anchor's object, and the leader meets that piece only to land: on an
    outline anchor it crosses the piece's outline only within
    :data:`END_REACH` of its end; on an inside one it crosses it at most
    once and ends inside its fill. A filled leaf's outline is closed and
    its inside wound as Cairo fills it. A leader starting inside a fill
    lands on nothing.
    """
    for leader, target in ((a, b), (b, a)):
        landing = next((x for x in parts.landings if x.leader == leader.id), None)
        if landing is None or target.id not in landing.target:
            continue
        if target.text or target.furniture or not leader.leaves:
            continue
        fills, strokes = _outlines(target)
        start = leader.leaves[0].points[0]
        end = leader.leaves[-1].points[-1]
        if _in_fill(start, fills):
            return False
        crossed = [
            place
            for leaf in leader.leaves
            for place in _crossings(stroke_samples(leaf), [*fills, *strokes])
        ]
        if landing.outline:
            return all(float(np.linalg.norm(p - end)) <= END_REACH for p in crossed)
        return len(crossed) <= 1 and (not fills or _in_fill(end, fills))
    return False


Edges = tuple[np.ndarray, np.ndarray]


def _outlines(unit: Measured) -> tuple[list[Edges], list[Edges]]:
    """A unit's outlines as edges ``(starts, ends)``: each filled leaf's
    closed, as its fill is (:func:`~._geometry.outline_edges`), and each
    other leaf's as its curves run.
    """
    fills: list[Edges] = []
    strokes: list[Edges] = []
    for leaf in unit.leaves:
        if leaf.first_fill_opacity > 0 and (ring := outline_edges(leaf)) is not None:
            fills.append(ring)
        elif (lines := leaf.outline()) is not None:
            strokes.append((lines[:, :-1].reshape(-1, 2), lines[:, 1:].reshape(-1, 2)))
    return fills, strokes


def _in_fill(point: np.ndarray, fills: list[Edges]) -> bool:
    """Whether ``point`` lies inside a fill, by its nonzero winding."""
    return any(float(signed_to_outline(point[None], ring)[0]) < 0 for ring in fills)


def _crossings(points: np.ndarray, outlines: list[Edges]) -> list[np.ndarray]:
    """Where the polyline ``points`` crosses ``outlines``, each place once."""
    found: list[np.ndarray] = []
    if not outlines:
        return found
    q = np.vstack([starts for starts, _ in outlines])
    s = np.vstack([ends for _, ends in outlines]) - q
    for p0, p1 in zip(points[:-1], points[1:], strict=True):
        r = p1 - p0
        across = r[0] * s[:, 1] - r[1] * s[:, 0]
        ok = np.abs(across) > 1e-12
        d = q - p0
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (d[:, 0] * s[:, 1] - d[:, 1] * s[:, 0]) / across
            v = (d[:, 0] * r[1] - d[:, 1] * r[0]) / across
        hit = ok & (u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)
        for place in p0 + np.outer(u[hit], r):
            if all(float(np.linalg.norm(place - seen)) > 1e-9 for seen in found):
                found.append(place)
    return found


def _along(a: Measured, b: Measured, required: float) -> bool:
    """Two strokes drawn along each other, or a stroke along a filled
    shape's own outline: an overlay.
    """
    if a.furniture or b.furniture:
        return False
    if a.region or b.region:
        return _rides_outline(a, b, required)
    if not len(a.points) or not len(b.points):
        return False
    thin_a = a.points[:: max(1, len(a.points) // _ALONG_POINTS)]
    thin_b = b.points[:: max(1, len(b.points) // _ALONG_POINTS)]
    share = max(
        float((nearest(thin_a, b.points) < required).mean()),
        float((nearest(thin_b, a.points) < required).mean()),
    )
    return share >= ALONG


def _rides_outline(a: Measured, b: Measured, required: float) -> bool:
    for path, region in ((a, b), (b, a)):
        if path.region or not region.region or region.text:
            continue
        short = path.points[signed_to_box(path.points, region.outer) < required]
        if not len(short):
            continue
        # The outline is sampled a step apart: a point on it may be that far
        # from the nearest sample.
        if float(nearest(short, region.points).max()) <= required + SAMPLE_STEP:
            return True
    return False


# Paint order -------------------------------------------------------------


def _inked_stroke(a: Measured, b: Measured) -> Measured | None:
    """The stroke of a stroke-and-text pair, which is held to glyph ink."""
    for path, text in ((a, b), (b, a)):
        if not path.region and text.text:
            return path
    return None


def _layered(a: Measured, b: Measured) -> bool:
    """Whether one lies wholly in front of the other: at the instant
    sampled, their depth ranges along the camera's view direction are
    disjoint by more than :data:`DEPTH_APART` (the farther one's nearest
    point lies further back than the nearer one's farthest point by more
    than that), and the nearer one is painted after the farther one, every
    leaf of it after every leaf of the other. It is then layered over the
    other, as a 3D picture layers what is nearer. Never a pair with a text
    in it, on either side: a text touching a shape crowds it on screen
    whatever lies in front. Never a pair with a leaf the camera does not
    project (no depth).
    """
    depth_a, depth_b = a.depth, b.depth
    if a.text or b.text or depth_a is None or depth_b is None:
        return False
    if depth_a[0] - depth_b[1] > DEPTH_APART:
        return a.leaves[0].order > b.top
    if depth_b[0] - depth_a[1] > DEPTH_APART:
        return b.leaves[0].order > a.top
    return False


def _over_a_panel(a: Measured, b: Measured) -> bool:
    """A text whose glyphs are drawn over a framed image's panel: a label on
    the picture, which passes (:mod:`arachne.lint.framed`).
    """
    for text, panel in ((a, b), (b, a)):
        if text.text and panel.unit.framed is not None:
            return text.glyph_top > panel.top
    return False


def _painted_over(text: Measured, image: Measured) -> bool:
    """Whether a bare image lays paint over any of the text's glyphs: its
    transparent pixels cover nothing (:func:`._picture.paints_over`).
    """
    boxes = [glyph.ink_box for glyph in text.glyphs]
    return any(paints_over(leaf, boxes) for leaf in image.leaves)


def _covering(a: Measured, b: Measured) -> tuple[Measured, Measured] | None:
    """``(text, what covers it)`` when a non-text is drawn after the
    text's glyphs.
    """
    for text, other in ((a, b), (b, a)):
        if text.text and not other.text and other.top > text.glyph_top:
            return text, other
    return None


# Contacts the frame shows clean --------------------------------------------


def _reads_clean(
    parts: Parts,
    units: list[Measured],
    terms: Terms,
    a: Measured,
    b: Measured,
    required: float,
) -> bool:
    if not terms.mid_scene or a.text == b.text:
        return False
    text, other = (a, b) if a.text else (b, a)
    if other.region:
        return True
    under = other.top < text.glyph_top
    return under and (_haloed(parts, text) or _hidden(units, text, other, required))


def _haloed(parts: Parts, text: Measured) -> bool:
    return haloed(parts, text.glyphs)


def haloed(parts: Parts, glyphs: Iterable[Leaf]) -> bool:
    """Whether every one of a text's ``glyphs`` carries a halo that masks:
    a background stroke :data:`HALO_WIDTH` wide (before the camera scales
    it) and :data:`HALO_OPACITY` opaque.
    """
    scale = (
        parts.view.cairo_line_width_multiple
        * parts.view.home_width
        / parts.view.frame_width
    )
    return all(
        leaf.halo_width / scale >= HALO_WIDTH - 1e-9
        and leaf.halo_opacity >= HALO_OPACITY
        for leaf in glyphs
    )


def _hidden(
    units: list[Measured], text: Measured, path: Measured, required: float
) -> bool:
    """Whether a wholly opaque filled shape, drawn after ``path`` and before
    the text's glyphs, hides every point where the path meets the text.
    """
    near = np.min([signed_to_box(path.points, box) for box in text.boxes], axis=0)
    hits = path.points[near < required]
    if not len(hits):
        return False
    return any(
        _covers(unit.leaves, hits)
        for unit in units
        if unit.region
        and not unit.text
        and path.top < unit.top < text.glyph_top
        and all(leaf.first_fill_opacity >= HIDING_OPACITY for leaf in unit.leaves)
    )


def _covers(plate: tuple[Leaf, ...], hits: np.ndarray) -> bool:
    covered = np.zeros(len(hits), dtype=bool)
    for leaf in plate:
        todo = ~covered & _in_box(hits, leaf.screen_box)
        if not todo.any():
            continue
        edges = outline_edges(leaf)
        if edges is not None:
            covered[todo] = signed_to_outline(hits[todo], edges) < 0
    return bool(covered.all())


def _in_box(points: np.ndarray, box: Box) -> np.ndarray:
    return (
        (points[:, 0] >= box[0])
        & (points[:, 0] <= box[2])
        & (points[:, 1] >= box[1])
        & (points[:, 1] <= box[3])
    )
