"""The image checks: a framed image's panel at the frame's edge, its credit
held readable under it, its pixels not enlarged past what they hold, and a
retrieved image never shown outside a frame (:mod:`arachne.lint.framed`).

Everything is measured where the picture shows it, in home-frame units
(:mod:`arachne.lint.parts`), so a moving camera's view is the frame and its
zoom is in every size; pixel sizes are of a picture :data:`THRESHOLD_HEIGHT`
rows tall, whatever its shape (the reference checks count a portrait
frame's rows the same way). A framed image is read off its own members
(:class:`~arachne.lint.framed.Framed`): its panel is the box of its plate
while that shows, else of its image while that shows, and the same box
decides whether it is in the frame, fixed in it under a ThreeDCamera, or
leaving with the current play; its credit is read where the framed image
holds it and held to where its image is laid out, shown or not.

- ``clip.frame_edge``, a framed image's panel (its plate, else its image)
  running more than :data:`PANEL_EDGE_TOL` past an edge: a picture cut by
  the frame. A view zoomed in past the home frame crops the picture by
  design (a push-in), and a panel wholly outside a view away from home is
  the rest of the scene the camera left; neither is asked. A bare exemption
  excuses it.
- ``image.credit``, while the panel is in the frame: its credit
  ``removed`` (no longer one of its members, or out of the scene),
  ``invisible`` (it draws nothing), ``cropped`` (past the frame's edge, or
  the view's), ``detached`` (no longer from 0 to 1 margin under the bottom
  of its image, or of a caption drawn between them, and within the image's
  width plus a margin each side; one moved up into the image's bottom band
  is detached), or ``small`` (its tallest glyph under
  :data:`CREDIT_MIN_PX`); and a retrieved image shown outside a frame
  (``bare``). The margin scales with the image from the height it was built
  at. A credit the current play takes away is asked once it has gone. No
  exemption silences it.
- ``image.upscaled``: the image shown at more than :data:`UPSCALE_MAX`
  times the pixels it holds after any crop (its sidecar's ``pixel_size``,
  else its own). A bare exemption excuses it.

Under a ThreeDCamera only the fixed-in-frame layer is asked: a framed image
whose panel's source is fixed in the frame, a retrieved image that is. A picture the
camera projects is not in screen space, and none of this asks it.
"""

from __future__ import annotations

__all__ = [
    "CREDIT_MIN_PX",
    "PANEL_EDGE_TOL",
    "UPSCALE_MAX",
    "image_findings",
    "image_section",
    "panel_edges",
]

from collections.abc import Collection, Iterable
from fractions import Fraction
from typing import Any

from ..codes import THRESHOLD_HEIGHT
from ..findings import Finding, FindingObject
from ..framed import Framed
from ..parts import Box, Leaf, Parts
from ._excuse import muted
from ._rule import Terms
from ._units import Measured, measured_units

#: A credit's tallest glyph keeps this many pixels.
CREDIT_MIN_PX = 14
#: An image is never shown at more than this many times its own pixels.
UPSCALE_MAX = 1.5
#: How far a panel runs past an edge before the frame cuts it.
PANEL_EDGE_TOL = 0.05
#: A shortfall under this is noise, not a defect: under a pixel at any size.
NOISE = 0.005
#: How near a view's frame is to the home frame's size to be at it.
_HOME = 1e-3

#: A finding's key: its code, the stable id of what it names and its aspect.
Key = tuple[str, str, str]


def image_section(parts: Parts, terms: Terms) -> list[Finding]:
    """The closing sweep's image checks at ``parts``' instant: panels at the
    frame's edge and every image finding, under ``terms``' exemptions (none
    of which speaks for a credit).
    """
    return [
        *panel_edges(parts, terms),
        *(finding for _, finding in image_findings(parts, terms)),
    ]


def panel_edges(
    parts: Parts, terms: Terms, *, among: Iterable[Measured] | None = None
) -> list[Finding]:
    """The framed images' panels at ``parts``' instant (of those ``among``
    names, when given) that the frame's edge cuts.
    """
    view = parts.view
    if view.frame_width < view.home_width * (1 - _HOME):
        return []
    home = _at_home(parts)
    left, bottom, right, top = frame = parts.frame
    found = []
    for panel in measured_units(parts) if among is None else among:
        framed = panel.unit.framed
        if framed is None or framed.box is None or not _fixed(parts, framed):
            continue
        if muted(terms.exempt, panel) or (not home and not _meets(framed.box, frame)):
            continue
        x0, y0, x1, y1 = framed.box
        over = {
            "left": left - x0,
            "right": x1 - right,
            "bottom": bottom - y0,
            "top": y1 - top,
        }
        edge = max(over, key=lambda e: over[e])
        past = over[edge]
        if past <= PANEL_EDGE_TOL:
            continue
        found.append(
            _finding(
                parts,
                "clip.frame_edge",
                panel.object,
                f"{framed.name} is cut off by the frame's {edge} edge: its panel"
                f" runs {past:.3f} units ({round(past * _pixels(parts))} px) past"
                " it, so the viewer sees part of a picture. Move it inside or size"
                " it down; one parked off the frame on purpose is exempted.",
                {"edge": edge, "past": round(past, 4)},
            )
        )
    return found


def image_findings(
    parts: Parts, terms: Terms, *, going: Collection[str] = ()
) -> list[tuple[Key, Finding]]:
    """Every ``image.credit`` and ``image.upscaled`` at ``parts``' instant,
    each with its key, under ``terms``' exemptions; ``going`` holds the stable
    ids of what the current play takes away, which are not asked.
    """
    found: list[tuple[Key, Finding]] = []
    for panel in measured_units(parts):
        framed = panel.unit.framed
        if framed is None or framed.box is None or not _fixed(parts, framed):
            continue
        if panel.id in going or framed.source in going:
            continue
        if not _meets(framed.box, parts.frame):
            continue
        for aspect, finding in _credit(parts, panel, framed, going):
            found.append((("image.credit", panel.id, aspect), finding))
        upscaled = _upscaled(parts, panel, framed)
        if upscaled is not None and not muted(terms.exempt, panel):
            found.append((("image.upscaled", panel.id, "upscaled"), upscaled))
    for part in parts.parts:
        if part.kind != "image" or part.id in going:
            continue
        leaf = part.leaves[0]
        picture = leaf.picture
        if picture is None or not picture.retrieved or picture.framed:
            continue
        if not _asked(parts, part.leaves) or not _meets(part.screen_box, parts.frame):
            continue
        name = picture.name(part.type)
        found.append(
            (
                ("image.credit", part.id, "bare"),
                _finding(
                    parts,
                    "image.credit",
                    part.as_object(parts),
                    f"{name} is a retrieved image (it carries a sidecar) shown"
                    " outside a FramedImage, so no credit line is on screen. Put it"
                    " in a FramedImage(path), which reads the sidecar and shows its"
                    " credit under it.",
                    {"aspect": "bare"},
                ),
            )
        )
    return found


def _credit(
    parts: Parts, panel: Measured, framed: Framed, going: Collection[str]
) -> list[tuple[str, Finding]]:
    """``(aspect, finding)`` for a framed image's credit."""
    name = framed.name

    def finding(aspect: str, message: str, **detail: Any) -> tuple[str, Finding]:
        return aspect, _finding(
            parts, "image.credit", panel.object, message, {"aspect": aspect, **detail}
        )

    if framed.credit is not None and framed.credit in going:
        return []
    if not framed.credit_member or not framed.credit_shown:
        return [
            finding(
                "removed",
                f"{name} is on screen with its credit line removed, so who made the"
                " picture is not shown. Keep the credit in the frame for as long as"
                " the image is: fade or remove the framed image as a whole, never"
                " its credit alone.",
            )
        ]
    if not framed.credit_inks or framed.credit_box is None:
        return [
            finding(
                "invisible",
                f"{name}'s credit line is invisible (faded out, or at opacity zero)"
                " while the image is on screen. Keep it visible for as long as the"
                " image is: fade the framed image as a whole, never its credit"
                " alone.",
            )
        ]
    found = []
    left, bottom, right, top = parts.frame
    cx0, cy0, cx1, cy1 = framed.credit_box
    if not (
        left - PANEL_EDGE_TOL <= cx0
        and cx1 <= right + PANEL_EDGE_TOL
        and bottom - PANEL_EDGE_TOL <= cy0
        and cy1 <= top + PANEL_EDGE_TOL
    ):
        found.append(
            finding(
                "cropped",
                f"{name}: the credit has left the camera's view while its picture is"
                " on screen; push in less far, or toward the credit, so it stays in"
                " view."
                if not _at_home(parts)
                else f"{name}'s credit line runs past the edge of the frame while"
                " its picture is on screen, so who made it is cut off. Move or size"
                " the framed image so its credit is inside the frame; an exemption"
                " does not excuse a credit.",
            )
        )
    image = framed.image_box or framed.box
    assert image is not None
    ix0, iy0, ix1, iy1 = image
    margin = _margin(framed, image)
    bottom_edge = iy0
    if framed.caption_box is not None:
        px0, py0, px1, py1 = framed.caption_box
        if iy0 - margin - NOISE <= py1 <= iy0 + NOISE and px0 < ix1 and px1 > ix0:
            bottom_edge = py0  # the caption sits between them, as built
    gap = bottom_edge - cy1
    if not (
        -NOISE <= gap <= margin + NOISE
        and ix0 - margin - NOISE <= cx0
        and cx1 <= ix1 + margin + NOISE
    ):
        where = (
            f"{gap:.2f} units below the image"
            if gap > margin + NOISE
            else "over the picture"
            if gap < -NOISE
            else "beside it, out of its width"
        )
        found.append(
            finding(
                "detached",
                f"{name}'s credit line is no longer under its image: it sits {where},"
                " and a credit reads as the picture's only while it sits under it,"
                f" within one margin ({margin:.2f} units). Keep it where the framed"
                " image put it: move, scale or fade the whole group, never the credit"
                " alone.",
            )
        )
    height_px = framed.credit_tallest * _pixels(parts)
    if height_px < CREDIT_MIN_PX:
        found.append(
            finding(
                "small",
                f"{name}'s credit line is {height_px:.1f} px tall (its tallest glyph,"
                f" at {THRESHOLD_HEIGHT} rows), under the {CREDIT_MIN_PX} px a viewer"
                " can read: the picture is shown and who made it is not legible."
                " Scale the framed image up, or give it more of the frame; the"
                " credit's type size is fixed, so it shrinks only with the whole"
                " frame.",
                height_px=round(height_px, 2),
            )
        )
    return found


def _upscaled(parts: Parts, panel: Measured, framed: Framed) -> Finding | None:
    size = framed.pixel_size
    if framed.image_box is None or not framed.image_shows or size is None:
        return None
    x0, y0, x1, y1 = framed.image_box
    rows = _pixels(parts)
    ratio = max((x1 - x0) * rows / size[0], (y1 - y0) * rows / size[1])
    if ratio <= UPSCALE_MAX + 1e-9:
        return None
    return _finding(
        parts,
        "image.upscaled",
        panel.object,
        f"{framed.name} is shown {(y1 - y0) * rows:.0f} px tall (at"
        f" {THRESHOLD_HEIGHT} rows) from {size[1]} rows of its own pixels:"
        f" {ratio:.2f}x, past the {UPSCALE_MAX:g}x a still can be enlarged before"
        " it reads soft. Show it smaller, crop less, or use a larger rendition.",
        {"ratio": round(ratio, 4)},
    )


def _margin(framed: Framed, image: Box) -> float:
    """The framed image's margin where the picture is laid out: as built,
    scaled as its image has been since.
    """
    if framed.built_height is None:
        return framed.margin
    return framed.margin * (image[3] - image[1]) / framed.built_height


def _fixed(parts: Parts, framed: Framed) -> bool:
    """Whether a framed image is asked: anywhere but under a ThreeDCamera,
    where only one whose panel's source is fixed in the frame is.
    """
    return parts.view.camera != "three_d" or framed.source in parts.fixed


def _asked(parts: Parts, leaves: Iterable[Leaf]) -> bool:
    """Whether a picture of ``leaves`` is asked: anywhere but under a
    ThreeDCamera, where only one fixed in the frame is.
    """
    if parts.view.camera != "three_d":
        return True
    return any(leaf.id in parts.fixed for leaf in leaves)


def _at_home(parts: Parts) -> bool:
    view = parts.view
    x, y = view.frame_center[0], view.frame_center[1]
    return (
        abs(x) < _HOME
        and abs(y) < _HOME
        and abs(view.frame_width - view.home_width) < _HOME
    )


def _pixels(parts: Parts) -> float:
    """Reference pixels per home-frame unit: :data:`THRESHOLD_HEIGHT` rows
    over the frame's height, portrait or landscape, as the reference checks
    count them, so a size reads the same on both engines.
    """
    return THRESHOLD_HEIGHT / parts.view.home_height


def _meets(box: Box, frame: Box) -> bool:
    return (
        box[2] >= frame[0]
        and box[0] <= frame[2]
        and box[3] >= frame[1]
        and box[1] <= frame[3]
    )


def _finding(
    parts: Parts,
    code: str,
    subject: FindingObject,
    message: str,
    detail: dict[str, Any],
) -> Finding:
    t = Fraction(parts.t)
    return Finding(code, t, t, (subject,), message=message, detail=detail)
