"""The lint's codes: stable strings, append-only.

Each code has its severity (``error``, ``warning`` or ``note``), its
``class`` (the name a report gives its kind, as the exception names of the
checks the clearance family comes from), what it means, how to fix it, and
the fields its findings' ``detail`` may carry. A code is never renamed,
removed or given another meaning; new ones are appended. Thresholds are in
scene units of the home frame, with pixel forms stated at a picture 1080
pixels tall (:data:`THRESHOLD_HEIGHT`).

``render.unsupported`` and ``render.fallback`` are the drawing's codes,
here with the strings, severities and meanings the drawing gave them; the
Frame IR's own table re-exports them from here once both live in one tree.
The ``image.`` prefix is the image checks': codes under it that the
table does not hold are reserved for them.

A clearance finding of the temporal rules (:mod:`.watch`, :mod:`.departures`)
may carry ``clock_margin``: seconds past the duration that decided it (held
long enough, settled long enough), when that is less than a frame of the
render's grid, where an engine whose plays last whole frames can decide
otherwise.
"""

from __future__ import annotations

__all__ = [
    "CODES",
    "MOTION_REFERENCE_FPS",
    "REFERENCE_RESOLUTION",
    "RESERVED",
    "SEVERITIES",
    "THRESHOLD_HEIGHT",
    "UNEXEMPTED",
    "Code",
    "code",
]

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

#: The severities, gravest first. Only an ``error`` fails a report.
SEVERITIES = ("error", "warning", "note")

#: Code prefixes kept for checks to come.
RESERVED = ("image.",)

#: The picture height, in pixels, the table's pixel thresholds are stated
#: at; a rule scales them to the home frame.
THRESHOLD_HEIGHT = 1080
#: The picture every pixel threshold is measured on: production's delivery
#: size, 1080 pixels on its shorter side, so one reference pixel is the
#: home frame's shorter side over :data:`THRESHOLD_HEIGHT`. Deliberately not
#: the session's render size: a threshold must not move with the quality a
#: scene is rendered or linted at.
REFERENCE_RESOLUTION = (1920, THRESHOLD_HEIGHT)
#: The clock motion is measured on, in frames a second: a body's steps, its
#: travel and what a step across a cut may be within, read at the frames a
#: render shows at each of its instants. A 15 fps render shows every one, a
#: faster one is read at the frames it shows at them. Deliberately not the
#: render's rate: a verdict must not move with the rate a scene is rendered
#: or linted at.
MOTION_REFERENCE_FPS = 15


@dataclass(frozen=True)
class Code:
    """One lint code: its string, severity, class, meaning and fix, the
    names of the ``detail`` fields its findings may carry (besides
    ``folded``, which a report adds to any finding look-alikes fold into),
    whether look-alikes of it fold (a code whose every finding is an event
    of its own, at a time of its own, never does), and the severities below
    its own one of its findings may carry instead (``lowered``; any may be a
    note), where its rule says which of its findings are less sure.
    """

    code: str
    severity: str
    cls: str
    meaning: str
    fix: str
    detail: tuple[str, ...] = ()
    folds: bool = True
    lowered: tuple[str, ...] = ()


_CLEARANCE = "Clearance"

_TABLE = (
    Code(
        "clip.frame_edge",
        "error",
        _CLEARANCE,
        "a text's glyphs, or a shape that was wholly inside, run past the frame's edge",
        "Move or shrink it so it sits inside the frame with a margin, or give the"
        " layout room before it is placed.",
        ("edge", "past", "clock_margin"),
    ),
    Code(
        "overlap.text",
        "error",
        _CLEARANCE,
        "a text overlaps another text or a shape",
        "Move one of the two apart, or place one against the other with a gap.",
        ("overlap", "clock_margin"),
    ),
    Code(
        "gap.text",
        "error",
        _CLEARANCE,
        "two texts sit closer than the gap the scene declared for texts",
        "Widen the space between the two texts to the declared gap.",
        ("gap", "required", "clock_margin"),
    ),
    Code(
        "contact.held",
        "error",
        _CLEARANCE,
        "two things that are not text touch or overlap",
        "Move them apart, or declare the contact meant by exempting the pair.",
        ("gap", "required", "clock_margin"),
    ),
    Code(
        "occlusion.glyph",
        "error",
        _CLEARANCE,
        "something drawn after a text paints over its glyphs",
        "Draw the text after what covers it, raise it in the paint order, or move"
        " the covering shape off it.",
        ("covered", "clock_margin"),
        # A bare image's cover is a warning: CE's sweep never measured one,
        # so it never failed a render (:mod:`.rules._pairs`).
        lowered=("warning",),
    ),
    Code(
        "label.left_behind",
        "error",
        _CLEARANCE,
        "a label stays where its referent was after the referent moved away",
        "Move the label with its referent: carry it in the same animation, or"
        " place it from the referent's position each frame.",
        ("referent", "distance", "clock_margin"),
    ),
    Code(
        "axes.outside",
        "error",
        _CLEARANCE,
        "a point or mobject asserted to lie on the axes' plotted region lies outside it",
        "Keep the point within the axes' ranges: clamp it, widen the ranges, or"
        " stop drawing where it leaves them.",
        ("axes", "point"),
    ),
    Code(
        "replay.diverged",
        "error",
        "ReplayDiverged",
        "two executions of one source differ at an instant both evaluated (an"
        " error: what is shown may not be what was checked), or a play restored"
        " at a recorded instant differs from what was recorded there and was"
        " ticked instead (a note: the engine corrected itself)",
        "Make the scene deterministic: seed its random generators and keep the"
        " files it reads unchanged between runs.",
        ("kind", "play", "reason", "changed_inputs"),
    ),
    Code(
        "source.changed",
        "note",
        "SourceChanged",
        "the scene's source changed since its record was made, so the record"
        " is of a program the file no longer is",
        "Open the scene again to lint the source as it is now.",
    ),
    Code(
        "motion.jump",
        "warning",
        "MotionJump",
        "a body visible on both sides of the boundary between two plays is in"
        " another place after it, with nothing carrying it, while it moves on"
        " either side",
        "Animate the move, or fade the body out and in again if the cut is meant.",
        ("side", "distance", "from", "to", "boundary"),
        folds=False,
    ),
    Code(
        "render.unsupported",
        "error",
        "Unsupported",
        "a frame's description carries a record kind or feature bit the drawer"
        " does not know; the frame is refused, never drawn partly",
        "Draw the scene with Cairo, or leave out the feature the drawer does not know.",
        ("subject",),
    ),
    Code(
        "render.fallback",
        "warning",
        "RenderFallback",
        "a scene was drawn with Cairo because the Frame IR's path refused"
        " something in it (a camera class of the scene's own; for a 3D scene,"
        " anything the core refuses); the finding names the cause and its"
        " source line",
        "Use the engine's own camera classes and methods unchanged for the"
        " faster path.",
        ("camera", "cause", "methods", "where"),
    ),
    Code(
        "text.small",
        "note",
        "TextSmall",
        "a text is shorter than 20 pixels at 1080 pixels tall, hard to read",
        "Scale the text up, or give it a larger font size.",
        ("height_px",),
    ),
    Code(
        "render.numeric_policy",
        "warning",
        "NumericPolicy",
        "NumPy was imported before Arachne, so the numeric policy (NumPy's CPU"
        " features, one OpenBLAS kernel, one BLAS thread) could not be set; the"
        " finding names the arithmetic in force, whose last bits can differ"
        " from one CPU family to another",
        "Import arachne before NumPy and anything that imports it, or set the"
        " policy's variables in the environment the process starts with.",
    ),
)

#: The image checks' codes: a framed image (a group whose ``framed_image``
#: is True) held to its credit and its pixels, a retrieved image (one with
#: a sidecar) shown outside a frame, and a text over any picture held to
#: read against it. Pixel sizes are at :data:`THRESHOLD_HEIGHT`.
_IMAGE_TABLE = (
    Code(
        "image.credit",
        "error",
        _CLEARANCE,
        "a retrieved image is on screen without its credit line readable"
        " under it: the credit is removed, invisible, no longer under its"
        " image, cut by the frame or the camera's view, or under 14 pixels"
        " tall; or the image carries a sidecar and is shown outside a framed"
        " image. No exemption silences it",
        "Keep the credit where the framed image put it, at its size and in"
        " view, for as long as the image is on screen: move, scale or fade the"
        " framed image as a whole. Show a retrieved image in a framed image.",
        ("aspect", "height_px", "clock_margin"),
    ),
    Code(
        "image.upscaled",
        "error",
        _CLEARANCE,
        "an image is shown at more than 1.5 times its own pixels (those kept"
        " after any crop), so it reads soft",
        "Show it smaller, crop less, or use a larger rendition of the picture.",
        ("ratio", "clock_margin"),
    ),
    Code(
        "image.legibility",
        "warning",
        _CLEARANCE,
        "a text drawn over a picture does not read against it: a glyph at"
        " least 8 pixels tall stands under 3:1 (WCAG contrast, the median"
        " over its box) against what is laid behind it, the picture and any"
        " fill drawn between",
        "Back the text (a background rectangle, a halo or a panel under it),"
        " recolour it against the picture, or move it off the picture.",
        ("contrast", "height_px", "clock_margin"),
    ),
)

#: Codes no exemption silences, a scene's or the caller's.
UNEXEMPTED = frozenset({"image.credit"})

#: Every code, by its string, in the order they were added.
CODES: Mapping[str, Code] = MappingProxyType(
    {entry.code: entry for entry in (*_TABLE, *_IMAGE_TABLE)}
)


def code(name: str) -> Code:
    """The code ``name``; a :class:`KeyError` naming it for one the table
    does not hold, reserved ones included.
    """
    try:
        return CODES[name]
    except KeyError:
        reserved = name.startswith(RESERVED)
        why = "is reserved" if reserved else "is not a lint code"
        raise KeyError(f"{name!r} {why}") from None
