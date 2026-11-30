"""Framed and retrieved images, as the lint's parts read them.

A *framed image* is a group that says it is one: its ``framed_image``
attribute is ``True``. It is recognised by that attribute, never by its
class, so a framed image any library builds is read alike. Its members are
named by attributes: ``image`` (the picture), ``plate`` (the panel behind
it, or ``None``), ``caption`` (or ``None``) and ``credit``, the credit line.
``sidecar`` is the picture's provenance (``credit_line``, and
``pixel_size``, ``[width, height]`` of the pixels kept after any crop);
``margin`` the gap it was built with between the image and what is under
it, and ``built_image_height`` the image's height then, by which the margin
scales as the group does. A plain :class:`~arachne.mobject.mobject.Group`
holding a framed image is opened, so the frame inside is still read.

A *retrieved image* is an image that carries provenance: a ``sidecar``
mapping of its own (a framed image gives its image one), or a file
``<path>.json`` beside the file it was loaded from.

A framed image's plate and image are one opaque panel; its caption and
credit are the texts they are (:mod:`.parts`). What the image checks read
of it, at the frame it is read in, is its :class:`Framed`, read off its own
members: the panel is the box of its plate while the plate shows, else of
its image while the image shows; the credit is held to where its image is
laid out, shown or not. Any other image is *bare*.

A zoomed display (an image of what another camera sees) is no picture: no
image check reads one, as a framed image's image or alone.
"""

from __future__ import annotations

__all__ = [
    "PANEL",
    "Framed",
    "Picture",
    "framed_member",
    "framed_of",
    "holds_framed",
    "in_panel",
    "is_framed",
    "is_display",
    "picture_of",
    "raster_shows",
    "raster_size",
    "spans",
    "pixels_of",
]

import os
from collections.abc import Callable, Container
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

if TYPE_CHECKING:
    from arachne.camera.projection import Box
    from arachne.mobject.mobject import Mobject

#: The attribute that makes a group a framed image.
MARKER = "framed_image"
#: The members of a framed image its panel is made of.
PANEL = ("plate", "image")


@dataclass(frozen=True)
class Framed:
    """A framed image as the frame holds it: ``name`` (the scene's name for
    it, else its type and its image's file), the stable ids of its image,
    plate, caption and credit while each is one of its members (``None``
    otherwise), whether its credit is one of its members and whether the
    scene holds it there, the margin it was built with and its image's
    height then, and the size in pixels of the picture it shows.

    Where its members are on the screen (home-frame units, as a leaf's
    boxes): ``source``, the stable id of what its panel is the box of (its
    plate while that shows, else its image while that shows; ``None`` when
    neither does), and ``box``, that box; ``image_box``, where its image is
    laid out, shown or not, and whether it shows (``image_shows``);
    ``caption_box``, its caption's while the caption shows; ``credit_box``
    and ``credit_tallest`` (its tallest glyph's height), and whether its
    credit shows (``credit_inks``).
    """

    name: str
    image: str | None
    plate: str | None
    caption: str | None
    credit: str | None
    credit_member: bool
    credit_shown: bool
    margin: float
    built_height: float | None
    pixel_size: tuple[int, int] | None
    source: str | None = None
    box: Box | None = None
    image_box: Box | None = None
    image_shows: bool = False
    caption_box: Box | None = None
    credit_box: Box | None = None
    credit_tallest: float = 0.0
    credit_inks: bool = False


class Measure(Protocol):
    """How the reader of a frame measures a member of a framed image."""

    def box(self, mob: Mobject) -> Box | None:
        """Where ``mob``'s family is laid out on the screen."""

    def tallest(self, mob: Mobject) -> float:
        """The height of the tallest member of ``mob``'s family there."""

    def inks(self, mob: Mobject) -> bool:
        """Whether ``mob``'s family lays any paint."""


@dataclass(frozen=True)
class Picture:
    """What an image leaf shows: the file it was loaded from (``None`` for
    pixels given as an array), whether it is retrieved (it carries a
    sidecar), whether a framed image holds it, the background colour (RGB,
    0 to 1) it is laid over, and its pixels as the frame held them
    (``raster``: rows from the top, :func:`pixels_of`). The raster is taken
    when the frame is read, never later from the object, which a recording
    moves on from, and only of a still image, whose pixels the record holds:
    any other picture has none.
    """

    path: str | None
    retrieved: bool
    framed: bool
    ground: tuple[float, float, float] = (0.0, 0.0, 0.0)
    raster: np.ndarray | None = field(default=None, compare=False, repr=False)

    def name(self, kind: str) -> str:
        """How a finding names it: its type and its file."""
        return f"{kind}({os.path.basename(self.path)})" if self.path else kind


def is_framed(mob: Any) -> bool:
    """Whether ``mob`` is a framed image: its marker is ``True``."""
    return getattr(mob, MARKER, False) is True


def holds_framed(mob: Mobject) -> bool:
    """Whether ``mob`` is a plain group (not a framed image) with a framed
    image inside it.
    """
    from arachne.mobject.mobject import Group

    return (
        isinstance(mob, Group)
        and not is_framed(mob)
        and any(is_framed(m) for m in mob.get_family()[1:])
    )


def is_display(mob: Any) -> bool:
    """Whether ``mob`` is a zoomed display: an image of what a camera sees."""
    from arachne.mobject.types.image_mobject import ImageMobjectFromCamera

    return isinstance(mob, ImageMobjectFromCamera)


def framed_member(framed: Mobject, name: str) -> Mobject | None:
    """``framed``'s member ``name`` while it is one of its members (never a
    zoomed display).
    """
    from arachne.mobject.mobject import Mobject

    held = getattr(framed, name, None)
    if not isinstance(held, Mobject) or is_display(held):
        return None
    return held if any(m is held for m in framed.get_family()) else None


def in_panel(framed: Mobject, child: Mobject) -> bool:
    """Whether ``child``, a member of ``framed``, is of its panel."""
    if is_display(child):
        return False
    return any(getattr(framed, name, None) is child for name in PANEL)


def spans(mob: Mobject) -> bool:
    """Whether ``mob``'s own points span more than one point (any extent at
    all, in the scene): a member collapsed to a point shows nothing.
    """
    points = np.asarray(mob.points, dtype=float)
    return bool(len(points)) and float(np.ptp(points[:, :2], axis=0).max()) > 0.0


def raster_size(mob: Any) -> tuple[int, int] | None:
    """The width and height of the pixels a still image holds; ``None`` for
    any other type, whose pixels are not read for their size (a clip's
    getter decodes a frame, and raises past its clip). The distinction is
    by type: a still image's getter is not guarded.
    """
    from arachne.mobject.types.image_mobject import ImageMobject

    if not isinstance(mob, ImageMobject):
        return None
    shape = tuple(mob.pixel_array.shape)
    return (int(shape[1]), int(shape[0])) if len(shape) >= 2 else None


def raster_shows(mob: Any) -> bool:
    """Whether an image shows any of its picture: a still image while any of
    its pixels is not wholly transparent; any other image always.
    """
    from arachne.mobject.types.image_mobject import ImageMobject

    if not isinstance(mob, ImageMobject):
        return True
    pixels = mob.pixel_array
    return pixels.ndim != 3 or pixels.shape[2] != 4 or bool(pixels[..., 3].max() > 0)


def framed_of(
    framed: Mobject,
    stable_id: Callable[[Mobject], str],
    shown: Container[int],
    measure: Measure,
) -> Framed:
    """``framed`` as the frame holds it, its members named by ``stable_id``
    and measured by ``measure``; ``shown`` holds the ids of every mobject
    the frame's scene holds.
    """
    from arachne.mobject.mobject import Mobject

    image = framed_member(framed, "image")
    plate = framed_member(framed, "plate")
    caption = framed_member(framed, "caption")
    credit = getattr(framed, "credit", None)
    credit = credit if isinstance(credit, Mobject) else None
    held = framed_member(framed, "credit")
    sidecar = getattr(framed, "sidecar", None)
    size = sidecar.get("pixel_size") if isinstance(sidecar, dict) else None
    built = getattr(framed, "built_image_height", None)
    image_shows = image is not None and spans(image) and raster_shows(image)
    if plate is not None and measure.inks(plate):
        source: Mobject | None = plate
    elif image_shows:
        source = image
    else:
        source = None
    return Framed(
        name=_name(framed, image),
        image=_id(image, stable_id),
        plate=_id(plate, stable_id),
        caption=_id(caption, stable_id),
        credit=_id(credit, stable_id),
        credit_member=held is not None,
        credit_shown=held is not None and id(held) in shown,
        margin=float(getattr(framed, "margin", 0.0) or 0.0),
        built_height=_positive_float(built),
        pixel_size=_size(size) or raster_size(image),
        source=_id(source, stable_id),
        box=measure.box(source) if source is not None else None,
        image_box=measure.box(image) if image is not None else None,
        image_shows=image_shows,
        caption_box=(
            measure.box(caption)
            if caption is not None and measure.inks(caption)
            else None
        ),
        credit_box=measure.box(held) if held is not None else None,
        credit_tallest=measure.tallest(held) if held is not None else 0.0,
        credit_inks=held is not None and measure.inks(held),
    )


def picture_of(
    mob: Mobject,
    chain: tuple[Mobject, ...],
    ground: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Picture:
    """The picture the image leaf ``mob`` (held by ``chain``) shows, laid
    over a background of ``ground``.
    """
    path = getattr(mob, "path", None)
    path = str(path) if path else None
    retrieved = isinstance(getattr(mob, "sidecar", None), dict) or bool(
        path and os.path.isfile(f"{path}.json")
    )
    return Picture(
        path=path,
        retrieved=retrieved,
        framed=any(is_framed(m) for m in chain),
        ground=ground,
        raster=_held_raster(mob),
    )


def _held_raster(mob: Mobject) -> np.ndarray | None:
    """The pixels a still image holds (the record keeps them, so taking
    them costs nothing); ``None`` for any other picture, whose pixels are
    decoded when asked (a clip's frame, copied at partial opacity) and are
    not read.
    """
    from arachne.mobject.types.image_mobject import ImageMobject

    return pixels_of(mob) if isinstance(mob, ImageMobject) else None


def pixels_of(mob: Any) -> np.ndarray | None:
    """``mob``'s pixels, ``(rows, columns, 3 or 4)`` with rows from the top;
    ``None`` for one that holds none to read, or refuses to give them (a
    clip whose clock has run past its end).
    """
    try:
        pixels = getattr(mob, "pixel_array", None)
    except Exception:
        # Whatever an object raises giving its picture, the lint reads none.
        return None
    if pixels is None:
        return None
    pixels = np.asarray(pixels)
    if pixels.ndim != 3 or pixels.shape[2] not in (3, 4) or not pixels.size:
        return None
    return pixels


def _name(framed: Mobject, image: Mobject | None) -> str:
    kind = type(framed).__name__
    given = getattr(framed, "name", None)
    if isinstance(given, str) and given and given != kind:
        return given
    path = getattr(image, "path", None)
    return f"{kind}({os.path.basename(str(path))})" if path else kind


def _id(mob: Mobject | None, stable_id: Callable[[Mobject], str]) -> str | None:
    return None if mob is None else stable_id(mob)


def _positive(value: Any) -> bool:
    return isinstance(value, (int, float)) and value > 0


def _positive_float(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) and value > 0 else None


def _size(value: Any) -> tuple[int, int] | None:
    if (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and all(_positive(n) for n in value)
    ):
        return int(value[0]), int(value[1])
    return None
