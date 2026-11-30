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
of it, at the frame it is read in, is its :class:`Framed`.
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
    "picture_of",
]

import os
from collections.abc import Callable, Container
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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


@dataclass(frozen=True)
class Picture:
    """What an image leaf shows: the file it was loaded from (``None`` for
    pixels given as an array), whether it is retrieved (it carries a
    sidecar), and whether a framed image holds it. Its pixels are not read:
    a media object's are a decoded frame.
    """

    path: str | None
    retrieved: bool
    framed: bool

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


def framed_member(framed: Mobject, name: str) -> Mobject | None:
    """``framed``'s member ``name`` while it is one of its members."""
    from arachne.mobject.mobject import Mobject

    held = getattr(framed, name, None)
    if not isinstance(held, Mobject):
        return None
    return held if any(m is held for m in framed.get_family()) else None


def in_panel(framed: Mobject, child: Mobject) -> bool:
    """Whether ``child``, a member of ``framed``, is of its panel."""
    return any(getattr(framed, name, None) is child for name in PANEL)


def framed_of(
    framed: Mobject, stable_id: Callable[[Mobject], str], shown: Container[int]
) -> Framed:
    """``framed`` as the frame holds it, its members named by ``stable_id``;
    ``shown`` holds the ids of every mobject the frame's scene holds.
    """
    from arachne.mobject.mobject import Mobject

    image = framed_member(framed, "image")
    credit = getattr(framed, "credit", None)
    credit = credit if isinstance(credit, Mobject) else None
    held = framed_member(framed, "credit")
    sidecar = getattr(framed, "sidecar", None)
    size = sidecar.get("pixel_size") if isinstance(sidecar, dict) else None
    built = getattr(framed, "built_image_height", None)
    return Framed(
        name=_name(framed, image),
        image=_id(image, stable_id),
        plate=_id(framed_member(framed, "plate"), stable_id),
        caption=_id(framed_member(framed, "caption"), stable_id),
        credit=_id(credit, stable_id),
        credit_member=held is not None,
        credit_shown=held is not None and id(held) in shown,
        margin=float(getattr(framed, "margin", 0.0) or 0.0),
        built_height=_positive_float(built),
        pixel_size=_size(size) or _pixels(image),
    )


def picture_of(mob: Mobject, chain: tuple[Mobject, ...]) -> Picture:
    """The picture the image leaf ``mob`` (held by ``chain``) shows."""
    path = getattr(mob, "path", None)
    path = str(path) if path else None
    retrieved = isinstance(getattr(mob, "sidecar", None), dict) or bool(
        path and os.path.isfile(f"{path}.json")
    )
    return Picture(
        path=path,
        retrieved=retrieved,
        framed=any(is_framed(m) for m in chain),
    )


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


def _pixels(image: Mobject | None) -> tuple[int, int] | None:
    """The width and height of ``image``'s pixels; ``None`` for a leaf that
    holds none to read.
    """
    pixels = getattr(image, "pixel_array", None)
    shape: tuple[int, ...] = tuple(getattr(pixels, "shape", ()))
    if len(shape) < 2:
        return None
    return int(shape[1]), int(shape[0])
