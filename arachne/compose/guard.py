"""A render that drew before its scene's record was complete, holding a
GPU-only capability, is refused.

A render draws its plays once its scene's record is complete, on the route
that record chooses (:mod:`arachne.renderer.cairo_renderer`). An execution
that had to draw sooner (a play the record can't draw, the scene's code
reading or writing a frame, a camera read the renderer was told of) is
live: it draws on Cairo as it runs, so a capability its record holds, or
gains afterwards, is refused with ``render.gpu_live``, on every host. A
live render checks at every capture it draws from and at the scene's end
(:func:`check_render`), and refuses at the first that holds one.

Frames drawn before the refusal were written into the render's staging,
which the refusal removes (:mod:`arachne.scene.staging`): nothing is
published.
"""

from __future__ import annotations

__all__ = ["check_render"]

from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

from arachne import routing

if TYPE_CHECKING:
    from arachne.timeline.record import Record

#: How many of each record's captures a check has found holding nothing:
#: a capture is never changed once recorded, so none is inspected twice.
_inspected: WeakKeyDictionary[Record, int] = WeakKeyDictionary()


def check_render(record: Record, live: str | None = None) -> None:
    """Refuse a live render whose ``record``, as far as it has run (its
    final capture too, once the script has ended), holds a capability:
    ``live`` is why the execution drew before its record was complete, if
    it did, else the record's own refusal (``Record.refusal``) makes it
    live. A render that is not live is routed from its complete record
    instead, and nothing is refused here.
    """
    cause = live if live is not None else record.refusal
    if cause is None or not routing.ever_declared():
        # Not live, or no object of this process ever held a capability.
        return
    # Each capture once: a render checks at every capture of a growing record.
    captures = record._captures
    start = _inspected.get(record, 0)
    if not routing.holds_any(record, captures[start:]):
        _inspected[record] = len(captures)
        return
    # Refused: where each capability first appears, from the whole record.
    raise routing.GpuLive(routing.capabilities(record), cause)
