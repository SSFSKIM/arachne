"""The lint's reading of what the record's bakes found
(:class:`~arachne.timeline.bake.BakeFinding`).

A simulation's occurrence holds what its solver found at its rows (a body
that went non-finite or above its world's speed limits, ``sim.unstable``;
two bodies that passed through each other, ``sim.tunnelled``). Each becomes
a finding at the instant of its tick, about its bodies by stable id and
creating line, each with its boxes in the frame on screen at that instant
(null when nothing of it is drawn there), and with the line of the play
that computed the tick: the one whose span ``(start, end]`` holds it, or,
for a world's declared state as it entered, the one running then. Only the
findings in the lint's time range are read; when the lint names its
instants (``at``), a frame is asked for only no later than the latest
instant it reads, and none when it reads none. A finding beyond is still
reported, its boxes null. They join the
lint's findings as the session's divergences do: whatever the rules, never
ending the process.
"""

from __future__ import annotations

__all__ = ["bake_findings", "fix_line", "request_bake_frames"]

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import TYPE_CHECKING

from arachne.timeline.clock import TICK_RATE, exact

from .findings import Finding, FindingObject
from .instants import render_grid
from .quantities import _boxed

if TYPE_CHECKING:
    from arachne.mobject.mobject import Mobject
    from arachne.timeline.bake import BakeFinding
    from arachne.timeline.origins import Origin
    from arachne.timeline.record import Capture, PlayRecord, Record

    from .frames import FrameReader, Frames
    from .parts import Parts

#: Who the frames read for the bakes' findings are asked for by.
OWNER = "bakes"

#: How to fix each signal of ``sim.unstable``: one line.
_FIXES = {
    "non_finite": (
        "Keep every force on the body finite: two attracting bodies that meet, a"
        " spring or callback that divides by a vanishing distance, or a pushed"
        " number that overflows makes it infinite."
    ),
    "speed": (
        "Calm what drives the body (a force that grows without bound, a joint or"
        " spring too stiff or too soft for the tick); if it is meant to move that"
        " fast, raise the world's speed_limit, strictly below the solver's cap of"
        " 400 u/s."
    ),
    "angular_speed": (
        "Calm what spins the body (a torque that grows without bound, a joint or"
        " spring too stiff or too soft for the tick); if it is meant to spin that"
        " fast, raise the world's angular_speed_limit, strictly below the"
        " solver's cap of 45 degrees a tick."
    ),
    "flow_non_finite": (
        "Slow the flow (an inflow's or a wall's speed, the start in motion), raise"
        " its viscosity or make its cells finer, so that the solver resolves it; a"
        " flow it does not hold is computed by another program and imported as a"
        " simulation (a cache)."
    ),
    "flow_speed": (
        "If the flow is meant to reach {value}, declare the fluid's"
        " speed_limit above that (it is twice the declared reference speed unless"
        " declared, and a tick's substeps follow it); otherwise slow what drives"
        " the flow: an inflow's or a wall's speed, or the start in motion."
    ),
    "flow_divergence": (
        "The solver's fixed pressure work did not take this flow's divergence"
        " under its tolerance, so its picture is not vouched for there: slow the"
        " flow, raise its viscosity or make its cells finer; or compute it in"
        " another program and import it as a simulation (a cache)."
    ),
}


@dataclass(frozen=True)
class Pending:
    """A bake's finding, at its instant, and the frame on screen then
    (``None`` when it is not read).
    """

    found: BakeFinding
    t: Fraction
    frame: Fraction | None


def request_bake_frames(
    frames: Frames,
    record: Record,
    t_range: Sequence[float] | None = None,
    named: Sequence[Fraction] | None = None,
) -> tuple[Pending, ...]:
    """The findings ``record``'s bakes hold at instants in ``t_range``
    (inclusive; every one without it), each with the frame on screen at its
    instant, which is asked of ``frames`` for the boxes of its bodies. When
    the lint reads only the instants it was ``named``, a frame is asked for
    only no later than the latest of them, and none when they are none.
    """
    bakes = record.bakes
    if bakes is None:
        return ()
    span = None if t_range is None else tuple(exact(value) for value in t_range)
    found = [
        (each, t)
        for occurrence in bakes.occurrences
        for each in occurrence.findings
        for t in (Fraction(occurrence.first_tick + each.row, TICK_RATE),)
        if span is None or span[0] <= t <= span[1]
    ]
    if not found:
        return ()
    until = None if named is None else max(named, default=None)

    def read_at(t: Fraction) -> Fraction | None:
        frame = _on_screen(record, t)
        if named is None:
            return frame
        return frame if until is not None and frame <= until else None

    pending = tuple(Pending(each, t, read_at(t)) for each, t in found)
    read = [each for each in pending if each.frame is not None]
    if read:
        ids = frozenset(id_ for each in read for id_ in each.found.ids)
        frames.request(OWNER, _frames_of(read), _reader(frames, ids))
    return pending


def _frames_of(pending: Sequence[Pending]) -> list[Fraction]:
    """The frames ``pending`` are read at, each once, in order."""
    return sorted({each.frame for each in pending if each.frame is not None})


def _on_screen(record: Record, t: Fraction) -> Fraction:
    """The instant of the frame on screen at ``t``: the last frame of the
    render's grid at or before it, or the scene's end.
    """
    if t >= record.duration:
        return record.duration
    grid = render_grid(record)
    return Fraction(math.floor(t * grid)) / grid


def _reader(
    frames: Frames, ids: frozenset[str]
) -> FrameReader[Mapping[str, FindingObject]]:
    """A reader of the bodies ``ids`` as a frame shows them: each as a
    finding's object, with its boxes there.
    """
    from .core import parts_reader

    parts_of = parts_reader(frames.session, frames.parts)

    def read(
        record: Record,
        t: Fraction,
        play: PlayRecord | None,
        capture: Capture,
        live: bool,
    ) -> Mapping[str, FindingObject]:
        drawn: Parts = parts_of(record, t, play, capture, live)
        names = play.names if play is not None else record.final_names
        found: dict[str, FindingObject] = {}
        for mob, _state in record._walk(capture, capture.draw_list()):
            origin = record.origin(mob)
            if origin.id not in ids or origin.id in found:
                continue
            thing = FindingObject(
                id=origin.id,
                source_line=origin.scene_line,
                kind=type(mob).__name__,
                label_or_text=names.get(id(mob)),
                bbox=None,
                screen_bbox=None,
                name=names.get(id(mob)),
            )
            found[origin.id] = _boxed(thing, drawn)
        return found

    return read


def bake_findings(
    frames: Frames, record: Record, pending: Sequence[Pending]
) -> list[Finding]:
    """Each of ``pending`` as a finding, its bodies boxed as the frame on
    screen at its instant shows them.
    """
    if not pending:
        return []
    made = _made(record, {id_ for each in pending for id_ in each.found.ids})
    on = _frames_of(pending)
    shown = dict(zip(on, frames.result(OWNER) if on else (), strict=True))
    out = []
    for each in pending:
        found = each.found
        objects = shown.get(each.frame, {}) if each.frame is not None else {}
        play = _computing(record, each.t, initial=found.row == 0)
        names = play.names if play is not None else record.final_names
        things = tuple(
            objects.get(id_) or _undrawn(id_, made.get(id_), names) for id_ in found.ids
        )
        detail = dict(found.detail)
        out.append(
            Finding(
                found.code,
                each.t,
                each.t,
                objects=things,
                message=_message(found, things, each.t),
                line=play.source_line if play is not None else None,
                detail=detail,
                fix=fix_line(detail, _flow_start(found, made)),
            )
        )
    return out


def _made(record: Record, ids: Iterable[str]) -> dict[str, tuple[Origin, Mobject]]:
    """Each of ``ids`` the record holds a mobject of: its origin and the
    mobject.
    """
    wanted = set(ids)
    made: dict[str, tuple[Origin, Mobject]] = {}
    for mob in record.mobjects():
        origin = record.origin(mob)
        if origin.id in wanted and origin.id not in made:
            made[origin.id] = (origin, mob)
    return made


def _undrawn(
    id_: str, made: tuple[Origin, Mobject] | None, names: Mapping[int, str]
) -> FindingObject:
    """A body the frame does not draw: its id and creating line, no boxes."""
    if made is None:
        return FindingObject(id_, None, "Mobject", None, None, None)
    origin, mob = made
    name = names.get(id(mob))
    return FindingObject(
        id=id_,
        source_line=origin.scene_line,
        kind=type(mob).__name__,
        label_or_text=name,
        bbox=None,
        screen_bbox=None,
        name=name,
    )


def _computing(record: Record, t: Fraction, *, initial: bool) -> PlayRecord | None:
    """The play that computed the tick at ``t``: the one whose ``(start,
    end]`` holds it, a step ending at ``t``; for a world's ``initial`` state,
    declared as it entered, the one running then (``[start, end)``).
    """
    if not initial:
        for play in record.plays:
            if play.start < t <= play.end:
                return play
    return record.play_at(t)


def fix_line(detail: Mapping[str, object], start: tuple[int, int] | None = None) -> str:
    """The fix line of a ``sim.unstable`` finding's signal, by its detail: a
    flow's speed names the speed found. ``start``, for a flow's finding that
    came in its start from rest (``arachne.simulation.fluid.start_from_rest``),
    is its lead and the start ramp's length in ticks: the line then names
    declaring or lengthening the lead.
    """
    signal = str(detail.get("signal"))
    line = _FIXES.get(signal, "")
    if signal == "flow_speed":
        value = detail.get("value")
        line = line.format(value="that speed" if value is None else f"{value:.6g} u/s")
    if start is not None:
        line += " " + _from_rest(*start)
    return line


def _from_rest(lead: int, ramp: int) -> str:
    """What a flow's fix line adds for a finding of its start from rest,
    with a lead of ``lead`` ticks where the start ramp takes ``ramp``.
    """
    enough = f"at least {ramp} ticks (lead={ramp}/60)"
    if lead == 0:
        return (
            "The flow started from rest with no lead, its sides at their full"
            f" speeds at once, and this came in its first {ramp} ticks: declare a"
            f" lead of {enough}, over which the solver brings the sides up to"
            " their speeds before the fluid enters."
        )
    ticks = "1 tick" if lead == 1 else f"{lead} ticks"
    return (
        f"The flow started from rest with a lead of {ticks}, shorter than the"
        f" {ramp} ticks over which the solver brings its sides up to their"
        " speeds, so its start ramp was cut to the lead, and this came in its"
        f" first {ramp} ticks: lengthen the lead to {enough}."
    )


def _flow_start(
    found: BakeFinding, made: Mapping[str, tuple[Origin, Mobject]]
) -> tuple[int, int] | None:
    """The start of a flow's finding, as :func:`fix_line` takes it, or
    ``None`` for any other finding.
    """
    if not str(found.detail.get("signal")).startswith("flow_"):
        return None
    from arachne.simulation.fluid import start_from_rest

    fluid = made.get(found.ids[0])
    return None if fluid is None else start_from_rest(fluid[1], found.row)


def _flow_message(found: BakeFinding, fluid: str, t: Fraction | None) -> str:
    """What a flow's finding says: its signal, its value and limit, and
    when, a finding of the flow's lead before the first row it is kept at.
    """
    detail = found.detail
    tick = detail.get("tick")
    shown = None if t is None else math.floor(t * TICK_RATE)
    if isinstance(tick, int) and shown is not None and tick < shown:
        at = (
            f"in its lead, {shown - tick} ticks before its first row (tick"
            f" {shown}), the largest the lead saw"
        )
    else:
        at = f"at tick {tick}"
    signal = detail.get("signal")
    value, limit = detail.get("value"), detail.get("limit")
    if signal == "flow_non_finite":
        return f"{fluid}'s flow went non-finite {at}"
    if signal == "flow_speed":
        rose = "rose" if value is None else f"rose to {value:.6g} u/s"
        return f"{fluid}'s flow {rose} {at}, above its speed_limit of {limit:.6g} u/s"
    left = "a divergence" if value is None else f"a divergence of {value:.3g}"
    return (
        f"{fluid}'s flow kept {left} {at} (its largest, times the cell over the"
        f" reference speed), above the solver's tolerance of {limit:.3g}"
    )


def _message(
    found: BakeFinding, things: Sequence[FindingObject], t: Fraction | None = None
) -> str:
    detail = found.detail
    if str(detail.get("signal")).startswith("flow_"):
        return _flow_message(found, things[0].id, t)
    at = f"at tick {detail.get('tick')}"
    if found.code == "sim.tunnelled":
        a, b = (thing.id for thing in things)
        step = f"in the step to tick {detail.get('tick')}"
        evidence = detail.get("evidence")
        if evidence == "overlap":
            return (
                f"{a} and {b} passed through each other {step}, with no contact"
                " between them"
            )
        if evidence == "near":
            return (
                f"{a} and {b} came within the allowed linear error of each other"
                f" {step}, with no contact between them, which could not be told"
                " from a crossing"
            )
        return (
            f"{a} and {b} possibly passed through each other {step}, with no contact"
            " between them: a crossing could not be ruled out"
        )
    body = things[0].id
    signal = detail.get("signal")
    if signal == "non_finite":
        return f"{body}'s simulated state went non-finite {at}"
    which = "speed" if signal == "speed" else "angular speed"
    unit = "u/s" if signal == "speed" else "rad/s"
    value, limit = detail.get("value"), detail.get("limit")
    if detail.get("capped"):
        rose = "reached at least" + ("" if value is None else f" {value:.6g} {unit}")
        cap = detail.get("cap")
        if cap is not None:
            rose += f" (the solver's cap is {cap:.6g} {unit})"
    else:
        rose = "rose" if value is None else f"rose to {value:.6g} {unit}"
    return (
        f"{body}'s {which} {rose} {at}, above its world's limit of {limit:.6g} {unit}"
    )
