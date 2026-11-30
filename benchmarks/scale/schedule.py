"""The committed schedule of a scale row, and a row's result.

A scale scene moves every frame, so a frame's cost depends on its id, and two
engines are compared only on the ids both drew. Every run draws the warm-up
frame, id :data:`WARMUP`, first and does not count it; then, in order:

- ``all``: ids 1 to 100, for a row under :data:`SLOW_S` a frame;
- ``spread``: the ten ids of :data:`SPREAD`, evenly over the orbit, the same
  for every engine, for a slow row;
- ``auto``: ``spread`` when the warm-up frame took over :data:`SLOW_S`, else
  ``all``. Each engine decides on its own first frame, and the row is read
  over the ids both drew, so a row is spread when either engine's first frame
  is slow;
- ids given as ``"10,20"``, in that order.

The state of each id is set directly (``set_state``), never by drawing the
ids before it. A run stops at its deadline, construction included: no frame
starts after it, and a frame that ends after it is written ``late`` and not
counted.

Standard library only: the CE driver's environment and the forge's driver
import it too. ``python schedule.py compare OURS.jsonl THEIRS.jsonl`` prints a
row's result (:func:`compare`) as JSON.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, Protocol

#: The frame drawn first and never counted.
WARMUP = 0
#: Every frame of a fast row.
FRAMES = tuple(range(1, 101))
#: A slow row's ids, fixed before any run.
SPREAD = tuple(range(10, 101, 10))
#: A first frame over this many seconds makes a row slow.
SLOW_S = 1.0
#: A run's stop, construction included (30 minutes).
BUDGET_S = 1800.0
#: A row with fewer matched ids has no result.
FLOOR = 5


class Frames(Protocol):
    """An engine's frames of one scene."""

    def set_state(self, frame: int) -> None:
        """Bring the scene to frame id ``frame``'s state."""

    def frame(self) -> Mapping[str, float]:
        """Draw the scene as it stands: seconds by part, and ``whole``."""


def frame_ids(schedule: str) -> tuple[int, ...]:
    """The ids ``schedule`` times after the warm-up (``auto`` is decided by
    :func:`chosen` first).
    """
    if schedule == "all":
        return FRAMES
    if schedule == "spread":
        return SPREAD
    return tuple(int(k) for k in schedule.split(","))


def chosen(schedule: str, first_s: float) -> str:
    """The schedule run, given the one asked for and the warm-up's seconds."""
    if schedule != "auto":
        return schedule
    return "spread" if first_s > SLOW_S else "all"


def run(
    frames: Frames,
    *,
    schedule: str,
    deadline: float,
    emit: Callable[[dict[str, Any]], None],
    clock: Callable[[], float] = time.perf_counter,
) -> None:
    """Draw the warm-up, then ``schedule``'s ids, each from its state set
    directly, emitting a line per frame (``frame``, ``warmup``, ``set_s``,
    ``whole_s``, ``parts_s`` and ``late`` past the deadline), the schedule
    chosen, and a ``stop`` line when the deadline ends the run.
    """
    ids: tuple[int, ...] = (WARMUP,)
    done = 0
    while done < len(ids):
        k = ids[done]
        if clock() >= deadline:
            emit({"kind": "stop", "reason": "budget", "before": k})
            return
        start = clock()
        frames.set_state(k)
        set_s = clock() - start
        parts = dict(frames.frame())
        whole = parts.pop("whole")
        line = {
            "kind": "frame",
            "frame": k,
            "warmup": done == 0,
            "set_s": set_s,
            "whole_s": whole,
            "parts_s": parts,
        }
        late = clock() > deadline
        if late:
            line["late"] = True
        emit(line)
        if late:
            emit({"kind": "stop", "reason": "budget", "after": k})
            return
        if done == 0:
            name = chosen(schedule, whole)
            ids += frame_ids(name)
            emit({"kind": "schedule", "schedule": name, "ids": list(ids[1:])})
        done += 1


def counted(lines: Iterable[Mapping[str, Any]]) -> dict[int, Mapping[str, Any]]:
    """The counted frames of one run's lines, by id: no warm-up, none late."""
    return {
        line["frame"]: line
        for line in lines
        if line.get("kind") == "frame"
        and not line["warmup"]
        and not line.get("late", False)
    }


def _medians(found: Mapping[int, Mapping[str, Any]], ids: list[int]) -> dict:
    parts = {part for k in ids for part in found[k]["parts_s"]}
    return {
        part: statistics.median(found[k]["parts_s"].get(part, 0.0) for k in ids)
        for part in sorted(parts)
    }


def summary(lines: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """One run's counted frames: their count, median and median parts."""
    found = counted(lines)
    ids = sorted(found)
    line: dict[str, Any] = {"kind": "summary", "count": len(ids), "frames": ids}
    if ids:
        line["median_s"] = statistics.median(found[k]["whole_s"] for k in ids)
        line["parts_median_s"] = _medians(found, ids)
    return line


def _held(lines: list[Mapping[str, Any]], key: str) -> Any:
    """The one value of ``key`` a run's lines hold, or ``None`` if none do."""
    values = {line[key] for line in lines if key in line}
    if len(values) > 1:
        raise ValueError(f"one run's lines name {key} {sorted(map(str, values))}")
    return values.pop() if values else None


def _one(lines: list[Mapping[str, Any]], key: str) -> Any:
    value = _held(lines, key)
    if value is None:
        raise ValueError(f"a run's lines name no {key}")
    return value


def compare(
    ours: list[Mapping[str, Any]], theirs: list[Mapping[str, Any]]
) -> dict[str, Any]:
    """A row's result over the ids both runs counted: each engine's median,
    the ratio ours over theirs at each id, and the count; ``no result`` with
    fewer than :data:`FLOOR` matched ids, with the ids each run drew.

    The runs are of one row when their start lines name the same scene and
    count asked; the counts built (``n``) must agree where both runs built
    the scene. A run killed while it built has its start line alone, and
    matches no id.
    """
    for key in ("scene", "count_asked"):
        if _one(ours, key) != _one(theirs, key):
            raise ValueError(
                f"the runs are of different rows: {key} {_one(ours, key)}"
                f" and {_one(theirs, key)}"
            )
    built = [n for n in (_held(ours, "n"), _held(theirs, "n")) if n is not None]
    if len(set(built)) > 1:
        raise ValueError(f"the runs built different counts: n {built}")
    a, b = counted(ours), counted(theirs)
    us, them = _one(ours, "engine"), _one(theirs, "engine")
    matched = sorted(a.keys() & b.keys())
    row: dict[str, Any] = {
        "scene": _one(ours, "scene"),
        "count_asked": _one(ours, "count_asked"),
        "n": built[0] if built else None,
        "motion": _held(ours, "motion") or _held(theirs, "motion"),
        "count": len(matched),
        "matched": matched,
        "drawn": {us: sorted(a), them: sorted(b)},
    }
    if len(matched) < FLOOR:
        row["result"] = "no result"
        return row
    row["result"] = "ok"
    row["median_s"] = {
        us: statistics.median(a[k]["whole_s"] for k in matched),
        them: statistics.median(b[k]["whole_s"] for k in matched),
    }
    row["ratios"] = [
        {"frame": k, "ratio": a[k]["whole_s"] / b[k]["whole_s"]} for k in matched
    ]
    row["parts_median_s"] = {us: _medians(a, matched), them: _medians(b, matched)}
    return row


def read(path: Path) -> list[dict[str, Any]]:
    """A run's JSON lines."""
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 3 or args[0] != "compare":
        print("usage: schedule.py compare OURS.jsonl THEIRS.jsonl", file=sys.stderr)
        return 2
    print(json.dumps(compare(read(Path(args[1])), read(Path(args[2])))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
