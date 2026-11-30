"""The committed schedule of a scale row (stub)."""

from __future__ import annotations

WARMUP = 0
FLOOR = 5


def frame_ids(schedule):
    raise NotImplementedError


def chosen(schedule, first_s):
    raise NotImplementedError


def run(frames, *, schedule, deadline, emit, clock=None):
    raise NotImplementedError


def compare(ours, theirs):
    raise NotImplementedError
