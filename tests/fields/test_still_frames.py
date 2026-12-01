"""Frames of drawings of a still field: deriving their geometry once draws
the same bytes, at every instant of a running drawing, as deriving it at
every tick does.
"""

from __future__ import annotations

from fractions import Fraction as F
from pathlib import Path

import numpy as np

from arachne import Formula
from arachne.mobject.fields import contours, displaced, lines, picture, vectors
from arachne.session import Session
from arachne.timeline import admission

from . import plane_scenes

SCENES = Path(plane_scenes.__file__)
SIZE = {"pixel_width": 384, "pixel_height": 216, "frame_rate": 15}
INSTANTS = (F(0), F(1, 3), F(2, 3), F(1))
CACHES = (
    lines._field_lines,
    contours._contour_levels,
    picture._picture_pixels,
    vectors._arrow_bands,
    displaced._displacements,
)


def _frames() -> tuple[list[np.ndarray], list[int]]:
    """Each instant's frame of the drawings of ``STILL``, and how many times
    each drawing's geometry was derived to draw them.
    """
    for cached in CACHES:
        cached.cache_clear()
    admission.DEMOTED.clear()
    session = Session.open(SCENES, "StillDrawings", config=SIZE)
    try:
        frames = [np.asarray(session.frame(t).convert("RGBA")) for t in INSTANTS]
    finally:
        session.close()
    return frames, [cached.cache_info().misses for cached in CACHES]


def test_a_still_field_derived_once_draws_the_frames_derived_each_tick_draws(
    monkeypatch,
):
    once, derived = _frames()
    # Each drawing, its geometry derived once (vectors once a band).
    assert derived == [1, 1, 1, 1, 1]
    monkeypatch.setattr(Formula, "time_independent", lambda self, channel: False)
    each, rebuilt = _frames()
    # Derived again at each instant drawn.
    assert all(count >= len(INSTANTS) for count in rebuilt), rebuilt
    for t, a, b in zip(INSTANTS, once, each, strict=True):
        assert np.array_equal(a, b), t
