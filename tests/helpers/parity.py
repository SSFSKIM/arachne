"""The parity tolerance: how far a frame the core draws from a factored run
(:mod:`arachne.frame_ir.instancing`) may stand from the frame its leaves draw
as records of their own. A factored member's shape is its canonical shape
placed by an affine, within :data:`~arachne.frame_ir.affine.RECONSTRUCTION`
of its points, so its coverage at an edge sub-sample may move by a level or
two: a run of exact repeats draws its leaves' bytes, a factored run within
this.
"""

from __future__ import annotations

import numpy as np

#: The coverage resolve's bound: two levels of any channel.
MOST_LEVELS = 2
#: The share of the frame's pixels that may differ at all: a few edge pixels.
MOST_PIXELS = 0.01


def assert_within_parity_tolerance(batched: np.ndarray, unbatched: np.ndarray) -> None:
    """``batched`` stands within the parity tolerance of ``unbatched``."""
    off_by = np.abs(batched.astype(int) - unbatched.astype(int)).max(axis=-1)
    assert off_by.max() <= MOST_LEVELS, off_by.max()
    assert (off_by > 0).mean() < MOST_PIXELS, (off_by > 0).mean()
