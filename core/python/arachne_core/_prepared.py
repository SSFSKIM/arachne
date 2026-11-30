"""The prepared frame's tables as NumPy structured arrays (``Stream.prepared``).

The core hands each table over as flat columns; ``table`` makes them one structured array, a field
per column, each field the shape of one row's value.
"""

from __future__ import annotations

import numpy as np


def table(rows: int, columns: list[tuple[str, np.ndarray, list[int]]]) -> np.ndarray:
    """A structured array of ``rows`` rows from ``(name, flat values, shape of one value)``."""
    shaped = [(name, flat.reshape((rows, *shape))) for name, flat, shape in columns]
    out = np.empty(rows, dtype=[(name, a.dtype, a.shape[1:]) for name, a in shaped])
    for name, a in shaped:
        out[name] = a
    return out
