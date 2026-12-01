"""Drawings of field sources (:mod:`arachne.fields`): each holds a source and
asks it, on the scene's clock and in its place (:mod:`.drawing`).

- :class:`FieldPicture`: a scalar channel as colour over a box (:mod:`.picture`);
- :class:`FieldVectors`: a vector channel as arrows on a grid of feet
  (:mod:`.vectors`).

Their quantities are named under the prefix ``field.``, which this package
owns.
"""

from __future__ import annotations

__all__ = ["FieldDrawing", "FieldPicture", "FieldVectors"]

from .drawing import FieldDrawing
from .picture import FieldPicture
from .vectors import FieldVectors
