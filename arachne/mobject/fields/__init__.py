"""Drawings of field sources (:mod:`arachne.fields`): each holds a source and
asks it, on the scene's clock and in its place (:mod:`.drawing`).

- :class:`FieldPicture`: a scalar channel as colour over a box (:mod:`.picture`);
- :class:`FieldVectors`: a vector channel as arrows on a grid of feet
  (:mod:`.vectors`);
- :class:`FieldContours`: a scalar channel as its level curves
  (:mod:`.contours`);
- :class:`FieldLines`: a vector channel as the lines that follow it from
  seeds (:mod:`.lines`);
- :class:`Displaced`: a line or a row of marks moved by a channel
  (:mod:`.displaced`);
- :class:`Trajectory`: the path a point follows through a law, which is the
  one input of a drawing that is not a source (:mod:`.path`).

Their quantities are named under the prefix ``field.``, which this package
owns.
"""

from __future__ import annotations

__all__ = [
    "Displaced",
    "FieldContours",
    "FieldDrawing",
    "FieldLines",
    "FieldPicture",
    "FieldVectors",
    "Trajectory",
]

from .contours import FieldContours
from .displaced import Displaced
from .drawing import FieldDrawing
from .lines import FieldLines
from .path import Trajectory
from .picture import FieldPicture
from .vectors import FieldVectors
