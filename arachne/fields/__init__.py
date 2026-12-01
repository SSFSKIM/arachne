"""Fields as sources: the one interface through which a field's values reach
a drawing and a check.

A **source** (:mod:`.source`) answers the value of a channel at positions
and a time, and how it was read. It is closed (:class:`Formula`, an
expression of the position and the time, evaluated exactly: :mod:`.expr`)
or gridded (values on a :class:`Grid` at steps in time, read by one layout
and one reading: :mod:`.gridded`; :class:`ArraySource` holds its arrays,
:class:`BakeSource` reads a bake's channels). Source time moves on the 60 Hz
tick (:mod:`.clock`). The drawings that show a source are in
:mod:`arachne.mobject.fields`.
"""

from __future__ import annotations

__all__ = [
    "T",
    "X",
    "Y",
    "Z",
    "ArraySource",
    "BakeSource",
    "ChannelSpec",
    "Formula",
    "Grid",
    "GriddedSource",
    "Reading",
    "Source",
    "abs_",
    "atan2",
    "cos",
    "dot",
    "exp",
    "log",
    "maximum",
    "minimum",
    "norm",
    "read_linear",
    "read_nearest",
    "sin",
    "source_class",
    "sqrt",
    "tanh",
    "vec",
    "where",
]

from .expr import (
    Formula,
    T,
    X,
    Y,
    Z,
    abs_,
    atan2,
    cos,
    dot,
    exp,
    log,
    maximum,
    minimum,
    norm,
    sin,
    sqrt,
    tanh,
    vec,
    where,
)
from .gridded import ArraySource, BakeSource, Grid, read_linear, read_nearest
from .source import ChannelSpec, GriddedSource, Reading, Source, source_class
