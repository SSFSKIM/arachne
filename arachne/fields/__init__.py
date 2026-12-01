"""Fields as sources: the one interface through which a field's values reach
a drawing and a check.

A **source** (:mod:`.source`) answers the value of a channel at positions
and a time, and how it was read. It is closed (:class:`Formula`, an
expression of the position and the time, evaluated exactly: :mod:`.expr`;
the waves :class:`PlaneWave`, :class:`RadialWave`, :class:`StandingWave`
and :class:`Packet` are nodes of one that carry their declared numbers:
:mod:`.waves`; two formulas add) or gridded (values on a :class:`Grid` at
steps in time, read by one layout and one reading: :mod:`.gridded`;
:class:`ArraySource` holds its arrays (:func:`sampled` samples a scene's own
function into one, once), :class:`BakeSource` reads a bake's
channels, :class:`CacheSource` a simulation's cache, mapped from its files:
:mod:`.cache`). Source time moves on the 60 Hz tick (:mod:`.clock`). The
drawings that show a source are in :mod:`arachne.mobject.fields`.

A **law** (:class:`Law`, :mod:`.law`) is the one input of a drawing that is
not a source: a point's acceleration as an expression of its position, its
velocity (:data:`VX`, :data:`VY`, :data:`VZ`), the time and the values of
sources (:func:`reading`); :func:`metric_law` gives a metric's straightest
paths. A trajectory draws the path a point follows through one.
"""

from __future__ import annotations

__all__ = [
    "T",
    "VX",
    "VY",
    "VZ",
    "X",
    "Y",
    "Z",
    "ArraySource",
    "BakeSource",
    "CacheSource",
    "ChannelSpec",
    "Formula",
    "Grid",
    "GriddedSource",
    "Law",
    "Packet",
    "PlaneWave",
    "RadialWave",
    "Reading",
    "Source",
    "StandingWave",
    "abs_",
    "atan2",
    "cos",
    "dot",
    "exp",
    "log",
    "maximum",
    "metric_law",
    "minimum",
    "norm",
    "read_linear",
    "read_nearest",
    "reading",
    "sampled",
    "sin",
    "source_class",
    "sqrt",
    "tanh",
    "vec",
    "where",
]

from .cache import CacheSource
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
from .gridded import (
    ArraySource,
    BakeSource,
    Grid,
    read_linear,
    read_nearest,
    sampled,
)
from .law import VX, VY, VZ, Law, metric_law, reading
from .source import ChannelSpec, GriddedSource, Reading, Source, source_class
from .waves import Packet, PlaneWave, RadialWave, StandingWave
