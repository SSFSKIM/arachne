"""A simulation computed by another program, as a source: a cache.

A :class:`CacheSource` is a gridded source over an asset of the kind
``cache`` (:mod:`arachne.assets.manifest`), loaded as every asset is, under
strict loading: its manifest declares its grid, its time step and number of
steps, how it is read between samples and between steps, and its channels,
each with a rank, a unit, a file and that file's digest. Its values sit in
the layout every gridded source shares (:mod:`.gridded`) and are read by the
same functions, :func:`~.gridded.read_nearest` and
:func:`~.gridded.read_linear`.

**Its values stay in its files.** A read maps a channel's file
(:func:`arachne.assets.caches.mapped`) and touches only the samples it asks
for; a whole step is copied out of the mapping when it is asked for. Every file is
checked against the digest its manifest lists before anything of it is
read, and again whenever it has changed since (``cache.changed``). The
source holds what names its files and its declaration, never their values,
and is keyed by the asset's digest.

**Its time is the cache's own.** Its steps sit at ``k * step`` of cache
time, the first at 0 and the last at ``(steps - 1) * step``; between two it
reads by the rule its manifest declares, and a time before the first or
after the last is outside: a query there answers ``outside`` (``time``),
and a drawing shown there is refused as ``cache.too_short``, so no step is
held or repeated past the cache's range. Scene time becomes cache time
through the drawing's own clock, as for every source: ``start``, the scene
time at which cache time is 0, and ``rate``, cache seconds a scene second
(:mod:`.clock`).

**Its quantities.** A drawing of a cache reports, besides its own, under
the prefix ``cache.``: ``cache.time`` (``s``), the cache's own time its
picture is of (the drawing's ``field.time``); ``cache.step`` (``s``), the
time between two steps; and ``cache.spacing`` (``u``), the grid's spacing
along each axis.
"""

from __future__ import annotations

__all__ = ["CacheSource"]

import hashlib
import math
import os
from collections.abc import Mapping
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from .. import quantities
from ..assets.caches import expected_shape, mapped
from ..quantities import Quantity
from .gridded import Grid, read_linear, read_nearest
from .source import (
    Box,
    ChannelSpec,
    GriddedSource,
    Reading,
    positions_of,
    source_class,
)

if TYPE_CHECKING:
    from ..lint.raised import RaisedFinding
    from ..timeline.bake import Bakes

#: The prefix of a cache's quantities.
PREFIX = "cache."
quantities.register(PREFIX, owner="arachne.fields.cache", units=("s", "u"))

_READERS = {"nearest": read_nearest, "linear": read_linear}


def _empty(n: int, vector: bool) -> np.ndarray:
    values = np.full((n, 3) if vector else (n,), np.nan)
    values.flags.writeable = False
    return values


def _three(values: np.ndarray, vector: bool) -> np.ndarray:
    """``values`` with a plane vector's third component, 0, put back, read-
    only; anything else as it is.
    """
    if not vector or values.shape[-1] == 3:
        return values
    padded = np.concatenate([values, np.zeros((*values.shape[:-1], 1))], axis=-1)
    padded.flags.writeable = False
    return padded


@source_class
class CacheSource(GriddedSource):
    """A gridded source over a cache: an asset of the kind ``cache`` (see
    the module's docs). ``asset`` is a reference to it, as
    :func:`~arachne.assets.load_asset` takes one (a path to its directory,
    or ``fixture:<name>``), or the asset loaded.

    ``CacheSource("simulations/vortex")``
    """

    grid: Grid
    dimension: int
    key: bytes
    interpolation: str
    between: str
    step: Fraction
    steps: int
    #: The cache's name, its digest and its directory.
    asset: str
    digest: str
    directory: str
    #: Per channel: its name, its file, that file's digest and its array's
    #: shape.
    _files: tuple[tuple[str, str, str, tuple[int, ...]], ...]
    _specs: tuple[tuple[str, ChannelSpec], ...]

    def __init__(self, asset: Any) -> None:
        from ..assets.manifest import CACHE_KIND, normalised
        from ..assets.reader import load_asset

        loaded = load_asset(asset)
        cache = loaded.manifest.cache
        if loaded.kind != CACHE_KIND or cache is None:
            raise TypeError(
                f"A CacheSource reads an asset of the kind cache; {loaded.name} is"
                f" a {loaded.kind}."
            )
        grid = Grid(cache.shape, cache.origin, cache.spacing)
        files = tuple(
            (
                channel.name,
                normalised(channel.file),
                channel.digest,
                expected_shape(cache, channel),
            )
            for channel in cache.channels
        )
        specs = tuple(
            (channel.name, ChannelSpec(channel.rank, channel.unit))
            for channel in cache.channels
        )
        self._set(
            grid=grid,
            dimension=grid.dimension,
            interpolation=cache.interpolation,
            between=cache.between,
            step=cache.step,
            steps=cache.steps,
            asset=loaded.name,
            digest=loaded.digest,
            directory=os.path.abspath(loaded.directory),
            _files=files,
            _specs=specs,
            key=hashlib.blake2b(
                b"cache" + loaded.digest.encode(), digest_size=16
            ).digest(),
        )
        # Mapped now, while the scene runs, so that a frame drawn later finds
        # every file checked.
        for name, *_ in files:
            self._mapped(name)

    def channels(self) -> Mapping[str, ChannelSpec]:
        return MappingProxyType(dict(self._specs))

    def domain(self) -> Box:
        return self.grid.domain(self.interpolation)

    def span(self, bakes: Bakes | None = None) -> tuple[Fraction, Fraction]:
        return (Fraction(0), (self.steps - 1) * self.step)

    def _mapped(self, channel: str) -> np.ndarray:
        """``channel``'s whole array, steps first, mapped read-only."""
        for name, file, digest, shape in self._files:
            if name == channel:
                return mapped(self.directory, file, digest, shape, self.asset)
        raise KeyError(channel)

    def _steps_at(self, time: Fraction) -> list[tuple[int, float]] | None:
        """The steps ``time`` reads and their weights, or ``None`` outside."""
        at = Fraction(time) / self.step
        if at < 0 or at > self.steps - 1:
            return None
        low = math.floor(at)
        part = at - low
        if part == 0 or self.between == "previous":
            return [(low, 1.0)]
        if self.between == "nearest":
            return [(low + 1 if part >= Fraction(1, 2) else low, 1.0)]
        return [(low, float(1 - part)), (low + 1, float(part))]

    def grid_values(
        self, channel: str, time: Fraction, *, bakes: Bakes | None = None
    ) -> np.ndarray:
        """``channel``'s whole array at ``time``, read-only, in 64-bit floats
        as an :class:`~.gridded.ArraySource`'s: copied out of the mapped file
        (one step, or two blended), so nothing handed over reads the file
        later.
        """
        vector = self._channel(channel).rank == "vector"
        steps = self._steps_at(time)
        if steps is None:
            raise ValueError(f"The time {time} is outside the cache's {self.span()}.")
        values = self._mapped(channel)
        if len(steps) == 1:
            found = np.array(values[steps[0][0]], dtype=np.float64)
        else:
            (low, a), (high, b) = steps
            found = a * values[low].astype(np.float64) + b * values[high].astype(
                np.float64
            )
        found.flags.writeable = False
        return _three(found, vector)

    def read(
        self,
        channel: str,
        positions: np.ndarray,
        time: Fraction,
        *,
        bakes: Bakes | None = None,
        cells: bool = False,
    ) -> Reading:
        vector = self._channel(channel).rank == "vector"
        steps = self._steps_at(time)
        if steps is None:
            points = positions_of(positions)
            return Reading(
                _empty(len(points), vector),
                self.contains(points),
                True,
                self.interpolation,
                (),
            )
        reader = _READERS[self.interpolation]
        values = self._mapped(channel)
        found = [
            (reader(values[index], self.grid, positions, cells=cells), weight)
            for index, weight in steps
        ]
        if len(found) == 1:
            return found[0][0]
        (first, a), (second, b) = found
        blended = a * first.values + b * second.values
        blended.flags.writeable = False
        return Reading(blended, first.inside, False, first.how, first.cells)

    # What a drawing of it reports and refuses

    def summaries(self, time: Fraction, channel: str) -> tuple[Quantity, ...]:
        """The ``cache.`` quantities of a drawing showing the cache at its own
        time ``time``, whichever channel it shows.
        """
        return (
            Quantity("cache.time", float(time), "s"),
            Quantity("cache.step", float(self.step), "s"),
            Quantity("cache.spacing", self.grid.spacing, "u"),
        )

    def span_finding(
        self,
        time: Fraction,
        *,
        t: Fraction | None,
        subject: Any,
        bakes: Bakes | None = None,
    ) -> RaisedFinding | None:
        """``None`` while ``time`` (the cache's own) is within its steps;
        else :meth:`too_short`.
        """
        first, last = self.span()
        if first <= time <= last:
            return None
        return self.too_short(time, t, subject)

    def too_short(
        self, shown: Fraction, t: Fraction | None, drawing: Any
    ) -> RaisedFinding:
        """The refusal of ``drawing``, which would show the cache at its own
        time ``shown`` (outside its steps) at the scene time ``t`` (``None``
        outside a scene).
        """
        from ..lint.raised import RaisedFinding
        from ..timeline.origins import origin_of

        last = (self.steps - 1) * self.step
        where = (
            f"past its last step, at {float(last):g} s"
            if shown > last
            else "before its first step, at 0 s"
        )
        at = "" if t is None else f" at the scene's {float(t):g} s"
        return RaisedFinding(
            "cache.too_short",
            f"a drawing of the cache {self.asset} would show it at its own time"
            f" {float(shown):g} s{at}, {where}",
            detail={
                "asset": self.asset,
                "object": origin_of(drawing).id,
                "t": None if t is None else float(t),
                "cache_time": float(shown),
                "duration": float(last),
            },
        )

    def __repr__(self) -> str:
        names = ", ".join(name for name, _ in self._specs)
        return f"CacheSource({self.asset!r}, {self.grid}, channels {names})"
