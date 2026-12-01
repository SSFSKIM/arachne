"""The field sources every field drawing is tested on: a grid held in arrays
and a grid read from a bake, each in the plane and in space, stepped in
time, with unequal counts and spacings along the axes so that a swapped
axis reads another sample.

Sample ``(i, j)`` of step ``k`` holds ``100 i + 10 j + k`` in the plane and
``100 i + 10 j + k + 1000 s`` (``s`` the step) in space, its third index
``k`` there; a vector channel holds ``(i, j, 0)`` plus the step on its first
component in the plane, so every sample of every step is told apart.
"""

from __future__ import annotations

import hashlib

import numpy as np

from arachne.fields import ArraySource, BakeSource, Grid
from arachne.timeline.bake import BakeContent, BakeRef, Bakes, Channel, bakes_of
from arachne.timeline.recorder import running
from arachne.utils.testing.declared_probe import IDENTITY, bake_rows

#: The grids: in the plane, four by three samples; in space, four by three
#: by two; neither spacing alike on two axes.
PLANE = Grid((4, 3), (-1.0, 0.5), (0.5, 0.25))
SPACE = Grid((4, 3, 2), (-1.0, 0.5, -2.0), (0.5, 0.25, 2.0))


def scalar_step(grid: Grid, step: int) -> np.ndarray:
    """The scalar samples of ``step``, in the grid's layout."""
    index = np.indices(grid.shape).astype(float)
    if grid.dimension == 2:
        return 100 * index[0] + 10 * index[1] + step
    return 100 * index[0] + 10 * index[1] + index[2] + 1000 * step


def vector_step(grid: Grid, step: int) -> np.ndarray:
    """The vector samples of ``step`` in the plane: ``(i + step, j, 0)``."""
    index = np.indices(grid.shape).astype(float)
    return np.stack([index[0] + step, index[1], np.zeros(grid.shape)], axis=-1)


def flat_step(grid: Grid, step: int) -> np.ndarray:
    """``vector_step`` stored with two components, ``(i + step, j)``: a
    vector in the plane that leaves out its zero third component.
    """
    return vector_step(grid, step)[..., :2]


def array_grid(grid: Grid = PLANE, steps: int = 3, step: float = 0.5, **kwargs):
    """An :class:`ArraySource` on ``grid``: ``level`` (scalar, in K) and, in
    the plane, ``flow`` (vector, in u/s), ``steps`` steps ``step`` apart.
    """
    channels = {"level": np.stack([scalar_step(grid, k) for k in range(steps)])}
    units = {"level": "K"}
    if grid.dimension == 2:
        channels["flow"] = np.stack([vector_step(grid, k) for k in range(steps)])
        units["flow"] = "u/s"
    return ArraySource(grid, channels, units=units, step=step, **kwargs)


def bake_grid_rows(grid: Grid, ticks: int) -> np.ndarray:
    """The bake's rows: tick ``k``'s scalar samples, as ``scalar_step(k)``."""
    return np.stack([scalar_step(grid, k) for k in range(ticks)])


def bake_grid(grid: Grid = PLANE, ticks: int = 241, **kwargs) -> BakeSource:
    """A :class:`BakeSource` of ``level`` on ``grid``, its bake put into the
    record of the scene running now (from tick 0, ``ticks`` rows).
    """
    ref = bake_rows(bake_grid_rows(grid, ticks), channel="level", unit="K")
    return BakeSource(ref, grid, {"level": "level"}, units={"level": "K"}, **kwargs)


def bake_flow(grid: Grid = PLANE, ticks: int = 241) -> BakeSource:
    """A :class:`BakeSource` of ``flow`` (a vector, in u/s) on ``grid`` in the
    plane, tick ``k``'s row ``flat_step(k) / 64`` (stored with two components,
    as a plane solver's are), its bake put into the record of the scene
    running now.
    """
    rows = np.stack([flat_step(grid, k) / 64 for k in range(ticks)])
    ref = bake_rows(rows, channel="flow", unit="u/s")
    return BakeSource(
        ref, grid, {"flow": "flow"}, units={"flow": "u/s"}, ranks={"flow": "vector"}
    )


def pair_content(grid: Grid, ticks: int) -> BakeContent:
    """A bake's content of two channels on ``grid`` in the plane: ``level``
    (K) as ``bake_grid_rows`` and ``flow`` (u/s) as ``flat_step(k) / 64``.
    """
    return BakeContent(
        IDENTITY,
        ticks,
        {
            "level": Channel("f64", "K", bake_grid_rows(grid, ticks)),
            "flow": Channel(
                "f64",
                "u/s",
                np.stack([flat_step(grid, k) / 64 for k in range(ticks)]),
            ),
        },
    )


def bake_pair(grid: Grid = PLANE, ticks: int = 241) -> BakeSource:
    """A :class:`BakeSource` of both channels of ``pair_content``, its bake
    sealed into the record of the scene running now.
    """
    recorder = running()
    assert recorder is not None
    bakes = bakes_of(recorder.ensure_record())
    content = pair_content(grid, ticks)
    ordinal = bakes.begin()
    bakes.seal(
        ordinal,
        content,
        first_tick=0,
        closed=True,
        declaration=hashlib.blake2b(content.key, digest_size=16).digest(),
    )
    return BakeSource(
        BakeRef(ordinal),
        grid,
        {"level": "level", "flow": "flow"},
        units={"level": "K", "flow": "u/s"},
        ranks={"flow": "vector"},
    )


def sealed_bakes(
    rows: np.ndarray, *, first_tick: int = 0, channel: str = "level", unit: str = "K"
) -> tuple[Bakes, BakeRef]:
    """A record's bakes holding ``rows`` as the channel ``channel`` in
    ``unit`` (``level`` in K by default), sealed, made with no scene.
    """
    bakes = Bakes()
    content = BakeContent(
        IDENTITY, len(rows), {channel: Channel("f64", unit, np.asarray(rows))}
    )
    ordinal = bakes.begin()
    bakes.seal(
        ordinal,
        content,
        first_tick=first_tick,
        closed=True,
        declaration=hashlib.blake2b(content.key, digest_size=16).digest(),
    )
    return bakes, BakeRef(ordinal)
