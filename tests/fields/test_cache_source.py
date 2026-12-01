"""A cache as a source: it reads as an array source of its own values does,
in the plane and in space, from files it maps and never holds; it is keyed
by its asset's digest; and a file changed after it was checked is refused
before anything of it is read.
"""

from __future__ import annotations

import os
import pickle
import shutil
import tracemalloc
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from arachne.assets import load_asset
from arachne.assets.fixtures.caches import BLOB
from arachne.fields import ArraySource, CacheSource, Grid
from arachne.lint.raised import RaisedFinding

from ..helpers.caches import write_cache
from .fixtures import PLANE, SPACE, scalar_step, vector_step


def _stepped(grid: Grid, steps: int, *, vector: bool = False) -> np.ndarray:
    make = vector_step if vector else scalar_step
    return np.stack([make(grid, k) for k in range(steps)])


def _cache(
    tmp_path: Path, grid: Grid, steps: int = 3, dtype: str = "<f8", **kwargs
) -> CacheSource:
    """A cache on ``grid`` holding what :func:`.fixtures.array_grid` holds:
    ``level`` and, in the plane, ``flow`` (stored with two components), steps
    1/2 apart, as floats of ``dtype``, which hold every one of these values.
    """
    arrays = {"level": _stepped(grid, steps)}
    ranks = {}
    if grid.dimension == 2:
        arrays["flow"] = _stepped(grid, steps, vector=True)[..., :2]
        ranks["flow"] = "vector"
    directory = write_cache(
        tmp_path / "cache",
        arrays,
        origin=grid.origin,
        spacing=grid.spacing,
        step=(1, 2),
        ranks=ranks,
        units={"level": "K", "flow": "u/s"},
        dtype=dtype,
        **kwargs,
    )
    return CacheSource(directory)


def _array(grid: Grid, steps: int = 3, **kwargs) -> ArraySource:
    channels = {"level": _stepped(grid, steps)}
    units = {"level": "K"}
    if grid.dimension == 2:
        channels["flow"] = _stepped(grid, steps, vector=True)
        units["flow"] = "u/s"
    return ArraySource(grid, channels, units=units, step=0.5, **kwargs)


def _positions(grid: Grid, n: int = 200) -> np.ndarray:
    """Positions over the grid's span and a little past it, some on samples."""
    rng = np.random.default_rng(len(grid.shape))
    low = np.array(grid.origin) - np.array(grid.spacing)
    high = low + np.array(grid.spacing) * (np.array(grid.shape) + 1)
    found = rng.uniform(low, high, (n, grid.dimension))
    on = [grid.from_grid(cell)[: grid.dimension] for cell in np.ndindex(*grid.shape)]
    return np.vstack([found, np.array(on)])


TIMES = [Fraction(k, 8) for k in range(-1, 10)]


@pytest.mark.parametrize("grid", [PLANE, SPACE], ids=["plane", "space"])
@pytest.mark.parametrize("interpolation", ["nearest", "linear"])
@pytest.mark.parametrize("between", ["previous", "nearest", "linear"])
@pytest.mark.parametrize("dtype", ["<f4", "<f8"])
def test_a_cache_reads_as_an_array_source_of_its_values(
    tmp_path, grid, interpolation, between, dtype
):
    cache = _cache(
        tmp_path, grid, dtype=dtype, interpolation=interpolation, between=between
    )
    held = _array(grid, interpolation=interpolation, between=between)
    assert cache.span() == held.span() == (Fraction(0), Fraction(1))
    assert dict(cache.channels()) == dict(held.channels())
    assert cache.domain() == held.domain()
    positions = _positions(grid)
    for channel in cache.channels():
        for time in TIMES:
            ours = cache.read(channel, positions, time, cells=True)
            theirs = held.read(channel, positions, time, cells=True)
            assert np.array_equal(ours.values, theirs.values, equal_nan=True)
            assert np.array_equal(ours.inside, theirs.inside)
            assert (ours.time_outside, ours.how, ours.cells) == (
                theirs.time_outside,
                theirs.how,
                theirs.cells,
            )
            if not ours.time_outside:
                assert np.array_equal(
                    cache.grid_values(channel, time), held.grid_values(channel, time)
                )


def test_a_step_is_handed_over_detached_and_a_later_change_is_refused(tmp_path):
    cache = _cache(tmp_path, PLANE)
    step = cache.grid_values("level", Fraction(1, 2))
    assert not np.shares_memory(step, cache._mapped("level"))
    assert step.dtype == np.float64
    assert not step.flags.writeable
    with pytest.raises(ValueError):
        step[0, 0] = 1.0
    kept = np.array(step)
    path = Path(cache.directory) / "level.npy"
    data = bytearray(path.read_bytes())
    data[-8:] = np.float64(7.0).tobytes()
    with open(path, "r+b") as opened:
        opened.write(bytes(data))
    # What was handed over is what was checked; the next read is refused.
    assert np.array_equal(step, kept)
    with pytest.raises(RaisedFinding) as raised:
        cache.grid_values("level", Fraction(1, 2))
    _changed(raised.value, "level.npy")
    # A plane vector stored with two components comes back with three.
    flow = cache.grid_values("flow", Fraction(1, 2))
    assert flow.shape == (*PLANE.shape, 3)
    assert not flow[..., 2].any()
    assert not flow.flags.writeable


def test_reading_a_large_cache_never_holds_a_whole_file(tmp_path):
    grid = Grid((64, 64, 64), (0, 0, 0), 1.0)
    steps = 8
    level = np.zeros((steps, *grid.shape), dtype="<f4")
    level[:, 10, 20, 30] = np.arange(steps)
    directory = write_cache(
        tmp_path / "large",
        {"level": level},
        origin=grid.origin,
        spacing=(1, 1, 1),
        step=(1, 1),
    )
    size = os.path.getsize(directory / "level.npy")
    assert size > 8 * 2**20
    del level
    tracemalloc.start()
    try:
        cache = CacheSource(directory)
        found = cache.read("level", np.array([[10.0, 20.0, 30.0]]), Fraction(5, 2))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert found.values[0] == pytest.approx(2.5)
    assert peak < size / 4


def test_a_cache_in_space_answers_its_closed_form_within_its_tolerance():
    cache = CacheSource("fixture:moving-blob")
    manifest = load_asset("fixture:moving-blob").manifest
    assert (cache.dimension, cache.grid.shape) == (3, (25, 13, 13))
    rng = np.random.default_rng(3)
    for tick in (0, 5, 61, 119):
        t = Fraction(tick, 60)
        points = BLOB.centre(float(t)) + rng.uniform(-0.7, 0.7, (40, 3))
        for name, closed in (("density", BLOB.density), ("flux", BLOB.flux)):
            bound = manifest.cache.channel(name).tolerance
            found = cache.read(name, points, t)
            assert found.inside.all()
            assert np.abs(found.values - closed(points, float(t))).max() <= bound
    assert cache.grid_values("flux", Fraction(1)).shape == (25, 13, 13, 3)


def test_outside_its_steps_and_its_grid_a_cache_reads_nothing(tmp_path):
    cache = _cache(tmp_path, PLANE)
    early = cache.read("level", np.array([[-1.0, 0.5]]), Fraction(-1, 60))
    late = cache.read("level", np.array([[-1.0, 0.5]]), Fraction(61, 60))
    assert early.time_outside
    assert late.time_outside
    assert np.isnan(late.values).all()
    beyond = cache.read("level", np.array([[-1.2, 0.5]]), Fraction(0))
    assert not beyond.time_outside
    assert not beyond.inside[0]
    with pytest.raises(ValueError, match="outside"):
        cache.grid_values("level", Fraction(2))


def test_a_cache_is_keyed_by_its_asset_s_digest_wherever_it_lies(tmp_path):
    first = _cache(tmp_path, PLANE)
    moved = tmp_path / "elsewhere"
    shutil.copytree(first.directory, moved)
    again = CacheSource(moved)
    assert again == first
    assert hash(again) == hash(first)
    assert again.key == first.key
    other = CacheSource("fixture:moving-bump")
    assert other != first
    assert other.digest == load_asset("fixture:moving-bump").digest


def test_a_cache_survives_pickling_and_reads_as_before(tmp_path):
    cache = _cache(tmp_path, PLANE)
    copied = pickle.loads(pickle.dumps(cache))
    assert copied == cache
    point = np.array([[-0.75, 0.625]])
    assert np.array_equal(
        copied.read("level", point, Fraction(1, 4)).values,
        cache.read("level", point, Fraction(1, 4)).values,
    )
    with pytest.raises(AttributeError):
        copied.steps = 4


def test_only_an_asset_of_the_kind_cache_is_a_cache():
    with pytest.raises(TypeError, match="kind cache"):
        CacheSource("fixture:numbered-clip")


def _changed(error: RaisedFinding, file: str) -> None:
    assert error.code == "cache.changed"
    assert error.detail["file"] == file
    assert error.detail["expected"] != error.detail["found"]


def test_a_file_changed_in_place_after_it_was_mapped_is_refused_before_a_read(
    tmp_path,
):
    cache = _cache(tmp_path, PLANE)
    point = np.array([[-1.0, 0.5]])
    assert cache.read("level", point, Fraction(0)).values[0] == 0.0
    path = Path(cache.directory) / "level.npy"
    data = bytearray(path.read_bytes())
    data[-8:] = np.float64(7.0).tobytes()
    with open(path, "r+b") as opened:
        opened.write(bytes(data))
    with pytest.raises(RaisedFinding) as raised:
        cache.read("level", point, Fraction(0))
    _changed(raised.value, "level.npy")
    # The other channel's file is as it was, and still read.
    assert cache.read("flow", point, Fraction(0)).values[0].tolist() == [0, 0, 0]


def test_a_file_replaced_after_the_cache_was_made_is_refused(tmp_path):
    cache = _cache(tmp_path, PLANE)
    path = Path(cache.directory) / "level.npy"
    replaced = np.load(path) + 1
    staged = path.with_name("staged.npy")
    np.save(staged, replaced)
    os.replace(staged, path)
    with pytest.raises(RaisedFinding) as raised:
        cache.grid_values("level", Fraction(0))
    _changed(raised.value, "level.npy")


def test_a_32_bit_cache_blends_its_steps_in_64_bits(tmp_path):
    """Two neighbouring floats of 32 bits whose mean only 64 bits hold."""
    level = np.full((2, 2, 2), 16777216.0)
    level[1] = 16777218.0
    directory = write_cache(
        tmp_path / "wide", {"level": level}, origin=(0, 0), spacing=(1, 1), step=(1, 1)
    )
    cache = CacheSource(directory)
    assert (cache.grid_values("level", Fraction(1, 2)) == 16777217.0).all()
    found = cache.read("level", np.array([[0.5, 0.5]]), Fraction(1, 2))
    assert found.values[0] == 16777217.0


def test_a_file_replaced_by_a_link_after_loading_is_refused(tmp_path):
    cache = _cache(tmp_path, PLANE)
    path = Path(cache.directory) / "level.npy"
    elsewhere = tmp_path / "elsewhere.npy"
    os.replace(path, elsewhere)
    path.symlink_to(elsewhere)
    with pytest.raises(RaisedFinding) as raised:
        cache.read("level", np.array([[-1.0, 0.5]]), Fraction(0))
    assert raised.value.code == "asset.remote"


def test_a_file_touched_but_unchanged_is_digested_again_and_read(tmp_path):
    cache = _cache(tmp_path, PLANE)
    path = Path(cache.directory) / "level.npy"
    point = np.array([[-0.5, 0.75]])
    before = cache.read("level", point, Fraction(1, 2)).values[0]
    stat = path.stat()
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
    assert cache.read("level", point, Fraction(1, 2)).values[0] == before
