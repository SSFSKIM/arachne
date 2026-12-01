"""The kind ``cache``: its manifest, its admission's three checks, strict
loading, the findings every asset raises, and a cache's files read through
in bounded chunks, never whole.
"""

from __future__ import annotations

import copy
import hashlib
import io
import json
import os
import subprocess
import sys
import tracemalloc
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from arachne.assets import admit, load_asset
from arachne.assets.caches import CHUNK, measure, streamed_digest
from arachne.assets.fixtures import caches
from arachne.assets.manifest import (
    CACHE_VERSION,
    MANIFEST,
    digest,
    parse_manifest,
    read_json,
)
from arachne.assets.reader import CACHE_CHECKS, checks_for
from arachne.lint.raised import RaisedFinding

from ..helpers.caches import PROVENANCE, cache_document, npy, write_cache

LEVEL = np.arange(2 * 4 * 3, dtype=float).reshape(2, 4, 3)


def _document() -> dict:
    return cache_document(
        {"level": npy(LEVEL)},
        shape=(4, 3),
        origin=(0.0, 0.0),
        spacing=(0.5, 0.25),
        step=(1, 10),
        steps=2,
    )


def _refusal(document: dict) -> RaisedFinding:
    with pytest.raises(RaisedFinding) as raised:
        parse_manifest(document, "a-cache")
    return raised.value


def test_the_fixtures_are_caches_admitted_by_the_three_checks():
    assert CACHE_CHECKS == ("cache_reads", "cache_shapes", "cache_finite")
    for name in ("moving-bump", "moving-blob"):
        asset = load_asset(f"fixture:{name}")
        assert (asset.kind, asset.manifest.manifest_version) == ("cache", "1.3")
        assert CACHE_VERSION == "1.3"
        assert checks_for(asset.manifest) == CACHE_CHECKS
        report = admit(asset)
        assert report.passed
        assert report.digest == asset.digest
        assert [r.name for r in report.results] == list(CACHE_CHECKS)


@pytest.mark.parametrize("name", sorted(caches.DEFECTS))
def test_each_planted_defect_fails_its_checks_and_no_other(name):
    report = admit(caches.provision(name))
    failed = tuple(r.name for r in report.results if not r.passed)
    assert failed == caches.DEFECTS[name]
    with pytest.raises(RaisedFinding) as raised:
        load_asset(f"fixture:{name}")
    assert raised.value.code == "asset.unadmitted"
    assert raised.value.detail["reason"] == "failing"


def test_a_fixture_is_written_once_a_process():
    directory = caches.provision("moving-bump")
    written = (directory / "density.npy").stat().st_mtime_ns
    assert caches.provision("moving-bump") == directory
    load_asset("fixture:moving-bump")
    assert (directory / "density.npy").stat().st_mtime_ns == written


def test_the_manifest_reads_the_kind_cache():
    manifest = parse_manifest(_document(), "a-cache")
    cache = manifest.cache
    assert cache is not None
    assert (cache.shape, cache.origin, cache.spacing) == ((4, 3), (0, 0), (0.5, 0.25))
    assert (cache.step, cache.steps) == (Fraction(1, 10), 2)
    assert (cache.interpolation, cache.between) == ("linear", "linear")
    (channel,) = cache.channels
    assert (channel.name, channel.rank, channel.unit, channel.file) == (
        "level",
        "scalar",
        "1",
        "level.npy",
    )
    assert channel.tolerance is None
    assert manifest.files() == ("level.npy",)
    assert (manifest.extent.width, manifest.extent.height) == (2.0, 0.75)
    with pytest.raises(ValueError, match="no canvas"):
        _ = manifest.size


@pytest.mark.parametrize(
    "member",
    [
        "cache",
        "cache.grid",
        "cache.grid.shape",
        "cache.grid.origin",
        "cache.grid.spacing",
        "cache.time",
        "cache.time.step",
        "cache.time.steps",
        "cache.channels",
        "cache.channels[0].name",
        "cache.channels[0].rank",
        "cache.channels[0].unit",
        "cache.channels[0].file",
        "cache.channels[0].digest",
    ],
)
def test_a_cache_missing_its_metadata_is_refused_naming_the_member(member):
    document = _document()
    holder, *path = member.replace("[0]", ".0").split(".")
    found = document[holder]
    for part in path[:-1]:
        found = found[int(part)] if part.isdigit() else found[part]
    if path:
        del found[path[-1]]
    else:
        del document[holder]
    error = _refusal(document)
    assert error.code == "cache.metadata_missing"
    assert error.detail == {"asset": "a-cache", "member": member}


def test_a_cache_with_no_channel_is_missing_its_metadata():
    document = _document()
    document["cache"]["channels"] = []
    error = _refusal(document)
    assert (error.code, error.detail["member"]) == (
        "cache.metadata_missing",
        "cache.channels",
    )


@pytest.mark.parametrize(
    ("change", "member"),
    [
        (lambda c: c["grid"].update(shape=[4, 3, 2, 1]), "cache.grid.shape"),
        (lambda c: c["grid"].update(shape=[4, 0]), "cache.grid.shape"),
        (lambda c: c["grid"].update(origin=[0.0]), "cache.grid.origin"),
        (lambda c: c["grid"].update(spacing=[0.5, 0]), "cache.grid.spacing"),
        (lambda c: c["time"].update(step=[1, 0]), "cache.time.step"),
        (lambda c: c["time"].update(step=0.1), "cache.time.step"),
        (lambda c: c["time"].update(steps=0), "cache.time.steps"),
        (lambda c: c.update(interpolation="cubic"), "cache.interpolation"),
        (lambda c: c.update(between="spline"), "cache.between"),
        (lambda c: c["channels"][0].update(rank="tensor"), "cache.channels[0].rank"),
        (lambda c: c["channels"][0].update(unit="name"), "cache.channels[0].unit"),
        (lambda c: c["channels"][0].update(unit="m s"), "cache.channels[0].unit"),
        (lambda c: c["channels"][0].update(digest="abc"), "cache.channels[0].digest"),
        (
            lambda c: c["channels"][0].update(tolerance=-1),
            "cache.channels[0].tolerance",
        ),
        (
            lambda c: c["channels"].append(dict(c["channels"][0])),
            "cache.channels[1].name",
        ),
        (
            lambda c: c["channels"].append({**c["channels"][0], "name": "other"}),
            "cache.channels[1].file",
        ),
    ],
)
def test_a_cache_s_malformed_metadata_is_an_invalid_manifest(change, member):
    document = _document()
    change(document["cache"])
    error = _refusal(document)
    assert (error.code, error.detail["member"]) == ("asset.manifest_invalid", member)


@pytest.mark.parametrize(
    ("size", "member"),
    [
        ({"width": 2.0, "height": 1.0}, "size.height"),
        ({"width": 2.0, "height": 0.75, "depth": 1.0}, "size.depth"),
        ({"width": 2.0}, "size.height"),
    ],
)
def test_a_cache_s_size_is_its_grid_s_extent(size, member):
    document = _document()
    document["size"] = size
    error = _refusal(document)
    assert (error.code, error.detail["member"]) == ("asset.manifest_invalid", member)


# Loading: the findings every asset raises, and strict loading


def _written(tmp_path: Path, **kwargs) -> Path:
    return write_cache(
        tmp_path / "cache",
        {"level": LEVEL},
        origin=(0.0, 0.0),
        spacing=(0.5, 0.25),
        step=(1, 10),
        **kwargs,
    )


def test_a_cache_without_a_manifest_or_a_file_is_refused_as_any_asset(tmp_path):
    directory = _written(tmp_path)
    (directory / "level.npy").unlink()
    with pytest.raises(RaisedFinding) as raised:
        load_asset(directory)
    assert raised.value.code == "asset.file_missing"
    (directory / MANIFEST).unlink()
    with pytest.raises(RaisedFinding) as raised:
        load_asset(directory)
    assert raised.value.code == "asset.manifest_missing"


def test_a_cache_file_outside_its_directory_or_not_a_file_is_refused(tmp_path):
    directory = _written(tmp_path)
    path = directory / MANIFEST
    document = read_json(path.read_bytes())
    for name, code in (
        ("https://example.org/level.npy", "asset.remote"),
        ("../level.npy", "asset.remote"),
    ):
        changed = copy.deepcopy(document)
        changed["cache"]["channels"][0]["file"] = name
        path.write_text(json.dumps(changed), "utf-8")
        with pytest.raises(RaisedFinding) as raised:
            load_asset(directory)
        assert raised.value.code == code, name
    path.write_text(json.dumps(document), "utf-8")
    (directory / "level.npy").unlink()
    (directory / "level.npy").mkdir()
    with pytest.raises(RaisedFinding) as raised:
        load_asset(directory)
    assert raised.value.code == "asset.unreadable"


def test_a_cache_loads_only_admitted_at_its_digest(tmp_path):
    directory = _written(tmp_path, admitted=False)
    with pytest.raises(RaisedFinding) as raised:
        load_asset(directory)
    assert raised.value.detail["reason"] == "unchecked"
    admitted = _written(tmp_path)
    asset = load_asset(admitted)
    changed = np.array(LEVEL)
    changed[1, 3, 2] = 0.5
    (admitted / "level.npy").write_bytes(npy(changed))
    with pytest.raises(RaisedFinding) as raised:
        load_asset(admitted)
    assert (raised.value.code, raised.value.detail["reason"]) == (
        "asset.unadmitted",
        "digest",
    )
    assert raised.value.detail["expected"] != asset.digest


def test_the_streamed_digest_is_the_asset_digest_of_the_same_bytes():
    directory = caches.provision("moving-bump")
    document = read_json((directory / MANIFEST).read_bytes())
    files = {
        name: (directory / name).read_bytes() for name in ("density.npy", "flux.npy")
    }
    found, measures = streamed_digest(document, directory, files, "moving-bump")
    assert found == digest(document, files) == load_asset(directory).digest
    assert measures["density.npy"].size == len(files["density.npy"])


def test_loading_and_admitting_never_hold_a_whole_file(tmp_path):
    level = np.zeros((8, 64, 64, 64))
    directory = write_cache(
        tmp_path / "large",
        {"level": level},
        origin=(0, 0, 0),
        spacing=(1, 1, 1),
        step=(1, 1),
    )
    size = (directory / "level.npy").stat().st_size
    assert size > 8 * CHUNK
    del level
    for step in (lambda: load_asset(directory), lambda: admit(directory)):
        tracemalloc.start()
        try:
            step()
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert peak < 2 * CHUNK


# Admission's checks of a file's form


def _admitted_with(tmp_path: Path, data: bytes, **kwargs) -> dict:
    directory = _written(tmp_path, admitted=False, **kwargs)
    (directory / "level.npy").write_bytes(data)
    path = directory / MANIFEST
    document = read_json(path.read_bytes())
    document["cache"]["channels"][0]["digest"] = (
        "sha256:" + hashlib.sha256(data).hexdigest()
    )
    path.write_text(json.dumps(document), "utf-8")
    return {r.name: r for r in admit(directory).results}


@pytest.mark.parametrize(
    ("data", "why"),
    [
        (npy(LEVEL, ">f4"), "<f4 or <f8"),
        (npy(LEVEL, "<i4"), "<f4 or <f8"),
        (b"not a .npy file", "not a .npy"),
        (npy(LEVEL)[:-4], "bytes of values"),
    ],
    ids=["big-endian", "integers", "not-npy", "cut-short"],
)
def test_a_file_not_in_the_admitted_form_fails_cache_reads(tmp_path, data, why):
    results = _admitted_with(tmp_path, data)
    assert not results["cache_reads"].passed
    assert why in results["cache_reads"].failure
    assert not results["cache_shapes"].passed
    assert results["cache_shapes"].failure.startswith("not measured")


def test_an_array_in_fortran_order_fails_cache_reads(tmp_path):
    found = io.BytesIO()
    np.lib.format.write_array(found, np.asfortranarray(LEVEL.astype("<f4")))
    results = _admitted_with(tmp_path, found.getvalue())
    assert "Fortran" in results["cache_reads"].failure


def test_a_file_whose_digest_its_channel_does_not_list_fails_cache_reads(tmp_path):
    directory = _written(tmp_path, admitted=False)
    path = directory / MANIFEST
    document = read_json(path.read_bytes())
    document["cache"]["channels"][0]["digest"] = "sha256:" + "0" * 64
    path.write_text(json.dumps(document), "utf-8")
    results = {r.name: r for r in admit(directory).results}
    assert "lists sha256:000" in results["cache_reads"].failure
    # Nothing is measured of bytes that are not the ones listed.
    assert results["cache_shapes"].failure.startswith("not measured")
    assert results["cache_finite"].failure.startswith("not measured")


def _npy_header(version: tuple[int, int], length: int, text: bytes = b"") -> bytes:
    width = 2 if version == (1, 0) else 4
    return b"\x93NUMPY" + bytes(version) + length.to_bytes(width, "little") + text


def test_a_header_stated_longer_than_numpy_reads_is_refused_unread(tmp_path):
    data = _npy_header((2, 0), 2**31) + b" " * 64
    results = _admitted_with(tmp_path, data)
    assert "states 2147483648 bytes" in results["cache_reads"].failure


def test_a_header_whose_shape_overflows_is_refused_by_its_size(tmp_path):
    text = b"{'descr': '<f4', 'fortran_order': False, 'shape': (2, 4294967296, 2147483648), }"
    text += b" " * (-(len(text) + 11) % 64) + b"\n"
    results = _admitted_with(tmp_path, _npy_header((1, 0), len(text), text))
    assert "bytes of values" in results["cache_reads"].failure


def test_a_plane_vector_is_stored_with_two_components(tmp_path):
    flow = np.zeros((2, 4, 3, 3))
    directory = write_cache(
        tmp_path / "three",
        {"flow": flow},
        origin=(0.0, 0.0),
        spacing=(0.5, 0.25),
        step=(1, 10),
        ranks={"flow": "vector"},
        admitted=False,
    )
    results = {r.name: r for r in admit(directory).results}
    assert "(2, 4, 3, 2)" in results["cache_shapes"].failure


def test_the_finite_check_reads_values_across_chunks(tmp_path):
    values = np.zeros(3 * CHUNK // 8 + 5)
    values[-1] = np.inf
    directory = tmp_path / "file"
    directory.mkdir()
    (directory / "values.npy").write_bytes(npy(values, "<f8"))
    found = measure(directory, "values.npy", "a-cache", finite=True)
    assert found.finite is False
    assert found.form is None
    values[-1] = 0
    (directory / "values.npy").write_bytes(npy(values, "<f8"))
    assert measure(directory, "values.npy", "a-cache", finite=True).finite is True


def test_the_admission_command_admits_a_cache(tmp_path):
    directory = _written(tmp_path, admitted=False)
    command = [sys.executable, "-m", "arachne.assets", "admit", str(directory)]
    env = {**os.environ, "PYTHONHASHSEED": "0"}
    shown = subprocess.run(command, capture_output=True, text=True, env=env)
    assert shown.returncode == 0, shown.stderr
    lines = shown.stdout.splitlines()
    assert lines[0].startswith("asset: test-cache 1 (cache) sha256:")
    assert lines[1:] == [
        "PASS cache_finite",
        "PASS cache_reads",
        "PASS cache_shapes",
        "admission: 3/3 pass",
    ]
    assert subprocess.run([*command, "--write"], env=env).returncode == 0
    load_asset(directory)


def test_provenance_is_required_as_for_any_asset():
    document = _document()
    document["provenance"] = {k: v for k, v in PROVENANCE.items() if k != "license"}
    assert _refusal(document).code == "asset.manifest_invalid"
