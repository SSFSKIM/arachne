"""The kind ``model``: its manifest member, its check set, its admission
by three checks, and its fixtures, generated and never committed.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import arachne
from arachne.assets import admit, load_asset
from arachne.assets.fixtures import models
from arachne.assets.manifest import (
    MODEL_VERSION,
    Box,
    ModelAnchorSpec,
    ModelPartSpec,
)
from arachne.assets.reader import FIXTURES, MODEL_CHECKS, checks_for, read_asset

from .helpers import edited, refused

ROOT = Path(arachne.__file__).resolve().parents[1]


def _copied(tmp_path: Path, name: str) -> Path:
    """The model fixture ``name``, copied into the test's own directory."""
    target = tmp_path / name
    shutil.copytree(models.provision(name), target)
    return target


def test_a_model_loads_with_its_member_and_box():
    asset = load_asset("fixture:nested-box")
    manifest = asset.manifest
    assert (asset.kind, manifest.manifest_version) == ("model", MODEL_VERSION)
    assert manifest.extent == Box(2.0, 2.0, 2.0)
    model = manifest.model
    assert (model.file, model.scale) == ("nested-box.glb", 1.0)
    assert model.parts == (
        ModelPartSpec("shell", 0),
        ModelPartSpec("lid", 1),
        ModelPartSpec("core", 2),
    )
    assert model.anchors[0] == ModelAnchorSpec("core-top", "core", (0.0, 0.5, 0.0))
    assert manifest.files() == ("nested-box.glb",)
    assert manifest.parts == manifest.anchors == ()
    # Its parts are the file's nodes by index; the names in the file are not
    # the interface.
    assert [node.name for node in asset.gltf.nodes] == ["Shell", "Lid", "Core"]
    with pytest.raises(ValueError, match="a model is not a rig"):
        manifest.size  # noqa: B018


def test_a_model_holds_its_three_checks():
    assert MODEL_CHECKS == ("model_reads", "parts_found", "anchor_off_part")
    assert checks_for(load_asset("fixture:nested-box").manifest) == MODEL_CHECKS


def test_the_fixtures_box_is_its_declared_size():
    asset = load_asset("fixture:nested-box")
    low, high = asset.gltf.box()
    box = asset.manifest.extent
    # The file's x, y (up) and z are the scene's width, height and depth.
    assert tuple(high - low) == (box.width, box.height, box.depth)


def test_a_model_without_its_checks_is_unadmitted(tmp_path):
    directory = edited(_copied(tmp_path, "nested-box"), lambda d: d.pop("checks"))
    assert (
        refused("asset.unadmitted", lambda: load_asset(directory)).detail["reason"]
        == "unchecked"
    )


def test_a_model_whose_record_lacks_a_check_of_its_kind_is_unadmitted(tmp_path):
    def drop(document):
        document["checks"]["results"] = [
            r for r in document["checks"]["results"] if r["name"] != "parts_found"
        ]

    directory = edited(_copied(tmp_path, "nested-box"), drop)
    error = refused("asset.unadmitted", lambda: load_asset(directory))
    assert error.detail["reason"] == "missing"
    assert error.detail["checks"] == ["parts_found"]


def test_a_rigs_check_set_does_not_admit_a_model(tmp_path):
    def rig_checks(document):
        document["checks"]["results"] = [
            {"name": name, "pass": True}
            for name in ("hole", "detached_part", "anchor_off_part")
        ]

    directory = edited(_copied(tmp_path, "nested-box"), rig_checks)
    error = refused("asset.unadmitted", lambda: load_asset(directory))
    assert error.detail["checks"] == ["model_reads", "parts_found"]


@pytest.mark.parametrize(
    ("edit", "member", "reason"),
    [
        (
            lambda m: m["anchors"][0].update(part="hinge"),
            "model.anchors[0].part",
            "there is no part 'hinge'",
        ),
        (
            lambda m: m["parts"][1].update(node=0),
            "model.parts[1].node",
            "the node 0 is named by another part",
        ),
        (
            lambda m: m["parts"][1].update(name="shell"),
            "model.parts[1].name",
            "'shell' is named twice",
        ),
        (
            lambda m: m["anchors"][0].update(at=[0, 1]),
            "model.anchors[0].at",
            "it must be a point, three numbers",
        ),
        (
            lambda m: m.update(parts=[]),
            "model.parts",
            "it must be a list of one or more",
        ),
        (lambda m: m.update(scale=0), "model.scale", "it must be above 0"),
    ],
)
def test_a_model_member_that_contradicts_itself_is_refused(
    tmp_path, edit, member, reason
):
    directory = edited(_copied(tmp_path, "nested-box"), lambda d: edit(d["model"]))
    error = refused("asset.manifest_invalid", lambda: read_asset(directory))
    assert (error.detail["member"], error.detail["reason"]) == (member, reason)


def test_a_canvas_on_a_model_is_refused(tmp_path):
    directory = edited(
        _copied(tmp_path, "nested-box"), lambda d: d["size"].update(origin=[0, 0])
    )
    error = refused("asset.manifest_invalid", lambda: read_asset(directory))
    assert error.detail["member"] == "size.origin"


def test_a_good_model_passes_its_three_checks():
    report = admit(models.provision("nested-box"))
    assert [(r.name, r.passed) for r in report.results] == [
        (name, True) for name in MODEL_CHECKS
    ]
    assert report.result("anchor_off_part").worst == 0


@pytest.mark.parametrize("name", sorted(models.DEFECTS))
def test_each_planted_model_defect_fails_its_own_checks_and_no_other(name):
    """Where the file cannot be parsed, the two checks after it are not
    measured, and fail with it; a part with no geometry is both unreadable
    and not found, each check with its own diagnosis.
    """
    report = admit(models.provision(name))
    failing = [r.name for r in report.results if not r.passed]
    assert failing == list(models.DEFECTS[name])
    if name in ("truncated-model", "two-file-model"):
        assert all(r.failure.startswith("not measured: ") for r in report.results[1:])
    if name == "missing-part":
        reads, found = report.results[:2]
        assert "a named part with no geometry under it" in reads.failure
        assert found.failure.startswith("the part lid is the node 1")
    recorded = json.loads((models.provision(name) / "manifest.json").read_text())
    assert recorded["checks"] == report.checks()


def test_an_anchor_off_its_part_is_found_by_its_distance():
    report = admit(models.provision("stray-anchor"))
    result = report.result("anchor_off_part")
    assert (result.worst, result.pose) == (0.375, "core-top")
    assert result.failure == (
        "core-top lies 0.375 from its part core, in the file's units (allowed"
        " 0.00390625)"
    )


def test_the_tool_admits_a_model_and_fails_a_planted_one():
    def tool(directory: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "arachne.assets", "admit", str(directory)],
            capture_output=True,
            text=True,
            cwd=ROOT,
            env={**os.environ},
            timeout=300,
        )

    good = models.provision("nested-box")
    done = tool(good)
    assert done.returncode == 0, done.stderr
    assert done.stdout.splitlines() == [
        f"asset: nested-box 1 (model) {read_asset(good).digest}",
        "PASS anchor_off_part",
        "PASS model_reads",
        "PASS parts_found",
        "admission: 3/3 pass",
    ]
    done = tool(models.provision("truncated-model"))
    assert done.returncode == 1, done.stderr
    assert "FAIL model_reads: it ends after" in done.stdout


def test_admission_checks_the_bytes_it_hashes(tmp_path):
    """A model is admitted on one read of its file: changed between that
    read and the checks, or after it was loaded, the report attests the
    bytes it measured.
    """
    from arachne.assets.admission import _check
    from arachne.assets.reader import _read_for_admission

    directory = _copied(tmp_path, "nested-box")
    loaded = load_asset(directory)
    snapshot = _read_for_admission(directory)
    cut = models.build("truncated-model")["truncated-model.glb"]
    (directory / "nested-box.glb").write_bytes(cut)
    report = _check(snapshot)
    assert report.passed
    assert report.digest == snapshot.digest == loaded.digest
    # The loaded asset is read again, as it now is.
    again = admit(loaded)
    assert not again.result("model_reads").passed
    assert again.digest != loaded.digest
    assert again.digest == _read_for_admission(directory).digest


def test_a_model_fixture_is_written_where_the_process_keeps_it():
    directory = models.provision("nested-box")
    assert FIXTURES not in directory.parents
    assert sorted(p.name for p in directory.iterdir()) == sorted(
        models.build("nested-box")
    )
    assert load_asset("fixture:nested-box").directory == directory


def test_an_unknown_fixture_names_the_model_fixtures_too():
    error = refused("asset.manifest_missing", lambda: load_asset("fixture:nested"))
    assert "nested-box" in str(error)
    assert "lidded-box" in str(error)


def test_the_note_keeps_a_material_named_like_the_files_marker(monkeypatch):
    """The file's own unused data and a material's are told apart by what
    carries them, not by a label a material's name could take.
    """
    import dataclasses

    import arachne.lint.raised as raised
    import arachne.timeline.recorder as recorder
    from arachne.assets import reader
    from arachne.assets.gltf import Material

    shiny = load_asset("fixture:shiny-box")
    renamed = dataclasses.replace(
        shiny.gltf, materials=(Material("the file", (0.75, 0.75, 0.5, 1.0)),)
    )
    notes: list[tuple[str, dict]] = []
    monkeypatch.setattr(recorder, "running", lambda: object())
    monkeypatch.setattr(
        raised, "found", lambda code, what, detail: notes.append((what, detail))
    )
    reader._material_note(dataclasses.replace(shiny, gltf=renamed), "a model")
    ((what, detail),) = notes
    assert detail["materials"] == ["the file"]
    assert "the material the file (metallicFactor" in what
    assert "; the file (extension KHR_materials_clearcoat)" not in what
    assert what.count("extension KHR_materials_clearcoat") == 2
