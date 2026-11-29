"""Model import (B6), clause by clause. What needs no drawing is here: a
model file that cannot be read is a named finding, never an empty space;
material data the engine does not use is reported once, as a named finding;
and two materials under one node stay two primitives in their two colours.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from arachne.assets import load_asset
from arachne.assets.fixtures import models
from arachne.assets.gltf import read_glb
from arachne.lint.raised import RaisedFinding
from arachne.session import Session

from . import model_scenes

SCENES = Path(model_scenes.__file__)
SMALL = {"pixel_width": 96, "pixel_height": 54, "frame_rate": 4}


@pytest.mark.parametrize("name", ["truncated-model", "two-file-model", "missing-part"])
def test_a_model_file_that_cannot_be_read_is_a_named_finding(name):
    with pytest.raises(RaisedFinding) as raised:
        load_asset(f"fixture:{name}")
    finding = raised.value
    assert finding.code == "model.unreadable"
    assert finding.severity == "error"
    assert finding.detail["asset"] == f"fixture:{name}"
    assert finding.detail["file"] in models.build(name)
    assert finding.detail["reason"]


def _lint(scene: str) -> list:
    session = Session.open(SCENES, scene, config=SMALL)
    try:
        return list(session.lint().findings)
    finally:
        session.close()


def test_material_data_the_engine_does_not_use_is_reported_once():
    found = [f for f in _lint("LoadsAShinyModel") if f.code == "model.material_unused"]
    assert len(found) == 1
    (finding,) = found
    assert finding.severity == "note"
    assert dict(finding.detail) == {
        "asset": "fixture:shiny-box",
        "materials": ["Shiny"],
        "fields": [
            "emissiveFactor",
            "extension KHR_materials_clearcoat",
            "metallicFactor",
            "roughnessFactor",
        ],
    }
    assert "the material Shiny (metallicFactor" in finding.message


def test_a_model_with_nothing_unused_is_reported_nothing():
    assert not [f for f in _lint("LoadsAPlainModel") if f.code.startswith("model.")]


def test_two_materials_under_one_node_stay_two_primitives_in_their_colours():
    scene = read_glb(models.build("nested-box")["nested-box.glb"])
    core = scene.nodes[2]
    cap, side = scene.meshes[core.mesh].primitives
    assert scene.materials[cap.material].base_color[:3] == (0.75, 0.125, 0.125)
    assert scene.materials[side.material].base_color[:3] == (0.125, 0.25, 0.75)
    # The top and bottom are one material, the four sides the other.
    assert (len(cap.triangles), len(side.triangles)) == (4, 8)
