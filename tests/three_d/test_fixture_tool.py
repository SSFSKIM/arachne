"""The fixture tool, proved on a reference it draws into a directory of the
test's own: ``regenerate`` writes a fixtures directory that ``verify`` passes
byte for byte on this platform; ``verify`` fails on one planted pixel and says
where it compared; ``write`` gives one stream twice; and the committed index
verifies.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from . import fixtures
from .fixtures import scenes

pytest.importorskip("arachne_core")

#: The probe the tool is proved on, and one more.
PROBE = scenes.StreamUniform
NAME = PROBE.NAME
OTHER = scenes.GraphDeclared
LEAK_CHECK = Path(__file__).parents[2] / "scripts" / "leak_check.py"


def run(*argv: str) -> tuple[int, str]:
    out = io.StringIO()
    code = fixtures.main([str(arg) for arg in argv], out=out)
    return code, out.getvalue()


def _empty_root(path: Path) -> Path:
    path.mkdir(parents=True)
    fixtures.save_index(path, {"version": fixtures.INDEX_VERSION, "fixtures": []})
    return path


@pytest.fixture(scope="module")
def published(tmp_path_factory) -> Path:
    """A fixtures directory holding :data:`PROBE`, regenerated here."""
    base = tmp_path_factory.mktemp("published")
    out = base / "out"
    code, said = run(
        "regenerate", NAME, "--root", _empty_root(base / "root"), "--out", out
    )
    assert code == 0, said
    return out


@pytest.fixture
def copy(published, tmp_path) -> Path:
    """A copy of :func:`published` a test may change."""
    target = tmp_path / "fixtures"
    shutil.copytree(published, target)
    return target


def test_the_committed_fixtures_verify():
    code, said = run("verify")
    count = len(fixtures.entries())
    assert said.splitlines()[-1] == f"fixtures: {count}/{count} pass"
    assert code == 0, said


def test_a_regenerated_fixture_verifies_byte_for_byte_on_its_platform(copy):
    index = json.loads((copy / "index.json").read_text())
    (entry,) = index["fixtures"]
    assert entry["name"] == NAME
    assert entry["module"] == scenes.__name__
    assert entry["scene"] == PROBE.__name__
    assert entry["size"] == [scenes.WIDTH, scenes.HEIGHT]
    assert entry["draw_path"] == "core"
    assert entry["objects"], "the frame shows the probe's objects"
    assert entry["checks"] == [check.what for check in PROBE.CHECKS]
    assert entry["platform"] == fixtures.platform_info()
    code, said = run("verify", "--root", copy)
    assert said.splitlines() == [
        f"PASS {NAME} (bytes, on the index's platform)",
        "fixtures: 1/1 pass",
    ]
    assert code == 0


def test_a_reference_is_a_file_the_leak_check_admits(copy):
    spec = importlib.util.spec_from_file_location("leak_check", LEAK_CHECK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = fixtures.reference_path(copy, NAME).read_bytes()
    admitted, _ = module.npz_in_schema(data)
    assert admitted
    with np.load(fixtures.reference_path(copy, NAME)) as stored:
        frames = stored["frame_data"]
    assert frames.dtype == np.uint8
    assert frames.shape == (1, scenes.HEIGHT, scenes.WIDTH, 4)


def test_verify_fails_on_one_planted_pixel_and_names_where_it_compared(copy):
    path = fixtures.reference_path(copy, NAME)
    with np.load(path) as stored:
        frames = stored["frame_data"].copy()
    frames[0, 10, 20, 0] ^= 0xFF
    np.savez_compressed(path, frame_data=frames)
    code, said = run("verify", "--root", copy)
    first = said.splitlines()[0]
    here = fixtures.platform_info()
    assert first.startswith(f"FAIL {NAME}: frame 0: 1 pixels differ from the reference")
    assert "the first at 20,10" in first
    assert first.endswith(
        f"compared byte for byte on {here['runner']} {here['machine']}"
    )
    assert said.splitlines()[-1] == "fixtures: 0/1 pass"
    assert code == 1


def test_off_the_index_platform_verify_holds_the_checks_alone(copy):
    path = fixtures.reference_path(copy, NAME)
    with np.load(path) as stored:
        frames = stored["frame_data"].copy()
    frames[0, 10, 20, 0] ^= 0xFF
    np.savez_compressed(path, frame_data=frames)
    index = json.loads((copy / "index.json").read_text())
    index["fixtures"][0]["platform"]["runner"] = "elsewhere"
    (copy / "index.json").write_text(json.dumps(index))
    code, said = run("verify", "--root", copy)
    assert said.splitlines()[0].startswith(f"PASS {NAME} (checks only: drawn on ")
    assert code == 0


def test_verify_fails_where_an_object_the_index_lists_is_not_shown(copy):
    index = json.loads((copy / "index.json").read_text())
    index["fixtures"][0]["objects"].append("scenes.py:1#0")
    (copy / "index.json").write_text(json.dumps(index))
    code, said = run("verify", "--root", copy)
    assert "objects the index lists are not shown: scenes.py:1#0" in said
    assert code == 1


def test_write_gives_one_stream_twice(copy, tmp_path):
    outputs = []
    for attempt in ("first", "second"):
        code, said = run("write", NAME, "--root", copy, "--out", tmp_path / attempt)
        assert code == 0, said
        assert said.splitlines()[0] == (
            f"{NAME}: 1 frames at {scenes.WIDTH}x{scenes.HEIGHT}, "
            "stream sha256 equal to the index"
        )
        outputs.append(tmp_path / attempt)
    first, second = outputs
    assert (first / "stream.arxf").read_bytes() == (second / "stream.arxf").read_bytes()
    with (
        np.load(first / "frames.npz") as frames,
        np.load(fixtures.reference_path(copy, NAME)) as reference,
    ):
        np.testing.assert_array_equal(frames["frame_data"], reference["frame_data"])
    table = json.loads((first / "objects.json").read_text())["objects"]
    index = json.loads((copy / "index.json").read_text())
    assert set(index["fixtures"][0]["objects"]) <= {row["stable_id"] for row in table}
    assert all(isinstance(row["object"], int) for row in table)


def test_the_stream_file_reads_back_as_the_stream(copy, tmp_path):
    import arachne_core

    code, said = run("write", NAME, "--root", copy, "--out", tmp_path)
    assert code == 0, said
    deltas = arachne_core.read_xf(tmp_path / "stream.arxf")
    entry = fixtures.entries(copy)[NAME]
    digest = hashlib.sha256()
    for delta in deltas:
        digest.update(delta.to_bytes())
    assert digest.hexdigest() == entry["stream_sha256"]


def test_regenerate_writes_nothing_when_a_check_fails(tmp_path, monkeypatch):
    planted = scenes.Check("planted", lambda view: "it fails")
    monkeypatch.setattr(PROBE, "CHECKS", (planted,))
    out = tmp_path / "out"
    code, said = run(
        "regenerate", NAME, "--root", _empty_root(tmp_path / "root"), "--out", out
    )
    assert f"FAIL {NAME}: planted: it fails" in said
    assert code == 1
    assert not out.exists()


def test_regenerate_keeps_the_fixtures_it_does_not_draw(published, tmp_path):
    out = tmp_path / "out"
    code, said = run("regenerate", OTHER.NAME, "--root", published, "--out", out)
    assert code == 0, said
    assert sorted(fixtures.entries(out)) == sorted([NAME, OTHER.NAME])
    assert fixtures.reference_path(out, NAME).read_bytes() == (
        fixtures.reference_path(published, NAME).read_bytes()
    )


def test_list_names_every_known_probe(published):
    code, said = run("list", "--root", published)
    assert code == 0
    lines = said.splitlines()
    assert lines[0].startswith(
        f"{NAME}  {scenes.__name__}:{PROBE.__name__}  published "
    )
    for probe in scenes.PROBES:
        if probe.NAME != NAME:
            assert (
                f"{probe.NAME}  {scenes.__name__}:{probe.__name__}  (not published)"
                in lines
            )


def test_the_tool_refuses_to_run_under_another_hash_seed(monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", "1")
    assert run("list") == (2, "fixtures: run with PYTHONHASHSEED=0\n")


@pytest.mark.parametrize(
    ("frames", "said"),
    [
        (lambda f: f.astype(np.uint16), "are uint16, not uint8"),
        (lambda f: f[..., :3], "where the index implies"),
        (lambda f: np.concatenate([f, f]), "where the index implies"),
    ],
    ids=["not uint8", "three channels", "a frame too many"],
)
def test_verify_rejects_a_reference_in_another_form(copy, frames, said):
    path = fixtures.reference_path(copy, NAME)
    with np.load(path) as stored:
        changed = frames(stored["frame_data"])
    np.savez_compressed(path, frame_data=changed)
    code, out = run("verify", "--root", copy)
    assert out.splitlines()[0].startswith(f"FAIL {NAME}: the reference's frames ")
    assert said in out
    assert code == 1


def test_verify_rejects_a_reference_holding_more_than_its_frames(copy):
    path = fixtures.reference_path(copy, NAME)
    with np.load(path) as stored:
        frames = stored["frame_data"]
    np.savez_compressed(path, frame_data=frames, extra=frames)
    code, out = run("verify", "--root", copy)
    assert "not frame_data alone" in out
    assert code == 1
