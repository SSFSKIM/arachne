"""base-head's comparison of two commits' passes, and the reviewed allowlist through which a
declared change admits movie bytes that differ: only a movie's, only where the scene's frames,
repeat counts, session frames, partial-movie keys and ordered cache look-ups are all equal, and
only under an entry whose commit lies between the base and the head.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "gpu" / "ci" / "base_head_compare.py"

PIN = "a" * 40
OTHER = "b" * 40
MOVIE = "media/S/videos/S/270p15/S.mp4"
PARTIAL = "media/S/videos/S/270p15/partial_movie_files/S/k1.mp4"
IMAGE = "media/S/images/S.png"
ENTRY = {
    "commit": PIN,
    "change": "movie-bytes",
    "reason": "The encoder's thread settings are pinned.",
}


@pytest.fixture
def compare():
    spec = importlib.util.spec_from_file_location("base_head_compare", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def drawn(*, frames=(("f1", 1), ("f2", 3)), key="k1", found=False, **files):
    """One arm's pass of one scene ``S``."""
    published = {MOVIE: "m", PARTIAL: "p", IMAGE: "i"}
    published.update(files)
    return {
        "frames": {"S": [list(frame) for frame in frames]},
        "session": {"S": ["s0", "s1"]},
        "keys": {"S": [key]},
        "lookups": {"S": [[key, found]]},
        "files": published,
    }


def between(commit, ref):
    """The history the tests assume: ``PIN`` is in the head, not in the base."""
    return commit == PIN and ref == "head"


def in_force(compare, *entries):
    return compare.in_force(list(entries), "base", "head", between)


def moved(**files):
    """``drawn`` with a published file's digest replaced: ``movie="m2"`` and so on."""
    names = {"movie": MOVIE, "partial": PARTIAL, "image": IMAGE}
    return {names[key]: value for key, value in files.items()}


def test_equal_passes_have_no_problem(compare):
    assert compare.compare(drawn(), drawn(), [], "cold") == ([], [])


def test_an_undeclared_movie_byte_difference_is_refused(compare):
    problems, admitted = compare.compare(
        drawn(), drawn(**moved(movie="m2")), in_force(compare), "cold"
    )
    assert problems == [f"cold: published files of {MOVIE} differ"]
    assert admitted == []


def test_the_declared_change_admits_movie_bytes_where_everything_drawn_is_equal(
    compare,
):
    problems, admitted = compare.compare(
        drawn(),
        drawn(**moved(movie="m2", partial="p2")),
        in_force(compare, ENTRY),
        "cold",
    )
    assert problems == []
    assert [name for name, _ in admitted] == [MOVIE, PARTIAL]
    assert all(entry["commit"] == PIN for _, entry in admitted)


@pytest.mark.parametrize(
    "head",
    [
        drawn(frames=(("f1", 1), ("f3", 3)), **moved(movie="m2")),
        drawn(frames=(("f1", 1), ("f2", 2)), **moved(movie="m2")),
        drawn(key="k2", **moved(movie="m2")),
        drawn(found=True, **moved(movie="m2")),
    ],
    ids=["frames", "repeat counts", "keys", "look-ups"],
)
def test_the_declared_change_refuses_movie_bytes_where_something_drawn_differs(
    compare, head
):
    problems, admitted = compare.compare(
        drawn(), head, in_force(compare, ENTRY), "cold"
    )
    assert f"cold: published files of {MOVIE} differ" in problems
    assert admitted == []


def test_the_declared_change_refuses_movie_bytes_where_session_frames_differ(compare):
    head = drawn(**moved(movie="m2"))
    head["session"]["S"] = ["s0", "s9"]
    problems, admitted = compare.compare(
        drawn(), head, in_force(compare, ENTRY), "cold"
    )
    assert problems == [
        "cold: session frames of S differ",
        f"cold: published files of {MOVIE} differ",
    ]
    assert admitted == []


def test_the_declared_change_admits_no_other_file(compare):
    problems, admitted = compare.compare(
        drawn(), drawn(**moved(image="i2")), in_force(compare, ENTRY), "cold"
    )
    assert problems == [f"cold: published files of {IMAGE} differ"]
    assert admitted == []


def test_the_declared_change_admits_no_movie_one_arm_lacks(compare):
    head = drawn()
    del head["files"][PARTIAL]
    problems, _ = compare.compare(drawn(), head, in_force(compare, ENTRY), "cold")
    assert problems == [f"cold: published files of {PARTIAL} differ"]


def test_an_entry_for_another_commit_admits_nothing(compare):
    entry = dict(ENTRY, commit=OTHER)
    assert in_force(compare, entry) == []
    problems, admitted = compare.compare(
        drawn(), drawn(**moved(movie="m2")), in_force(compare, entry), "cold"
    )
    assert problems == [f"cold: published files of {MOVIE} differ"]
    assert admitted == []


def test_an_entry_the_base_already_holds_admits_nothing(compare):
    assert compare.in_force([ENTRY], "base", "head", lambda commit, ref: True) == []


def test_the_allowlist_reads_its_entries(compare, tmp_path):
    path = tmp_path / "allow.json"
    path.write_text(json.dumps({"entries": [ENTRY]}))
    assert compare.read_allowlist(path) == [ENTRY]


@pytest.mark.parametrize(
    "entry",
    [
        dict(ENTRY, commit="a" * 12),
        dict(ENTRY, commit="A" * 40),
        dict(ENTRY, change="any-bytes"),
        dict(ENTRY, reason=""),
        {"commit": PIN, "change": "movie-bytes"},
        dict(ENTRY, frames="any"),
    ],
    ids=["short commit", "not hex", "unknown change", "no reason", "missing", "extra"],
)
def test_a_malformed_entry_is_refused(compare, tmp_path, entry):
    path = tmp_path / "allow.json"
    path.write_text(json.dumps({"entries": [entry]}))
    with pytest.raises(ValueError, match="allowlist"):
        compare.read_allowlist(path)


def test_the_committed_allowlist_is_well_formed(compare):
    compare.read_allowlist(compare.ALLOWLIST)
