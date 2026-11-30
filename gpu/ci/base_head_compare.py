"""Compares the two commits of ``base_head.sh``, pass by pass: frames, keys, cache look-ups and
published files must be equal, and the warm pass must take plays from the cache.

Every pass runs under one hash seed (``base_head.sh``). A scene whose partial-movie keys still
differ between two passes of one commit leaves the comparison incomplete, and it fails: keys that
move from process to process can't show that the head moved none.

A change declared in the reviewed allowlist (:data:`ALLOWLIST`) admits one kind of difference, and
only while its entry is in force: while the commit it names is in the head and not in the base,
that is, in the pull request that brings it. The one kind, ``movie-bytes``, admits a movie's bytes
(a published or partial movie) that differ where its scene's raw frames with their repeat counts,
session frames, partial-movie keys and ordered cache look-ups are all equal in that pass: the same
pictures, handed to the writer in the same runs, encoded otherwise. Every other comparison stays
exact, and an entry for any other commit admits nothing.

``python3 base_head_compare.py <work> <base> <head>``
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
ALLOWLIST = HERE / "base_head_allow.json"

PARTS = {
    "frames": "raw frames",
    "session": "session frames",
    "keys": "partial-movie keys",
    "lookups": "cache look-ups",
    "files": "published files",
}

#: The kinds of change an allowlist entry may declare, and what each admits.
CHANGES = {
    "movie-bytes": "movie bytes, where the scene's frames, repeat counts, session frames,"
    " keys and ordered look-ups are equal",
}
#: What a scene draws: a movie's bytes may differ only where all of it is equal.
DRAWN = ("frames", "session", "keys", "lookups")
MOVIES = (".mp4", ".mov", ".webm")
FIELDS = {"commit", "change", "reason"}


def read_allowlist(path: Path) -> list[dict]:
    """The entries of the allowlist at ``path``; a malformed one raises ``ValueError``."""
    entries = json.loads(path.read_text())["entries"]
    for entry in entries:
        if set(entry) != FIELDS:
            raise ValueError(
                f"allowlist entry {entry} must have exactly {sorted(FIELDS)}"
            )
        if not re.fullmatch(r"[0-9a-f]{40}", entry["commit"]):
            raise ValueError(f"allowlist entry {entry} must name a full commit id")
        if entry["change"] not in CHANGES:
            raise ValueError(f"allowlist entry {entry} declares no known change")
        if not entry["reason"].strip():
            raise ValueError(f"allowlist entry {entry} must give its reason")
    return entries


def contains(commit: str, ref: str) -> bool:
    """Whether ``ref``'s history, as this clone holds it, holds ``commit``."""
    found = subprocess.run(
        ["git", "merge-base", "--is-ancestor", commit, ref], capture_output=True
    )
    return found.returncode == 0


def in_force(
    entries: list[dict],
    base: str,
    head: str,
    contains: Callable[[str, str], bool] = contains,
) -> list[dict]:
    """The entries whose commit the head holds and the base does not."""
    return [
        entry
        for entry in entries
        if contains(entry["commit"], head) and not contains(entry["commit"], base)
    ]


def scene_of(name: str) -> str | None:
    """The scene of a published file: ``media/<scene>/...``."""
    parts = PurePosixPath(name).parts
    return parts[1] if len(parts) > 2 and parts[0] == "media" else None


def admitted_by(name: str, a: dict, b: dict, entries: list[dict]) -> dict | None:
    """The entry in force that admits the published file ``name`` differing between the two
    arms' passes ``a`` and ``b``, if one does.
    """
    scene = scene_of(name)
    if (
        scene is None
        or PurePosixPath(name).suffix not in MOVIES
        or name not in a["files"]
        or name not in b["files"]
        or any(
            scene not in a[part] or a[part][scene] != b[part].get(scene)
            for part in DRAWN
        )
    ):
        return None
    return next((entry for entry in entries if entry["change"] == "movie-bytes"), None)


def compare(
    a: dict, b: dict, entries: list[dict], pass_: str
) -> tuple[list[str], list[tuple[str, dict]]]:
    """The problems of one pass, base ``a`` against head ``b``, and the movies that differ
    which an entry in force admits, each with its entry.
    """
    problems: list[str] = []
    admitted: list[tuple[str, dict]] = []
    for part, said in PARTS.items():
        for name in sorted(set(a[part]) | set(b[part])):
            if a[part].get(name) == b[part].get(name):
                continue
            entry = admitted_by(name, a, b, entries) if part == "files" else None
            if entry is None:
                problems.append(f"{pass_}: {said} of {name} differ")
            else:
                admitted.append((name, entry))
    return problems, admitted


def moving(work: Path, arm: str) -> set[str]:
    """The scenes whose partial-movie keys differ between ``arm``'s two passes."""
    cold, warm = (
        json.loads((work / f"{arm}-{pass_}.json").read_text())["keys"]
        for pass_ in ("cold", "warm")
    )
    return {name for name in cold if cold[name] != warm.get(name)}


def deepen(base: str, head: str) -> None:
    """Fetch enough of a shallow clone's history to say which entries are in force: an entry
    whose commit stays out of reach is not, and admits nothing.
    """
    shallow = subprocess.run(
        ["git", "rev-parse", "--is-shallow-repository"], capture_output=True, text=True
    )
    if shallow.stdout.strip() == "true":
        subprocess.run(
            [
                "git",
                "fetch",
                "--quiet",
                "--no-tags",
                "--deepen=256",
                "origin",
                head,
                base,
            ],
            check=False,
        )


def main() -> None:
    work, base, head = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    entries = read_allowlist(ALLOWLIST)
    if entries:
        deepen(base, head)
    forced = in_force(entries, base, head)
    for entry in entries:
        state = "in force" if entry in forced else "not in force"
        print(
            f"allowlist: {entry['commit'][:12]} ({entry['change']}) {state}: {entry['reason']}"
        )
    problems: list[str] = []
    admissions = 0
    for arm in ("base", "head"):
        problems.extend(
            f"incomplete evidence: the partial-movie keys of {name} differ between two"
            f" passes at the {arm} under one hash seed"
            for name in sorted(moving(work, arm))
        )
    for pass_ in ("cold", "warm"):
        a = json.loads((work / f"base-{pass_}.json").read_text())
        b = json.loads((work / f"head-{pass_}.json").read_text())
        failed, admitted = compare(a, b, forced, pass_)
        problems.extend(failed)
        admissions += len(admitted)
        for name, entry in admitted:
            print(
                f"{pass_}: admitted by {entry['commit'][:12]} ({entry['change']}): {name}"
            )
        hits = sum(
            found for found_list in b["lookups"].values() for _, found in found_list
        )
        print(f"{pass_}: {hits} plays from the cache at the head")
        if pass_ == "warm" and not hits:
            problems.append(
                "warm: no play was taken from the cache, so nothing was compared"
            )
    for problem in problems:
        print(f"FAIL: {problem}")
    if problems:
        sys.exit(1)
    print(
        f"base-head: frames, keys, cache hits and published files equal at {base[:8]} and"
        f" {head[:8]}, cold and warm"
        + (f", but {admissions} movies the allowlist admitted" if admissions else "")
    )


if __name__ == "__main__":
    main()
