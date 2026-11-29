"""The 3D families' fixtures: engine scenes, an index, and the core's frames.

A fixture is three things here: a scene (a probe in :mod:`.scenes`, named in
the index by module and class), an entry in ``index.json``, and the reference,
``references/<name>.npz``, holding ``frame_data``: the core's frames at the
entry's instants, uint8, frames x height x width x 4. The scene's Frame IR
stream is never stored; any checkout writes it again.

An index entry::

    {"name", "module", "scene", "size": [w, h], "frame_rate", "instants": [...],
     "draw_path": "core", "objects": [<stable ids the frame must show>],
     "checks": [<what each check asserts>], "stream_sha256", "published": "<commit>",
     "platform": {"runner", "machine", "cpu", "python", "numpy"}}

and, for a scene with a timing mode, ``"timing": {"size", "frames", "instants",
"stream_sha256"}``. Instants are in seconds; frame ``k`` is the one at ``k /
frame_rate``, drawn once every delta of the stream up to that time is applied.
``runner`` is the runner image's operating system as GitHub's hosted runners
name it (``ImageOS``), or ``local``.

    python -m tests.three_d.fixtures list
    python -m tests.three_d.fixtures write <name> --out <dir> [--timing]
    python -m tests.three_d.fixtures verify [<name> ...]
    python -m tests.three_d.fixtures regenerate [<name> ...] --out <dir>

``write`` draws a fixture at this checkout's revision and writes its stream as
one XF file (``stream.arxf``), the core's frames at its instants
(``frames.npz``) and its object table (``objects.json``: each object's stable
id and Frame IR object number), and says whether the stream's sha256 is the
index's; where it is not (a later engine, or a processor that rounds
otherwise) it writes all the same, since a reader compares frames, not bytes.
``verify`` draws each fixture on the core, holds its checks and the objects its
entry lists, and holds its frames to the reference byte for byte where it runs
on the index's platform (runner and machine), saying which it did. It prints
``PASS <name> (...)`` or ``FAIL <name>: ...`` per fixture, then ``fixtures:
<passed>/<n> pass``, and exits 0 when every one passes. ``regenerate`` draws
the named fixtures (every known one if none is named) and writes a whole
fixtures directory to ``--out``: the index with their entries made again and
the references, theirs drawn here and the others' copied. No test writes a
reference; the workflow ``.github/workflows/fixtures.yml`` runs
``regenerate`` and uploads the directory.

``--root`` names another fixtures directory (an index and its references) for
any command; by default it is this package's own. Every command refuses to run
unless ``PYTHONHASHSEED`` is 0, as the test suite does: some scenes' drawing
follows string hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, TextIO

import numpy as np

from . import scenes

ROOT = Path(__file__).parent
INDEX_VERSION = 1
DRAW_PATH = "core"


class FixtureError(Exception):
    """A fixture that cannot be drawn, written or read as its entry says."""


# The index


def index_path(root: Path) -> Path:
    return root / "index.json"


def reference_path(root: Path, name: str) -> Path:
    return root / "references" / f"{name}.npz"


def load_index(root: Path = ROOT) -> dict[str, Any]:
    index = json.loads(index_path(root).read_text())
    if index.get("version") != INDEX_VERSION:
        raise FixtureError(
            f"{index_path(root)}: index version {index.get('version')}, not {INDEX_VERSION}"
        )
    return index


def save_index(root: Path, index: dict[str, Any]) -> None:
    index["fixtures"] = sorted(index["fixtures"], key=lambda entry: entry["name"])
    index_path(root).write_text(json.dumps(index, indent=2) + "\n")


def entries(root: Path = ROOT) -> dict[str, dict[str, Any]]:
    return {entry["name"]: entry for entry in load_index(root)["fixtures"]}


def known() -> dict[str, dict[str, Any]]:
    """What an entry says of each fixture this checkout can draw, before it
    is drawn: its scene, frame size, rate, instants and draw path.
    """
    found = {}
    for probe in scenes.PROBES:
        found[probe.NAME] = {
            "name": probe.NAME,
            "module": probe.__module__,
            "scene": probe.__qualname__,
            "size": [scenes.WIDTH, scenes.HEIGHT],
            "frame_rate": scenes.FPS,
            "instants": [k / scenes.FPS for k in probe.INSTANTS],
            "draw_path": DRAW_PATH,
        }
    return found


def scene_of(entry: dict[str, Any]) -> type:
    return getattr(importlib.import_module(entry["module"]), entry["scene"])


def frame_indices(
    entry: dict[str, Any], instants: Sequence[float] | None = None
) -> list[int]:
    rate = entry["frame_rate"]
    return [
        round(t * rate) for t in (entry["instants"] if instants is None else instants)
    ]


def platform_info() -> dict[str, str]:
    """Where this process draws: the runner image, machine, processor,
    Python and numpy.
    """
    cpu = platform.processor() or "unknown"
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {
        "runner": os.environ.get("ImageOS", "local"),  # noqa: SIM112 (GitHub's name)
        "machine": platform.machine(),
        "cpu": cpu,
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def same_platform(a: dict[str, str], b: dict[str, str]) -> bool:
    return a["runner"] == b["runner"] and a["machine"] == b["machine"]


def _platform_name(info: dict[str, str]) -> str:
    return f"{info['runner']} {info['machine']}"


def commit() -> str:
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=ROOT,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# Drawing


@dataclass
class Drawn:
    """A scene drawn on the core: the frames its render wrote, and the stream
    it sent, delta by delta (each delta's time and XF bytes).
    """

    frames: list[np.ndarray]
    times: list[Fraction]
    chunks: list[bytes]
    deltas: list[Any] = field(repr=False)

    @property
    def stream_sha256(self) -> str:
        """The sha256 of the stream: its deltas' XF bytes, in order."""
        digest = hashlib.sha256()
        for chunk in self.chunks:
            digest.update(chunk)
        return digest.hexdigest()


def draw(scene_class: type, size: Sequence[int], frame_rate: int) -> Drawn:
    """``scene_class`` rendered on the core at ``size``, nothing written."""
    from arachne.frame_ir.core_painter import CorePainter
    from arachne.frame_ir.painter import painter_for

    from ...timeline.conftest import render

    kept = CorePainter.keep_all
    CorePainter.keep_all = True
    try:
        scene, frames = render(
            scene_class,
            frame_rate,
            draw_path=DRAW_PATH,
            pixel_width=int(size[0]),
            pixel_height=int(size[1]),
        )
    finally:
        CorePainter.keep_all = kept
    painter = painter_for(scene.timeline.record, DRAW_PATH)
    deltas = list(painter.deltas)
    if not deltas:
        raise FixtureError(f"{scene_class.__name__}: the core was sent no frame")
    return Drawn(
        frames=frames,
        times=[delta.t for delta in deltas],
        chunks=[delta.to_core().to_bytes() for delta in deltas],
        deltas=deltas,
    )


def core_frames(
    drawn: Drawn, indices: Sequence[int], frame_rate: int, size: Sequence[int]
) -> np.ndarray:
    """The core's frames at ``indices``, drawn from the stream's bytes alone,
    each held to the frame the render wrote there: a fixture is the core's
    frame, with nothing drawn over it.
    """
    import arachne_core

    stream = arachne_core.Stream()
    applied = 0
    found = []
    for k in indices:
        if not 0 <= k < len(drawn.frames):
            raise FixtureError(
                f"frame {k} is past the {len(drawn.frames)} the scene draws"
            )
        while applied < len(drawn.chunks) and drawn.times[applied] <= Fraction(
            k, frame_rate
        ):
            stream.apply(arachne_core.FrameDelta.from_bytes(drawn.chunks[applied]))
            applied += 1
        frame = np.array(
            stream.draw(int(size[0]), int(size[1]), threads=1, overlay=False)
        )
        if not np.array_equal(frame, drawn.frames[k]):
            raise FixtureError(
                f"frame {k} drawn from the stream is not the frame the render wrote "
                "(something is drawn over the core's frame)"
            )
        found.append(frame)
    return np.stack(found).astype(np.uint8)


def objects(drawn: Drawn) -> list[dict[str, Any]]:
    """The stream's object table: each object's number, stable id and source line."""
    table = {}
    for delta in drawn.deltas:
        for ref, stable_id, source in delta.objects:
            table[ref] = {"object": ref, "stable_id": stable_id, "source": source}
    return [table[ref] for ref in sorted(table)]


def shown(drawn: Drawn, indices: Sequence[int], frame_rate: int) -> list[str]:
    """The stable ids of the objects with a record in the stream at any of ``indices``."""
    from arachne.frame_ir.xf import StreamState

    state = StreamState()
    applied = 0
    found: set[str] = set()
    for k in sorted(indices):
        while applied < len(drawn.deltas) and drawn.times[applied] <= Fraction(
            k, frame_rate
        ):
            state.apply(drawn.deltas[applied])
            applied += 1
        found.update(state.objects[slot][0] for slot in state.records)
    return sorted(found)


def run_checks(
    scene_class: type, drawn: Drawn, size: Sequence[int], frame_rate: int
) -> list[str]:
    """What fails of the scene's checks: one line per check that does not hold."""
    cache: dict[tuple[str, ...], list[np.ndarray]] = {(): drawn.frames}

    def frames_of(hide: tuple[str, ...]) -> list[np.ndarray]:
        if hide not in cache:
            cache[hide] = draw(scenes.twin(scene_class, hide), size, frame_rate).frames
        return cache[hide]

    view = scenes.View(scene_class, frames_of)
    failures = []
    for check in getattr(scene_class, "CHECKS", ()):
        failed = check.test(view)
        if failed is not None:
            failures.append(f"{check.what}: {failed}")
    return failures


def checks_of(scene_class: type) -> list[str]:
    return [check.what for check in getattr(scene_class, "CHECKS", ())]


# Commands


def cmd_list(root: Path, out: TextIO) -> int:
    published = entries(root)
    for name, entry in published.items():
        print(
            f"{name}  {entry['module']}:{entry['scene']}  published "
            f"{entry['published'][:9]} on {_platform_name(entry['platform'])}",
            file=out,
        )
    for name, entry in known().items():
        if name not in published:
            print(
                f"{name}  {entry['module']}:{entry['scene']}  (not published)", file=out
            )
    return 0


def _entry(name: str, root: Path) -> dict[str, Any]:
    published = entries(root)
    if name in published:
        return published[name]
    if name in known():
        return known()[name]
    raise FixtureError(f"no fixture named {name!r}")


def cmd_write(name: str, out_dir: Path, timing: bool, root: Path, out: TextIO) -> int:
    entry = _entry(name, root)
    size, instants, sha = entry["size"], entry["instants"], entry.get("stream_sha256")
    if timing:
        if "timing" not in entry:
            raise FixtureError(f"{name} has no timing mode")
        mode = entry["timing"]
        size, instants, sha = mode["size"], mode["instants"], mode["stream_sha256"]
    drawn = draw(scene_of(entry), size, entry["frame_rate"])
    if timing and len(drawn.frames) != entry["timing"]["frames"]:
        raise FixtureError(
            f"{name}: {len(drawn.frames)} frames drawn in its timing mode, where the "
            f"index has {entry['timing']['frames']}"
        )
    frames = core_frames(
        drawn, frame_indices(entry, instants), entry["frame_rate"], size
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    import arachne_core

    arachne_core.write_xf(
        out_dir / "stream.arxf",
        [arachne_core.FrameDelta.from_bytes(chunk) for chunk in drawn.chunks],
    )
    np.savez_compressed(out_dir / "frames.npz", frame_data=frames)
    (out_dir / "objects.json").write_text(
        json.dumps({"objects": objects(drawn)}, indent=2) + "\n"
    )
    if sha is None:
        said = "no published stream to compare"
    elif sha == drawn.stream_sha256:
        said = "stream sha256 equal to the index"
    else:
        said = (
            f"stream sha256 {drawn.stream_sha256} differs from the index's {sha}: "
            "written all the same; compare its frames, not its bytes"
        )
    print(
        f"{name}: {len(drawn.frames)} frames at {size[0]}x{size[1]}, {said}", file=out
    )
    print(
        f"wrote {out_dir / 'stream.arxf'} {out_dir / 'frames.npz'} {out_dir / 'objects.json'}",
        file=out,
    )
    return 0


def _compare(frames: np.ndarray, reference: np.ndarray) -> str | None:
    if frames.shape != reference.shape:
        return (
            f"frames of shape {frames.shape} against the reference's {reference.shape}"
        )
    for i, (a, b) in enumerate(zip(frames, reference, strict=True)):
        differ = np.any(a != b, axis=-1)
        if differ.any():
            y, x = (int(v) for v in np.argwhere(differ)[0])
            return (
                f"frame {i}: {int(differ.sum())} pixels differ from the reference, the "
                f"first at {x},{y} ({tuple(int(v) for v in a[y, x])} against "
                f"{tuple(int(v) for v in b[y, x])})"
            )
    return None


def _load_reference(
    path: Path, entry: dict[str, Any]
) -> tuple[np.ndarray | None, str | None]:
    """A fixture's reference frames, or what is wrong with the file: it holds
    ``frame_data`` alone, uint8, one frame per instant at the entry's size,
    four channels.
    """
    width, height = entry["size"]
    expected = (len(entry["instants"]), height, width, 4)
    try:
        with np.load(path) as stored:
            names = list(stored.files)
            if names != ["frame_data"]:
                return None, f"the reference holds {names}, not frame_data alone"
            reference = stored["frame_data"]
    except (OSError, ValueError) as error:
        return None, f"the reference cannot be read: {error}"
    if reference.dtype != np.uint8:
        return None, f"the reference's frames are {reference.dtype}, not uint8"
    if reference.shape != expected:
        return None, (
            f"the reference's frames are of shape {reference.shape}, where the index "
            f"implies {expected}"
        )
    return reference, None


def verify_one(entry: dict[str, Any], root: Path) -> tuple[bool, str]:
    """Whether a fixture passes, and the line that says how."""
    name = entry["name"]
    here = platform_info()
    try:
        scene_class = scene_of(entry)
        drawn = draw(scene_class, entry["size"], entry["frame_rate"])
        indices = frame_indices(entry)
        frames = core_frames(drawn, indices, entry["frame_rate"], entry["size"])
    except FixtureError as error:
        return False, f"FAIL {name}: {error}"
    failures = run_checks(scene_class, drawn, entry["size"], entry["frame_rate"])
    missing = sorted(
        set(entry["objects"]) - set(shown(drawn, indices, entry["frame_rate"]))
    )
    if missing:
        failures.append(f"objects the index lists are not shown: {', '.join(missing)}")
    path = reference_path(root, name)
    if not path.is_file():
        failures.append(f"no reference at {path}")
        bytes_held = False
    else:
        reference, malformed = _load_reference(path, entry)
        bytes_held = malformed is None and same_platform(here, entry["platform"])
        if malformed is not None:
            failures.append(malformed)
        elif bytes_held:
            differs = _compare(frames, reference)
            if differs:
                failures.append(
                    f"{differs}, compared byte for byte on {_platform_name(here)}"
                )
    if failures:
        return False, f"FAIL {name}: " + "; ".join(failures)
    if bytes_held:
        return True, f"PASS {name} (bytes, on the index's platform)"
    return True, (
        f"PASS {name} (checks only: drawn on {_platform_name(here)}, the index's "
        f"platform is {_platform_name(entry['platform'])})"
    )


def cmd_verify(names: Sequence[str], root: Path, out: TextIO) -> int:
    published = entries(root)
    chosen = list(names) or list(published)
    passed = 0
    for name in chosen:
        if name not in published:
            print(f"FAIL {name}: not in the index", file=out)
            continue
        ok, line = verify_one(published[name], root)
        passed += ok
        print(line, file=out)
    print(f"fixtures: {passed}/{len(chosen)} pass", file=out)
    return 0 if passed == len(chosen) else 1


def cmd_regenerate(names: Sequence[str], out_dir: Path, root: Path, out: TextIO) -> int:
    drawable = known()
    chosen = list(names) or list(drawable)
    unknown = [name for name in chosen if name not in drawable]
    if unknown:
        raise FixtureError(f"no fixture named {', '.join(map(repr, unknown))}")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FixtureError(f"{out_dir} is not empty")
    here = platform_info()
    revision = commit()
    made = {}
    failed = False
    for name in chosen:
        entry = dict(drawable[name])
        scene_class = scene_of(entry)
        drawn = draw(scene_class, entry["size"], entry["frame_rate"])
        indices = frame_indices(entry)
        frames = core_frames(drawn, indices, entry["frame_rate"], entry["size"])
        failures = run_checks(scene_class, drawn, entry["size"], entry["frame_rate"])
        if failures:
            failed = True
            print(f"FAIL {name}: " + "; ".join(failures), file=out)
            continue
        entry.update(
            objects=shown(drawn, indices, entry["frame_rate"]),
            checks=checks_of(scene_class),
            stream_sha256=drawn.stream_sha256,
            published=revision,
            platform=here,
        )
        made[name] = (entry, frames)
        print(
            f"drew {name}: {len(frames)} frames, stream sha256 {drawn.stream_sha256}",
            file=out,
        )
    if failed:
        print("regenerate: a check fails, so nothing is written", file=out)
        return 1
    index = load_index(root)
    (out_dir / "references").mkdir(parents=True, exist_ok=True)
    kept = [entry for entry in index["fixtures"] if entry["name"] not in made]
    for entry in kept:
        source = reference_path(root, entry["name"])
        if source.is_file():
            shutil.copyfile(source, reference_path(out_dir, entry["name"]))
    for name, (_, frames) in made.items():
        np.savez_compressed(reference_path(out_dir, name), frame_data=frames)
    index["fixtures"] = kept + [entry for entry, _ in made.values()]
    save_index(out_dir, index)
    print(f"wrote {len(made)} references and the index to {out_dir}", file=out)
    return 0


def main(argv: Sequence[str] | None = None, out: TextIO | None = None) -> int:
    out = sys.stdout if out is None else out
    parser = argparse.ArgumentParser(
        prog="python -m tests.three_d.fixtures",
        description="The 3D families' fixtures (see this package's docstring).",
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--root",
        type=Path,
        default=ROOT,
        help="a fixtures directory (default: this one)",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "list",
        parents=[common],
        help="the published fixtures, and the known ones not yet",
    )
    write = commands.add_parser(
        "write", parents=[common], help="a fixture's stream, frames and objects"
    )
    write.add_argument("name")
    write.add_argument("--out", type=Path, required=True)
    write.add_argument("--timing", action="store_true", help="in its timing mode")
    verify = commands.add_parser(
        "verify", parents=[common], help="draw and hold the published fixtures"
    )
    verify.add_argument("names", nargs="*")
    regenerate = commands.add_parser(
        "regenerate", parents=[common], help="draw references into a directory"
    )
    regenerate.add_argument("names", nargs="*")
    regenerate.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if os.environ.get("PYTHONHASHSEED") != "0":
        print("fixtures: run with PYTHONHASHSEED=0", file=out)
        return 2
    try:
        if args.command == "list":
            return cmd_list(args.root, out)
        if args.command == "write":
            return cmd_write(args.name, args.out, args.timing, args.root, out)
        if args.command == "verify":
            return cmd_verify(args.names, args.root, out)
        return cmd_regenerate(args.names, args.out, args.root, out)
    except FixtureError as error:
        print(f"fixtures: {error}", file=out)
        return 1
