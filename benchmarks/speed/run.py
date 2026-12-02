"""Speed numbers for the three scenes of ``scenes.py``, each timed run in a
process of its own.

Two measures a scene:

- ``session`` (``--reps`` processes): :meth:`Session.open` (``open``); a warm
  frame at 0 (``frame0``); one frame at each of five instants of the scene
  drawn afresh (``frames``: :func:`frame_schedule`, never an instant the
  record sampled); then the floor after an edit, the time from saving the
  file to knowing what the edit did: the file rewritten with its last play's
  ``run_time`` half a second longer (``write``, :func:`edit_last_run_time`),
  :meth:`Session.reload` (``reload``) and an armed lint at 4 fps (``lint``).
  Also the record's plays and samples, its plays by route, the size of its
  JSON form, and memory.
- ``render`` (``--reps`` processes for each count of ``--workers``): a full
  render at low quality, drawn and encoded, by that many render workers;
  on Linux pinned to that many cores.

Every run starts from nothing kept: a fresh process, a fresh media
directory, caching off, the engine's default levers (no ``ARACHNE_``
variable reaches it), one thread for the numeric libraries and a fixed hash
seed. A run's ``frame`` is the median of its five frames; a scene's value
for any measure is the median over its runs.

Usage::

    python benchmarks/speed/run.py
    python benchmarks/speed/run.py --scenes Chapter2D --reps 1 --skip-render
    python benchmarks/speed/run.py --workers 1,2,4 --json speed.json
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
import platform
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
#: The checkout whose engine every run times.
CHECKOUT = HERE.parents[1]
SCENES_FILE = HERE / "scenes.py"
SCENES = ("Chapter2D", "Heavy3D", "LongScene")
#: What the edit adds to the last play's ``run_time``, as source text.
EDIT_DELTA = "0.5"
QUALITY = "low_quality"
ROUTES = ("trusted", "state", "ticked")
#: The numeric libraries' thread counts, and the hash seed, of every run.
CHILD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "PYTHONHASHSEED": "0",
}
MIB = 1024 * 1024


# --- The protocol's pure pieces ----------------------------------------------


def frame_schedule(duration, sampled, n=5, seed=0, tick=60):
    """``n`` instants of ``[0, duration)`` on the 60 Hz tick, never 0 and
    never one of ``sampled``, drawn by a seeded generator, in time order.
    """
    sampled = set(sampled)
    last = math.ceil(Fraction(duration) * tick)
    free = [
        t
        for t in (Fraction(k, tick) for k in range(1, last))
        if t < duration and t not in sampled
    ]
    return sorted(random.Random(seed).sample(free, min(n, len(free))))


def sampled_instants(record: Any) -> set[Fraction]:
    """Every instant ``record`` sampled, of every play."""
    return {c.instant for p in record.plays for c in p.samples}


class EditRefused(ValueError):
    """The scene's source can't take the benchmark's edit."""


def edit_last_run_time(source: str, scene: str, delta: str = EDIT_DELTA) -> str:
    """``source`` with the ``run_time=X`` of the last ``self.play`` call of
    ``scene``'s ``construct`` rewritten ``run_time=(X) + delta``, and nothing
    else changed. Raises :class:`EditRefused` when ``scene`` has no
    ``construct``, its ``construct`` no ``self.play``, or its last play no
    ``run_time`` keyword.
    """
    tree = ast.parse(source)
    found = next(
        (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == scene),
        None,
    )
    if found is None:
        raise EditRefused(f"The file defines no class {scene!r}.")
    construct = next(
        (
            n
            for n in found.body
            if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef)
            and n.name == "construct"
        ),
        None,
    )
    if construct is None:
        raise EditRefused(f"{scene} defines no construct method of its own.")
    plays = [
        n
        for n in ast.walk(construct)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "play"
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "self"
    ]
    if not plays:
        raise EditRefused(f"{scene}.construct calls no self.play.")
    last = max(plays, key=lambda n: (n.lineno, n.col_offset))
    keyword = next((k for k in last.keywords if k.arg == "run_time"), None)
    if keyword is None:
        raise EditRefused(
            f"The last play of {scene}.construct (line {last.lineno}) has no"
            " run_time keyword: the benchmark's edit lengthens that keyword,"
            " so the last play must give it explicitly (run_time=<number>)."
        )
    value = keyword.value
    # The AST's columns count UTF-8 bytes.
    data = source.encode()
    starts = [0]
    for line in data.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    begin = starts[value.lineno - 1] + value.col_offset
    end = starts[value.end_lineno - 1] + value.end_col_offset  # type: ignore[operator]
    old = data[begin:end].decode()
    edited = (data[:begin] + f"({old}) + {delta}".encode() + data[end:]).decode()
    ast.parse(edited)
    return edited


def median(values: list[Any]) -> Any:
    """The median of ``values``; ``None`` when any is ``None`` or there are
    none.
    """
    if not values or any(v is None for v in values):
        return None
    return statistics.median(values)


SESSION_TIMES = ("open_s", "frame0_s", "write_s", "reload_s", "lint_s", "floor_s")
SESSION_NUMBERS = (
    "duration_s",
    "plays",
    "samples",
    "record_json_bytes",
    "rss_before_open_mib",
    "rss_after_open_mib",
    "vmhwm_mib",
    "maxrss_mib",
    "forward_runs",
    "lint_forward_runs",
)


def aggregate_session(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """One scene's session runs aggregated: a run's ``frame`` is the median of
    its frames; every measure is the median over the runs; the frames also
    give each run's median and the largest single frame.
    """
    frame_medians = [statistics.median(row["frames_s"]) for row in rows]
    out: dict[str, Any] = {"reps": len(rows)}
    for key in SESSION_TIMES + SESSION_NUMBERS:
        out[key] = median([row.get(key) for row in rows])
    out["frame_s"] = statistics.median(frame_medians)
    out["frame_rep_medians_s"] = frame_medians
    out["frame_max_s"] = max(t for row in rows for t in row["frames_s"])
    out["routes"] = {
        route: median([row["routes"].get(route, 0) for row in rows])
        for route in sorted({r for row in rows for r in row["routes"]} | set(ROUTES))
    }
    out["schedule"] = rows[0]["schedule"]
    return out


def aggregate_render(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """One scene's render runs aggregated by worker count: the median wall,
    movie size and peak memory of each count, and the speed-up at ``N``,
    wall(1) / wall(N), when one worker was measured.
    """
    by_workers: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        by_workers.setdefault(row["workers"], []).append(row)
    out: dict[str, Any] = {}
    for workers in sorted(by_workers):
        group = by_workers[workers]
        out[workers] = {
            "reps": len(group),
            "wall_s": median([row["wall_s"] for row in group]),
            "movie_bytes": median([row["movie_bytes"] for row in group]),
            "vmhwm_mib": median([row.get("vmhwm_mib") for row in group]),
            "maxrss_mib": median([row.get("maxrss_mib") for row in group]),
            "fallbacks": sorted({row["fallback"] for row in group if row["fallback"]}),
        }
    one = out.get(1, {}).get("wall_s")
    for entry in out.values():
        entry["speedup"] = one / entry["wall_s"] if one and entry["wall_s"] else None
    return out


# --- What a run reads of its own process -------------------------------------


def _status_mib(field: str) -> float | None:
    """A ``/proc/self/status`` field in MiB (Linux), else ``None``."""
    try:
        status = Path("/proc/self/status").read_text()
    except OSError:
        return None
    for line in status.splitlines():
        if line.startswith(f"{field}:"):
            return int(line.split()[1]) / 1024
    return None


def rss_mib() -> float | None:
    """The process's resident set now, in MiB."""
    try:
        import psutil
    except ImportError:
        return _status_mib("VmRSS")
    return psutil.Process().memory_info().rss / MIB


def maxrss_mib() -> float:
    """The most the process has held, by ``getrusage`` (bytes on macOS,
    KiB elsewhere), in MiB.
    """
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / MIB if sys.platform == "darwin" else peak / 1024


def packaged_defaults(config: Any) -> Any:
    """``config`` set back to the engine's packaged defaults alone
    (``default.cfg``), whatever a user-wide or folder-wide ``arachne.cfg``
    set as the engine was imported.
    """
    import configparser

    from arachne._config import utils

    parser = configparser.ConfigParser()
    library_wide = utils.config_file_paths()[0]
    with library_wide.open() as file:
        parser.read_file(file)
    return config.digest_parser(parser)


def engine_from_checkout() -> None:
    """Refuse to time an engine imported from anywhere but :data:`CHECKOUT`."""
    import arachne

    found = Path(arachne.__file__).resolve()
    if not found.is_relative_to(CHECKOUT):
        raise RuntimeError(
            f"The engine was imported from {found}, not from the checkout"
            f" {CHECKOUT} whose benchmark this is."
        )


def configure(media_dir: str, *, dry_run: bool, workers: int = 1) -> None:
    """The run's settings, over the packaged defaults."""
    from arachne import config

    engine_from_checkout()
    packaged_defaults(config)
    config.quality = QUALITY
    config.disable_caching = True
    config.progress_bar = "none"
    config.verbosity = "WARNING"
    config.media_dir = media_dir
    config.seed = 0
    config.dry_run = dry_run
    config.render_workers = workers


def _timed(call: Any) -> tuple[Any, float]:
    start = time.perf_counter()
    result = call()
    return result, time.perf_counter() - start


def session_run(file: Path, scene: str, media_dir: str) -> dict[str, Any]:
    """One session run, in this process: what the module docstring lists."""
    _, import_s = _timed(lambda: __import__("arachne.session"))
    import arachne
    from arachne import api_json
    from arachne.session import Session

    configure(media_dir, dry_run=True)
    rss_before = rss_mib()
    session, open_s = _timed(lambda: Session.open(file, scene))
    rss_after = rss_mib()
    record = session.record
    duration = record.duration
    plays = len(record.plays)
    routes = Counter(play.route for play in record.plays)
    samples = sum(len(play.samples) for play in record.plays)
    schedule = frame_schedule(duration, sampled_instants(record))
    # Nothing of this generation is held past the reload but by the session.
    del record

    _, frame0_s = _timed(lambda: session.answers([Fraction(0)], QUALITY))
    frames_s = []
    answered = []
    for t in schedule:
        session.clear_draws()
        answers, took = _timed(lambda t=t: session.answers([t], QUALITY))
        frames_s.append(took)
        answered.append(answers[0].state.answer)
        del answers
    # The forward runs the frames took: a reload starts the next generation's.
    frame_forward_runs = len(session.forward_runs)
    record_json_bytes = len(json.dumps(api_json.inspect(session)))

    edited = edit_last_run_time(file.read_text(), scene)
    _, write_s = _timed(lambda: file.write_text(edited))
    reloaded, reload_s = _timed(session.reload)
    if not reloaded:
        raise RuntimeError(f"reload() of {scene} executed nothing after the edit.")
    _, lint_s = _timed(lambda: session.lint(fps=4, rules="armed"))
    return {
        "scene": scene,
        "arachne": arachne.__version__,
        "import_s": import_s,
        "open_s": open_s,
        "frame0_s": frame0_s,
        "schedule": [str(t) for t in schedule],
        "frames_s": frames_s,
        "answered": answered,
        "forward_runs": frame_forward_runs,
        "lint_forward_runs": len(session.forward_runs),
        "write_s": write_s,
        "reload_s": reload_s,
        "lint_s": lint_s,
        "floor_s": write_s + reload_s + lint_s,
        "duration": str(duration),
        "duration_s": float(duration),
        "plays": plays,
        "samples": samples,
        "routes": dict(routes),
        "record_json_bytes": record_json_bytes,
        "rss_before_open_mib": rss_before,
        "rss_after_open_mib": rss_after,
        "vmhwm_mib": _status_mib("VmHWM"),
        "maxrss_mib": maxrss_mib(),
    }


def render_run(file: Path, scene: str, media_dir: str, workers: int) -> dict[str, Any]:
    """One full render, drawn and encoded by ``workers``, in this process."""
    import importlib.util

    import arachne

    configure(media_dir, dry_run=False, workers=workers)
    spec = importlib.util.spec_from_file_location("speed_scenes", file)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    instance = getattr(module, scene)()
    _, wall_s = _timed(instance.render)
    renderer = instance.renderer
    movie = Path(renderer.file_writer.movie_file_path)
    return {
        "scene": scene,
        "arachne": arachne.__version__,
        "workers": workers,
        "wall_s": wall_s,
        "movie_bytes": movie.stat().st_size,
        "fallback": getattr(renderer, "worker_fallback", None),
        "workers_peak_mib": [
            report.peak_mb for report in getattr(renderer, "drawn_by", ())
        ],
        "vmhwm_mib": _status_mib("VmHWM"),
        "maxrss_mib": maxrss_mib(),
    }


# --- Running each in a process of its own ------------------------------------


def child_env() -> dict[str, str]:
    """The environment of a run: no ``ARACHNE_`` variable, the engine of
    :data:`CHECKOUT` first on the import path, and :data:`CHILD_ENV`.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("ARACHNE_")}
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(CHECKOUT), env.get("PYTHONPATH")) if p
    )
    env.update(CHILD_ENV)
    return env


def usable_cpus() -> list[int] | None:
    """The cores this process may run on, where they can be pinned."""
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    return None


def spawn(kind: str, scene: str, workers: int = 1) -> dict[str, Any]:
    """Run one ``kind`` run of ``scene`` in a fresh process, from a copy of
    the scene file in a fresh directory, and return its row.
    """
    with tempfile.TemporaryDirectory(prefix="speed-") as tmp:
        file = Path(tmp) / SCENES_FILE.name
        shutil.copyfile(SCENES_FILE, file)
        out = Path(tmp) / "row.json"
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "child",
            kind,
            scene,
            str(file),
            str(Path(tmp) / "media"),
            str(out),
            str(workers),
        ]
        cpus = usable_cpus()
        pin = None
        if kind == "render" and cpus is not None:
            chosen = cpus[:workers]

            def pin():
                os.sched_setaffinity(0, chosen)

        start = time.perf_counter()
        done = subprocess.run(
            command,
            cwd=tmp,
            env=child_env(),
            preexec_fn=pin,
            capture_output=True,
            text=True,
            check=False,
        )
        process_s = time.perf_counter() - start
        if done.returncode != 0:
            raise RuntimeError(
                f"The {kind} run of {scene} failed ({done.returncode}):\n"
                f"{done.stderr[-4000:]}"
            )
        row = json.loads(out.read_text())
    row["process_s"] = process_s
    row["pinned"] = pin is not None
    return row


def child(argv: list[str]) -> None:
    kind, scene, file, media_dir, out, workers = argv
    if kind == "session":
        row = session_run(Path(file), scene, media_dir)
    else:
        row = render_run(Path(file), scene, media_dir, int(workers))
    Path(out).write_text(json.dumps(row))


# --- The report --------------------------------------------------------------


def _s(value: float | None, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _mib(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.0f}"


def print_session(scene: str, agg: dict[str, Any]) -> None:
    routes = ", ".join(f"{k} {v:g}" for k, v in agg["routes"].items())
    print(
        f"{scene}: {agg['duration_s']:.2f} s of scene, {agg['plays']:g} plays"
        f" ({routes}), {agg['samples']:g} samples,"
        f" record JSON {agg['record_json_bytes'] / 1024:.1f} KiB"
    )
    print(f"  session, median of {agg['reps']} runs (s):")
    print(f"    open    {_s(agg['open_s'])}")
    print(f"    frame0  {_s(agg['frame0_s'])}")
    reps = " ".join(_s(v) for v in agg["frame_rep_medians_s"])
    print(
        f"    frame   {_s(agg['frame_s'])}   (per run {reps}; max {_s(agg['frame_max_s'])})"
    )
    print(
        f"    floor   {_s(agg['floor_s'])}   (write {_s(agg['write_s'], 4)},"
        f" reload {_s(agg['reload_s'])}, lint {_s(agg['lint_s'])})"
    )
    print(
        f"    memory  RSS {_mib(agg['rss_before_open_mib'])} -> "
        f"{_mib(agg['rss_after_open_mib'])} MiB across open; VmHWM"
        f" {_mib(agg['vmhwm_mib'])} MiB; maxrss {_mib(agg['maxrss_mib'])} MiB"
    )
    print(f"    instants {', '.join(agg['schedule'])}")
    if agg["forward_runs"]:
        print(f"    forward runs answered frames: {agg['forward_runs']:g}")
    if agg["lint_forward_runs"]:
        print(f"    forward runs the lint took: {agg['lint_forward_runs']:g}")


def print_render(scene: str, agg: dict[str, Any], pinned: bool) -> None:
    where = "pinned to N cores" if pinned else "unpinned"
    print(f"  render -ql, median of runs ({where}):")
    print("    workers   wall s   speed-up   movie KiB   VmHWM MiB   maxrss MiB")
    for workers, entry in agg.items():
        speedup = "n/a" if entry["speedup"] is None else f"{entry['speedup']:.2f}x"
        print(
            f"    {workers:>7}   {entry['wall_s']:>6.2f}   {speedup:>8}"
            f"   {entry['movie_bytes'] / 1024:>9.0f}   {_mib(entry['vmhwm_mib']):>9}"
            f"   {_mib(entry['maxrss_mib']):>10}"
        )
        for reason in entry["fallbacks"]:
            print(f"      drawn in one process: {reason}")


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["child"]:
        child(argv[1:])
        return
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scenes", default=",".join(SCENES))
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--workers", default="1,2,4,8")
    parser.add_argument("--skip-render", action="store_true")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    if args.reps < 1:
        parser.error(f"--reps must be at least 1, not {args.reps}")
    scenes = [s for s in args.scenes.split(",") if s]
    unknown = sorted(set(scenes) - set(SCENES))
    if unknown:
        parser.error(f"unknown scenes {unknown}: one of {', '.join(SCENES)}")
    cpus = usable_cpus()
    available = len(cpus) if cpus is not None else (os.cpu_count() or 1)
    refused = (
        f"--workers must be counts of at least 1 separated by commas,"
        f" not {args.workers!r}"
    )
    try:
        workers = [int(w) for w in args.workers.split(",") if w]
    except ValueError:
        parser.error(refused)
    if not workers or min(workers) < 1:
        parser.error(refused)
    skipped = [w for w in workers if w > available]
    workers = [w for w in workers if w <= available]

    print(
        f"{platform.platform()}, Python {platform.python_version()},"
        f" {available} CPUs; {args.reps} runs a measure"
    )
    if not args.skip_render:
        if skipped:
            print(f"render workers {skipped} skipped: above the {available} CPUs")
        if cpus is None:
            print("render runs unpinned: this platform can't pin a process to cores")
    rows: dict[str, list[dict[str, Any]]] = {"session": [], "render": []}
    aggregates: dict[str, dict[str, Any]] = {}
    for scene in scenes:
        session_rows = [spawn("session", scene) for _ in range(args.reps)]
        rows["session"] += session_rows
        aggregates[scene] = {"session": aggregate_session(session_rows)}
        print()
        print_session(scene, aggregates[scene]["session"])
        if args.skip_render:
            continue
        render_rows = [
            spawn("render", scene, n) for n in workers for _ in range(args.reps)
        ]
        rows["render"] += render_rows
        aggregates[scene]["render"] = aggregate_render(render_rows)
        print_render(scene, aggregates[scene]["render"], cpus is not None)
    if args.json:
        args.json.write_text(
            json.dumps(
                {
                    "machine": {
                        "platform": platform.platform(),
                        "python": platform.python_version(),
                        "cpus": available,
                        "pinned": cpus is not None,
                    },
                    "arguments": {
                        "scenes": scenes,
                        "reps": args.reps,
                        "workers": workers,
                        "workers_skipped": skipped,
                        "skip_render": args.skip_render,
                    },
                    "rows": rows,
                    "aggregates": aggregates,
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
