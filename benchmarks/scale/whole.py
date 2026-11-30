"""The scale benchmark's whole-frame mode: one engine's frame of one scene,
from the scene's state to pixels, timed whole and in parts.

Usage::

    python benchmarks/scale/run.py --whole --engine arachne|ce --scene NAME
        [--count N] [--size 1920x1080] [--threads 2] [--cpus 0,1]
        [--light ce|soft] [--schedule auto|all|spread|ID,ID,...]
        [--budget-s 1800] [--out FILE]
    python benchmarks/scale/run.py --whole --smoke --engine arachne|ce

One process runs one row: one engine, one scene (``arrows``, ``arrows_flat``,
``points``, ``spheres``; :mod:`sources`) at one count. ``--engine ce`` is CE
0.20.1 in its own environment and imports ``manim``, never Arachne;
``--engine arachne`` needs the compiled core. Until the process is pinned to
``--cpus`` (Linux) and its engine imported, nothing but the standard library
is loaded: Arachne's numeric policy is set as ``arachne`` loads, before NumPy.
Which frame ids are drawn, and when the run stops (``--budget-s`` from
``--started-at``, the driver's launch in seconds since the epoch, else from
this module's first import; startup and construction included), is the
committed schedule's (``schedule.py``); each id's state is
set directly (:meth:`sources.Source.set_state`), and that setting is timed
apart from the frame (``set_s``).

What a frame is, part by part (seconds; the parts sum to ``whole_s``):

``arrows_flat`` is a stationary field: after the first frame its timing is
that of a stationary field on a warm stream (``motion`` says so in the
output), not of arrows that move under a flat camera.

- Arachne, ``arrows``, ``arrows_flat``, ``points``: the core path's frame,
  ``CorePainter.paint`` on the scene's camera and mobjects, with ``--threads``
  tile threads. ``extract`` is the frame's description (``FrameStream.frame``,
  the camera's depth sort on snapped keys within it); ``batch`` the runs made
  ``instances`` records; ``snap`` the geometry snapped to the frame's grid;
  ``apply`` the core reading the delta into its stream; ``draw`` the core's
  draw; ``overlay`` Cairo's overlay over it (none in these scenes); ``mirror``
  the painter's two Python mirrors of the stream; ``rest`` the remainder: the
  delta's bytes made and parsed back, the frame grid, the overlay's lookup and
  the pixels' copy.
- Arachne, ``spheres``: the authored ``instances`` record
  (``scenes.SphereRecord``), not a scene source: no scene source reaches the
  instanced path. ``read`` is the delta's bytes parsed, ``apply`` the core
  reading it into its stream, ``draw`` the core's draw. The delta is made from
  the placements in ``set_s``.
- CE: the camera's capture, as CE's ``CairoRenderer.update_frame`` makes it:
  ``reset`` the pixels set to the background, ``order`` the mobjects'
  families gathered and, on a 3D camera, sorted by depth
  (``get_mobjects_to_display``), ``paint`` the rest of ``capture_mobjects``.

Output is JSON lines, to ``--out`` or standard output, each flushed as it is
written, so a run killed at its stop keeps every frame it finished. Every
line has ``kind``, ``engine`` and ``scene``, and once the scene is built
``n``, its count of marks:

- ``start``: ``count_asked``, ``motion``, ``size``, ``schedule``,
  ``budget_s``, ``started_at``, ``launched_s`` (since then), the engine's
  version, ``pinned``, ``machine``. A run killed while it builds leaves this
  line alone, and matches nothing;
- ``built``: ``built_s``;
- ``frame``: ``frame`` (the id), ``warmup``, ``set_s``, ``whole_s``,
  ``parts_s`` by part, and ``late`` when it ended past the stop;
- ``schedule``: the schedule run and its ``ids``;
- ``stop``: the stop reached, ``before`` or ``after`` an id;
- ``summary``: ``count``, ``frames``, ``median_s`` and ``parts_median_s`` of
  the counted frames, and on Arachne's painter path the stream's ``records``
  and ``instances`` records.

A row's result over two runs is ``python schedule.py compare A B``.
"""

from __future__ import annotations

import time

#: When this process reached the benchmark, the deadline's origin unless the
#: driver gives its launch (``--started-at``).
LAUNCHED = time.time()

import argparse  # noqa: E402
import contextlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
from collections.abc import Callable, Iterator  # noqa: E402
from fractions import Fraction  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import IO, TYPE_CHECKING, Any  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))

# The standard library alone here: the process is pinned, and its engine
# imported, before NumPy loads (``scenes`` and ``sources`` are imported after).
import schedule as committed  # noqa: E402

if TYPE_CHECKING:
    import scenes
    import sources

#: The scenes, as the benchmark names them.
SCENES = ("arrows", "arrows_flat", "points", "spheres")
#: What moves from frame to frame in each scene, as its lines state it.
MOTION = {
    "arrows": "the camera orbits a still field",
    "arrows_flat": "a stationary field on a warm stream",
    "points": "the camera orbits a still cloud",
    "spheres": "every sphere moves along its orbit",
}

#: Arachne's parts on the painter's path, as ``parts_s`` names them.
ARACHNE_PARTS = (
    "extract",
    "batch",
    "snap",
    "apply",
    "draw",
    "overlay",
    "mirror",
    "rest",
)


def pin(cpus: list[int]) -> str:
    """Pin this process to ``cpus``, and say what it is pinned to."""
    if not hasattr(os, "sched_setaffinity"):
        return "not pinned (no sched_setaffinity here)"
    os.sched_setaffinity(0, set(cpus))
    return "pinned to cpus " + ",".join(str(c) for c in sorted(os.sched_getaffinity(0)))


class _Parts:
    """Seconds spent in wrapped calls, by part, since :meth:`clear`."""

    def __init__(self) -> None:
        self.spent: dict[str, float] = {}

    def clear(self) -> None:
        self.spent = {}

    def wrap(self, part: str, call: Callable[..., Any]) -> Callable[..., Any]:
        def timed(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                return call(*args, **kwargs)
            finally:
                spent = time.perf_counter() - start
                self.spent[part] = self.spent.get(part, 0.0) + spent

        return timed


class _TimedCore:
    """The core's stream, its ``apply`` and ``draw`` timed."""

    def __init__(self, core: Any, parts: _Parts) -> None:
        self._core = core
        self.apply = parts.wrap("apply", core.apply)
        self.draw = parts.wrap("draw", core.draw)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._core, name)


class CeFrames:
    """CE 0.20.1's frames of a scene: the camera's capture. ``lib`` is the
    module the scene is built in, ``manim`` unless given.
    """

    engine = "ce"

    def __init__(
        self, scene: str, n: int, *, size: tuple[int, int], lib: Any = None
    ) -> None:
        if lib is None:
            import manim as lib
        self.lib = lib
        self.scene = scene
        self.asked = n
        self.size = size
        self.source: sources.Source | None = None
        self.pixels: Any = None
        self._order = 0.0

    def describe(self) -> dict[str, Any]:
        return {"version": {self.lib.__name__: self.lib.__version__}}

    def configured(self) -> contextlib.AbstractContextManager[Any]:
        return self.lib.tempconfig(
            {"pixel_width": self.size[0], "pixel_height": self.size[1]}
        )

    def build(self) -> None:
        import sources

        self.source = sources.build(self.lib, self.scene, self.asked)
        camera = self.source.camera
        gather = camera.get_mobjects_to_display

        def order(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            try:
                return gather(*args, **kwargs)
            finally:
                self._order += time.perf_counter() - start

        camera.get_mobjects_to_display = order

    @property
    def count(self) -> int:
        assert self.source is not None
        return self.source.count

    def set_state(self, frame: int) -> None:
        assert self.source is not None
        self.source.set_state(frame)

    def frame(self) -> dict[str, float]:
        assert self.source is not None
        camera = self.source.camera
        self._order = 0.0
        start = time.perf_counter()
        camera.reset()
        reset = time.perf_counter()
        camera.capture_mobjects(self.source.mobjects, include_submobjects=True)
        end = time.perf_counter()
        self.pixels = camera.pixel_array
        return {
            "whole": end - start,
            "reset": reset - start,
            "order": self._order,
            "paint": end - reset - self._order,
        }

    def route(self) -> dict[str, Any]:
        return {}


class ArachneFrames:
    """Arachne's frames of a scene: the core path's frame from the scene's
    state, or for ``spheres`` the authored record's.
    """

    engine = "arachne"

    def __init__(
        self, scene: str, n: int, *, size: tuple[int, int], threads: int, light: str
    ) -> None:
        import arachne_core

        import arachne

        self.arachne = arachne
        self.core = arachne_core
        self.scene = scene
        self.asked = n
        self.size = size
        self.threads = threads
        self.light = light
        self.parts = _Parts()
        self.source: sources.Source | None = None
        self.painter: Any = None
        self.record: scenes.SphereRecord | None = None
        self.stream: Any = None
        self.pending: bytes | None = None
        self.t = Fraction(0)
        self.pixels: Any = None

    def describe(self) -> dict[str, Any]:
        return {
            "version": {
                "arachne": self.arachne.__version__,
                "xf": ".".join(map(str, self.core.XF_VERSION)),
            },
            "threads": self.threads,
            "light": self.light,
        }

    def configured(self) -> contextlib.AbstractContextManager[Any]:
        return self.arachne.tempconfig(
            {"pixel_width": self.size[0], "pixel_height": self.size[1]}
        )

    def build(self) -> None:
        import scenes
        import sources

        if self.scene == "spheres":
            self.record = scenes.SphereRecord(
                self.asked, size=self.size, light=self.light
            )
            self.stream = self.core.Stream()
            return
        from arachne.frame_ir.core_painter import CorePainter

        self.source = sources.build(self.arachne, self.scene, self.asked)
        light = scenes.LIGHTS[self.light]
        painter = CorePainter(
            threads=self.threads,
            light=None if light == "ce" else (light[0], tuple(light[1])),
        )
        wrap = self.parts.wrap
        painter.stream.frame = wrap("extract", painter.stream.frame)
        painter.batches = wrap("batch", painter.batches)
        painter.sent = wrap("sent", painter.sent)
        painter.core = _TimedCore(painter.core, self.parts)
        painter.drawer.draw_over = wrap("overlay", painter.drawer.draw_over)
        painter.state.apply = wrap("mirror", painter.state.apply)
        painter.made.apply = wrap("mirror", painter.made.apply)
        self.painter = painter

    @property
    def count(self) -> int:
        return self.asked if self.source is None else self.source.count

    def set_state(self, frame: int) -> None:
        self.t = Fraction(frame, 15)
        if self.record is not None:
            self.pending = self.record.delta(frame).to_bytes()
        else:
            assert self.source is not None
            self.source.set_state(frame)

    def frame(self) -> dict[str, float]:
        if self.record is not None:
            return self._record_frame()
        assert self.source is not None
        self.parts.clear()
        start = time.perf_counter()
        self.pixels = self.painter.paint(
            self.source.camera, [("moving", self.source.mobjects)], t=self.t
        )
        whole = time.perf_counter() - start
        spent = dict.fromkeys(ARACHNE_PARTS, 0.0)
        for part, seconds in self.parts.spent.items():
            if part == "sent":
                continue
            spent[part] += seconds
        spent["snap"] = self.parts.spent["sent"] - spent["batch"]
        spent["rest"] = whole - sum(spent.values())
        return {"whole": whole, **spent}

    def _record_frame(self) -> dict[str, float]:
        start = time.perf_counter()
        delta = self.core.FrameDelta.from_bytes(self.pending)
        read = time.perf_counter()
        self.stream.apply(delta)
        applied = time.perf_counter()
        self.pixels = self.stream.draw(
            self.size[0], self.size[1], threads=self.threads, overlay=False
        )
        end = time.perf_counter()
        return {
            "whole": end - start,
            "read": read - start,
            "apply": applied - read,
            "draw": end - applied,
        }

    def route(self) -> dict[str, Any]:
        if self.painter is None:
            return {"records": 1, "instances": 1}
        records = self.painter.state.records.values()
        return {
            "records": len(records),
            "instances": sum(r.kind == "instances" for r in records),
        }


class _Lines:
    """JSON lines to ``out``, each carrying ``common``, flushed as written."""

    def __init__(self, out: IO[str], **common: Any) -> None:
        self.out = out
        self.common = common

    def __call__(self, line: dict[str, Any]) -> None:
        self.out.write(json.dumps({**self.common, **line}) + "\n")
        self.out.flush()


def row(
    frames: Any,
    *,
    schedule: str,
    budget_s: float,
    out: IO[str],
    started_at: float | None = None,
    start: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Build ``frames``' scene and draw the frame ids ``schedule`` names, the
    stop ``budget_s`` after ``started_at`` (seconds since the epoch; now,
    unless given), writing JSON lines to ``out``; the frame lines are
    returned.
    """
    now = time.time()
    started_at = now if started_at is None else started_at
    deadline = time.perf_counter() + (started_at + budget_s - now)
    emit = _Lines(out, engine=frames.engine, scene=frames.scene)
    emit(
        {
            "kind": "start",
            "count_asked": frames.asked,
            "motion": MOTION[frames.scene],
            "size": list(frames.size),
            "schedule": schedule,
            "budget_s": budget_s,
            "started_at": started_at,
            "launched_s": now - started_at,
            **frames.describe(),
            **(start or {}),
        }
    )
    lines: list[dict[str, Any]] = []

    def keep(line: dict[str, Any]) -> None:
        lines.append(line)
        emit(line)

    with frames.configured():
        begun = time.perf_counter()
        frames.build()
        emit.common["n"] = frames.count
        emit({"kind": "built", "built_s": time.perf_counter() - begun})
        committed.run(frames, schedule=schedule, deadline=deadline, emit=keep)
    emit({**committed.summary(lines), **frames.route()})
    return lines


def _frames(args: argparse.Namespace, scene: str, count: int) -> Any:
    if args.engine == "ce":
        return CeFrames(scene, count, size=args.size)
    return ArachneFrames(
        scene, count, size=args.size, threads=args.threads, light=args.light
    )


#: The tiny counts a smoke run draws.
SMOKE = {"arrows": 16, "arrows_flat": 16, "points": 500, "spheres": 6}


def smoke(args: argparse.Namespace) -> int:
    """Every scene, tiny, on ``--engine``: the warm-up and ids 1 and 2."""
    args.size = (192, 108)
    failed = 0
    for scene, count in SMOKE.items():
        out = _Discard()
        lines = row(_frames(args, scene, count), schedule="1,2", budget_s=600, out=out)
        timed = [line["frame"] for line in committed.counted(lines).values()]
        good = timed == [1, 2]
        failed += not good
        print(
            f"smoke {args.engine} {scene}: frames {timed} {'ok' if good else 'FAILED'}",
            file=sys.stderr,
        )
    return 1 if failed else 0


class _Discard:
    def write(self, text: str) -> int:
        return len(text)

    def flush(self) -> None:
        pass


@contextlib.contextmanager
def _output(path: Path | None) -> Iterator[IO[str]]:
    if path is None:
        yield sys.stdout
        return
    with path.open("w") as out:
        yield out


def import_engine(name: str) -> None:
    """Import the engine ``name`` names, before anything that loads NumPy:
    Arachne's numeric policy is set as ``arachne`` loads.
    """
    if name == "arachne":
        import arachne  # noqa: F401
    else:
        import manim  # noqa: F401


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--engine", choices=("arachne", "ce"), required=True)
    parser.add_argument("--scene", choices=SCENES)
    parser.add_argument("--count", type=int, help="the scene's count of marks")
    parser.add_argument("--size", default="1920x1080")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--cpus", default="0,1")
    parser.add_argument("--light", choices=("ce", "soft"), default="ce")
    parser.add_argument("--schedule", default="auto")
    parser.add_argument("--budget-s", type=float, default=committed.BUDGET_S)
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--started-at",
        type=float,
        default=LAUNCHED,
        help="the launch, in seconds since the epoch, the budget runs from",
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        return smoke(args)
    if args.scene is None:
        parser.error("--scene is needed")
    args.size = tuple(int(v) for v in args.size.split("x"))
    pinned = pin([int(c) for c in args.cpus.split(",")])
    import_engine(args.engine)
    import scenes

    frames = _frames(args, args.scene, args.count or scenes.COUNTS[args.scene])
    with _output(args.out) as out:
        row(
            frames,
            schedule=args.schedule,
            budget_s=args.budget_s,
            out=out,
            started_at=args.started_at,
            start={
                "pinned": pinned,
                "machine": f"{platform.machine()} {platform.processor()}".strip(),
            },
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
