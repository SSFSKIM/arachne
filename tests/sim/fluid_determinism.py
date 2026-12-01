"""The fluid of :class:`.fluid_scenes.LiteralFlow` baked, and its digests
set against the committed ones.

Three digests, compared apart, read by the rule :mod:`.determinism` states
for a world: the declaration digest (what the fluid's crate was given, as
its occurrence holds it); the flow digest (in a world's place of the motion
digest: the SHA-256 of the flow bytes, which the crate's ``flow_bytes``
writes, for ``dye`` then ``velocity`` the name, the row's shape as unsigned
32-bit integers and the values, with no identity, so that it is the same on
every build); and the trace digest (the content key, which carries the
build's identity, compared only where the build is the committed one). The
probe's ``fluid 2d`` line is the same rule over the probe's own flow.

Run as a script, it bakes the scene once and writes what it found as JSON
with the keys :mod:`.determinism` writes (``motion`` is the flow digest,
and the fluid stands in the list of ``worlds``), for the driver that
compares machines::

    python tests/sim/fluid_determinism.py LiteralFlow --out flow.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

import arachne
from arachne.session import Session
from arachne.simulation import fluid as fluid_module

try:
    from . import determinism
except ImportError:  # run as a script
    sys.path.insert(0, str(Path(__file__).parent))
    import determinism  # type: ignore[no-redef]

SCENES_FILE = Path(__file__).with_name("fluid_scenes.py")
SCENES = ("LiteralFlow",)
#: The fluid's name in the JSON's list of ``worlds``.
NAME = "flow"
#: The stay spans the scene: ticks 0 to 5 s at 60 a second.
LAST_TICK = 300
CONFIG = determinism.CONFIG
GO_TIMEOUT_S = determinism.GO_TIMEOUT_S
#: The build the trace digest was committed on (x86-64 Linux), a world's.
BUILD = determinism.BUILD

#: The committed declaration and trace digests, by (scene, fluid).
COMMITTED: dict[tuple[str, str], tuple[str, str]] = {
    ("LiteralFlow", NAME): (
        "a2f868afe5ec472febd80ec4b19876c7",
        "e279563cfa02a50abfddd32d5ba11d79",
    ),
}
#: The committed flow digests, by (scene, fluid): the same on every machine.
FLOW: dict[tuple[str, str], str] = {
    ("LiteralFlow", NAME): (
        "2db5493e7ba636f4e2e7602ea1f66b77a4c48ae242a9083ee2c1cd2a123b6bab"
    ),
}
#: What the committed scene's bake finds, each ``[signal, row, tick, value,
#: limit]``: a flow judged as a world's is, at the rise of each value over its
#: limit. Both are of the lead, the first two ticks of its start from rest.
FOUND: dict[tuple[str, str], list[list[object]]] = {
    ("LiteralFlow", NAME): [
        ["flow_speed", 0, -15, None, 2.0],
        ["flow_divergence", 0, -14, None, 2e-4],
    ],
}


def flow_bytes(dye: np.ndarray, velocity: np.ndarray) -> bytes:
    """The crate's flow bytes of these rows: for ``dye`` then ``velocity``,
    its name, its row's shape as unsigned 32-bit integers (without the rows
    axis) and its values, little-endian in row-major order.
    """
    out = []
    for name, values in (("dye", dye), ("velocity", velocity)):
        array = np.ascontiguousarray(values, dtype="<f4")
        out.append(name.encode())
        out.append(np.asarray(array.shape[1:], dtype="<u4").tobytes())
        out.append(array.tobytes())
    return b"".join(out)


def flow_digest(dye: np.ndarray, velocity: np.ndarray) -> str:
    """The SHA-256 of :func:`flow_bytes`."""
    return hashlib.sha256(flow_bytes(dye, velocity)).hexdigest()


def _digest(*parts: bytes) -> str:
    digest = hashlib.blake2b(digest_size=16)
    for part in parts:
        digest.update(part)
    return digest.hexdigest()


def _fluid(session: Session, scene: str) -> dict[str, Any]:
    made = session.module.MADE[NAME]
    bakes = session.record.bakes
    occurrence = bakes.occurrence(made._bake.ordinal)
    if (occurrence.first_tick, occurrence.last_tick) != (0, LAST_TICK):
        raise AssertionError(
            f"{scene}'s fluid stayed from tick {occurrence.first_tick} to"
            f" {occurrence.last_tick}, not 0 to {LAST_TICK}"
        )
    content = bakes.contents[occurrence.content]
    declared = fluid_module.build(made._declaration).declaration_bytes()
    if (
        determinism._declaration_digest(declared, content.ticks)
        != occurrence.declaration
    ):
        raise AssertionError(
            f"{scene}'s fluid: the declaration bytes it holds are not the ones its"
            " occurrence's digest covers"
        )
    identity = content.identity
    dye = content.channels["dye"].values
    velocity = content.channels["velocity"].values
    committed = COMMITTED.get((scene, NAME))
    return {
        "world": NAME,
        "declaration": occurrence.declaration.hex(),
        "motion": flow_digest(dye, velocity),
        "trace": occurrence.content.hex(),
        "build": identity.build,
        "identity": "; ".join(
            (
                f"{identity.producer} {identity.producer_version}",
                f"{identity.solver} {identity.solver_version}",
                identity.integrator,
                identity.build,
                ",".join(sorted(identity.features)),
            )
        ),
        "committed": None
        if committed is None
        else {
            "declaration": committed[0],
            "motion": FLOW[(scene, NAME)],
            "trace": committed[1],
            "build": BUILD,
        },
        "parts": {
            "identity": _digest(repr(tuple(identity.strings())).encode()),
            "dye": _digest(dye.tobytes()),
            "velocity": _digest(velocity.tobytes()),
        },
        "findings": len(occurrence.findings),
        "found": [
            [
                f.detail["signal"],
                f.row,
                f.detail["tick"],
                f.detail["value"],
                f.detail["limit"],
            ]
            for f in occurrence.findings
        ],
        "detail": {
            "fields": [[name, repr(value)] for name, value in _fields(made)],
            "rows": [
                hashlib.blake2b(
                    dye[row].tobytes() + velocity[row].tobytes(), digest_size=4
                ).hexdigest()
                for row in range(content.ticks)
            ],
            "contacts": [],
            "inputs": None,
        },
    }


def _fields(made: Any) -> list[tuple[str, Any]]:
    """The fluid's declared fields, in order; a start in motion by its bytes'
    digest.
    """
    declaration = made._declaration
    out = []
    for name in type(declaration).__dataclass_fields__:
        value = getattr(declaration, name)
        if name == "velocity" and value is not None:
            value = tuple(_digest(part) for part in value)
        out.append((name, value))
    return out


def bake(scene: str, fps: int | None = None) -> dict[str, Any]:
    """Bake ``scene`` once, in a session of its own: the fluid's digests,
    identity and detail, and the bake's window on the host's monotonic
    clock, taken around the session's opening; at the frame rate ``fps``
    when given.
    """
    if scene not in SCENES:
        raise ValueError(f"No scene {scene!r}: one of {', '.join(SCENES)}.")
    with (
        tempfile.TemporaryDirectory() as media,
        arachne.tempconfig({"media_dir": media}),
    ):
        started = time.monotonic_ns()
        config = CONFIG if fps is None else {**CONFIG, "frame_rate": fps}
        session = Session.open(SCENES_FILE, scene, config=config, probe=False)
        ended = time.monotonic_ns()
        try:
            found = [_fluid(session, scene)]
        finally:
            session.close()
    return {
        "scene": scene,
        "engine": arachne.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "machine": f"{platform.system()} {platform.machine()}",
        "seconds": round((ended - started) / 1e9, 3),
        "window_ns": [started, ended],
        "clock": "monotonic",
        "worlds": found,
    }


def problems(case: dict[str, Any]) -> list[str]:
    """What in a baked scene breaks the rule against the committed digests,
    one line each; none when the fluid gives the committed ones.
    """
    scene = case["scene"]
    fluids = {w["world"]: w for w in case["worlds"]}
    found = []
    if sorted(fluids) != [NAME]:
        found.append(f"{scene}: fluids {sorted(fluids)}, not {[NAME]}")
    flow = fluids.get(NAME)
    if flow is None:
        return found
    declaration, trace = COMMITTED[(scene, NAME)]
    where = f"{scene} {NAME}"
    if flow["declaration"] != declaration:
        found.append(
            f"{where}: DECLARATION: the declaration bytes are not the committed ones"
            f" although every input is a literal (declaration {flow['declaration']},"
            f" committed {declaration})"
        )
    elif flow["motion"] != FLOW[(scene, NAME)]:
        found.append(
            f"{where}: FLOW: the declaration bytes are the committed ones and the"
            f" flow bytes are not (flow {flow['motion']}, committed"
            f" {FLOW[(scene, NAME)]}): equal declarations computed a different flow"
        )
    elif flow["build"] == BUILD and flow["trace"] != trace:
        found.append(
            f"{where}: IDENTITY: the declaration and flow bytes are the committed"
            " ones, on the committed build, and the trace bytes are not (trace"
            f" {flow['trace']}, committed {trace}): the identity alone differs"
            f" ({flow['identity']})"
        )
    return found


def report(case: dict[str, Any], found: list[str]) -> str:
    """The problems, then what the fluid gave, as :data:`COMMITTED` and
    :data:`FLOW` would hold it.
    """
    lines = [
        *found,
        f"{case['scene']}, {case['machine']}, baked in {case['seconds']} s:",
    ]
    for flow in case["worlds"]:
        lines += [
            f"  {flow['world']}: identity {flow['identity']}; findings"
            f" {flow['findings']}",
            f"    build {flow['build']}"
            f"{'' if flow['build'] == BUILD else ' (not the committed build)'}",
            f'    ("{case["scene"]}", NAME): ("{flow["declaration"]}",'
            f' "{flow["trace"]}"), flow "{flow["motion"]}"',
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Bake the fluid's determinism scene once and write its digests."
    )
    parser.add_argument("scene", choices=SCENES)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ready", type=Path)
    parser.add_argument("--go", type=Path)
    args = parser.parse_args(argv)
    if args.ready is not None:
        args.ready.touch()
    if args.go is not None:
        waited = time.monotonic()
        while not args.go.exists():
            if time.monotonic() - waited > GO_TIMEOUT_S:
                print(f"no {args.go} within {GO_TIMEOUT_S} s", file=sys.stderr)
                return 2
            time.sleep(0.005)
    case = bake(args.scene)
    case["problems"] = problems(case)
    written = args.out.with_name(f".{args.out.name}.{os.getpid()}")
    written.write_text(json.dumps(case, sort_keys=True) + "\n")
    os.replace(written, args.out)
    for flow in case["worlds"]:
        print(
            f"{case['scene']} {flow['world']} declaration={flow['declaration']}"
            f" motion={flow['motion']} trace={flow['trace']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
