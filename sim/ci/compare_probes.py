"""sim-probe.yml's last job: the probe's output on three systems, side by side.

``compare_probes.py <dir>``
    Reads ``probe-<system>.txt`` for linux-x86_64, windows-x86_64 and macos-arm64, prints each
    world's digest, each case's bits and each fluid's flow digest for the three, and fails unless
    the two x86-64 files are byte-identical and every line of ``FLUIDS`` is present and the same on
    all three systems. Whether macOS on arm64 agrees on a world or a case is printed and binds
    nothing: a world's identity across architectures is not required. A fluid's is: its arithmetic
    is the crate's own on every system, and the margins its findings are judged by rest on that.
"""

from __future__ import annotations

import sys
from pathlib import Path

SYSTEMS = ("linux-x86_64", "windows-x86_64", "macos-arm64")
FLUIDS = ("fluid 2d", "fluid ramp")


def read(text: str) -> dict[str, str]:
    """``world``, ``case`` and ``fluid`` lines (three words each), by their first two words."""
    entries: dict[str, str] = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) == 3 and fields[0] in ("world", "case", "fluid"):
            name = f"{fields[0]} {fields[1]}"
            if name in entries:
                sys.exit(f"compare: {name} appears twice")
            entries[name] = fields[2]
    return entries


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    texts = {s: (Path(sys.argv[1]) / f"probe-{s}.txt").read_bytes() for s in SYSTEMS}
    outputs = {s: read(t.decode()) for s, t in texts.items()}
    names = list(dict.fromkeys(n for s in SYSTEMS for n in outputs[s]))
    width = max(len(n) for n in names)
    print(f"{'':{width}}  " + "  ".join(SYSTEMS))
    for name in names:
        values = [outputs[s].get(name, "-") for s in SYSTEMS]
        marks = "" if values[0] == values[1] else "  x86-64 DISAGREE"
        arm = ""
        if values[2] != values[0]:
            arm = "  arm64 DISAGREES" if name in FLUIDS else "  (arm64 differs)"
        print(f"{name:{width}}  " + "  ".join(v[:16] for v in values) + marks + arm)
    linux, windows = texts["linux-x86_64"], texts["windows-x86_64"]
    agree = sum(
        outputs["linux-x86_64"].get(n) == outputs["windows-x86_64"].get(n)
        for n in names
    )
    print(f"probe: linux-x86_64 and windows-x86_64 agree on {agree}/{len(names)} cases")
    failed = False
    if linux == windows:
        print("probe: the linux-x86_64 and windows-x86_64 outputs are byte-identical")
    else:
        print("probe: the linux-x86_64 and windows-x86_64 outputs differ")
        failed = True
    for fluid in FLUIDS:
        values = {s: outputs[s].get(fluid) for s in SYSTEMS}
        if None in values.values() or len(set(values.values())) != 1:
            missing = [s for s, v in values.items() if v is None]
            print(
                f"probe: {fluid} is not the same on all three systems"
                + (f" (missing on {', '.join(missing)})" if missing else "")
            )
            failed = True
        else:
            print(f"probe: {fluid} is identical on all three systems")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
