"""The comparison of one case of the drawer's diagnosis (`gpu/examples/drawer_diag.rs`).

    python gpu/ci/diag_compare.py <dir> <case>

Reads the case's record, the core's frame and leaves, and the frame of each side the record names
(the drawer's own, ``drawer``; each peel's, ``peel-<K>`` and ``peel-all``), and writes
``<case>.compare.json``: for each side, the verdict of ``arachne_compare.compare`` in its
two-renderer mode (``cross``, at XJ's thresholds: a pixel changed past 8 of 255, a cluster past
0.02% of the frame holding a change past 16), the core's frame the reference, as
`measure_compare.py` reads it; and its pixels' gaps (the widest, and how many pixels are past 1, 8
and 16 of 255). A peel reports no leaves, so the core's object map stands for both sides: presence
is not what is compared, every pixel is.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def gaps(core: np.ndarray, ours: np.ndarray) -> dict:
    gap = np.abs(core.astype(np.int16) - ours.astype(np.int16)).max(axis=2)
    return {
        "widest": int(gap.max()) if gap.size else 0,
        "past_1": int((gap > 1).sum()),
        "past_8": int((gap > 8).sum()),
        "past_16": int((gap > 16).sum()),
    }


def main(directory: str, case: str) -> int:
    # The comparator's own reading of a case's files (and its environment's packages).
    from measure_compare import LEAF, _frame, _verdict, object_map

    root = Path(directory)
    record = json.loads((root / f"{case}.json").read_text())
    width, height = record["size"]
    size = (height, width)
    held = np.fromfile(root / f"{case}.held", dtype="<u4").astype(np.int64)
    groups = {int(o): [int(p) for p in parts] for o, parts in record["groups"]}
    core = _frame(root / f"{case}.core.rgba", size)
    rows = np.fromfile(root / f"{case}.core.leaves", dtype=LEAF)
    core_map = object_map(rows, size, held, groups)
    out: dict = {
        "case": case,
        "run": record.get("run"),
        "size": [width, height],
        "objects": len(core_map.objects),
        "sides": {},
    }
    for side in record.get("sides", []):
        ours = _frame(root / f"{case}.{side}.rgba", size)
        found = _verdict(case, core, ours, core_map, core_map)
        found["gaps"] = gaps(core, ours)
        out["sides"][side] = found
    (root / f"{case}.compare.json").write_text(json.dumps(out, indent=1))
    for side, found in out["sides"].items():
        codes = sorted({f["code"] for f in found["findings"]})
        print(
            f"DIAG-COMPARE {case} {side}: {found['verdict']} {codes} "
            f"widest={found['gaps']['widest']} past_16={found['gaps']['past_16']} "
            f"cheap_flagged={found['cheap']['flagged']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
