"""The comparison of one case of the drawer's measurement (`gpu/examples/drawer_measure.rs`).

    python gpu/ci/measure_compare.py <dir> <case>

Reads the case's frames and leaves and writes ``<case>.compare.json``: for each arm of the drawer,
and for the control, the verdict of ``arachne_compare.compare`` in its two-renderer mode
(``cross``), the core's frame the reference and the drawer's the candidate, each side's object
map reduced from its own draw's leaves by :func:`object_map`, one function of plain data, both
maps complete, no edge budget; the cheap pass's flags; the pixels outside the drawer's flags that
differ from the core's by more than 1 of 255 in any channel, counted; and the drawer's flagged
pixels, counted and grouped (8-connected), with the largest group against a cluster.

Whenever a side has pixels past 1 of 255 or flagged pixels, every one of them is kept, losslessly,
in ``<case>.<side>.pixels.npz`` (``past_one``: each pixel's index ``y * width + x``, its widest
channel gap, the core's and the drawer's bytes; ``flagged``: each flagged pixel's index and its
flags), named with its count and sha256 in the comparison; for the exact arm and the control,
whose nonzero lists are not predicted, the file's bytes are carried in the comparison too
(base64), so a log that prints it maps every pixel. The sides compared are the ones the case's
record says were drawn, never files found by name, and the comparison carries the record's run.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
from arachne_compare import (
    ArrayFrames,
    ChangedSet,
    Footprint,
    HandedMaps,
    ObjectMap,
    Thresholds,
    cheap,
    compare,
)
from scipy import ndimage

LEAF = np.dtype(
    [("x", "<u4"), ("y", "<u4"), ("object", "<u4"), ("part", "<u4"), ("bits", "<u4")]
)
SHOWN, ABOVE, CROSSING = 1, 2, 4
UNDECIDED, COVERAGE = 1, 2
NO_BOX = (0, 0, 0, 0)
#: The sides whose nonzero pixel lists the comparison carries whole.
CARRIED = ("exact", "control")


def object_map(
    rows: np.ndarray,
    size: tuple[int, int],
    held: np.ndarray,
    groups: dict[int, list[int]],
) -> ObjectMap:
    """The complete map of one draw from its leaves, as the core's map is read from its
    contributor report (``arachne.timeline.footprint._report_map``).

    ``rows``: every leaf of every pixel, each pixel's bottom first, with its object, its part
    and its bits (shown; a leaf of another object above it; the pixel a crossing). ``held``:
    every object the frame draws; ``groups``: each face group's object and its parts, whose
    faces are entries ``"<object>/<part>"`` with the group as parent. A footprint is the pixels
    where a leaf of it is shown; it is whole unless at some pixel it is not shown, or a leaf of it
    is hidden under another object's or beside one at a crossing, or it reaches the frame's
    outermost rows or columns. An object shown nowhere is examined and empty.
    """
    height, width = size
    pixel = rows["y"].astype(np.int64) * width + rows["x"].astype(np.int64)
    order = np.argsort(pixel, kind="stable")
    rows, pixel = rows[order], pixel[order]
    obj = rows["object"].astype(np.int64)
    shown = (rows["bits"] & SHOWN) != 0
    above = (rows["bits"] & ABOVE) != 0
    crossing = (rows["bits"] & CROSSING) != 0

    present = np.unique((pixel << 32) | obj)
    owners = np.bincount(present >> 32, minlength=height * width)
    mixed = owners[pixel] > 1
    seen = np.unique((pixel[shown] << 32) | obj[shown])
    hidden = set(np.unique(obj[~shown & (above | (crossing & mixed))]).tolist())
    unseen = np.setdiff1d(present, seen, assume_unique=True)
    hidden |= set(np.unique(unseen & 0xFFFFFFFF).tolist())
    x, y = rows["x"], rows["y"]
    border = (x == 0) | (x == width - 1) | (y == 0) | (y == height - 1)
    edge = set(np.unique(obj[border]).tolist())

    # Faces of face groups: a few records' leaves, read one by one.
    faces_shown: dict[str, list[int]] = {}
    in_group = np.isin(obj, np.fromiter(groups, dtype=np.int64, count=len(groups)))
    if in_group.any():
        here: dict[int, tuple[set[str], set[str]]] = {}
        for i in np.flatnonzero(in_group):
            face = f"{obj[i]}/{int(rows['part'][i])}"
            at = int(pixel[i])
            present_here, seen_here = here.setdefault(at, (set(), set()))
            present_here.add(face)
            if shown[i]:
                seen_here.add(face)
                faces_shown.setdefault(face, []).append(at)
            else:
                hidden.add(face)
            if border[i]:
                edge.add(face)
        for present_here, seen_here in here.values():
            hidden |= present_here - seen_here

    by_object: dict[str, np.ndarray] = {}
    if len(seen):
        keyed = np.sort(((seen & 0xFFFFFFFF) << 32) | (seen >> 32))
        names = keyed >> 32
        cuts = np.flatnonzero(np.diff(names)) + 1
        for chunk in np.split(keyed, cuts):
            by_object[str(int(chunk[0] >> 32))] = chunk & 0xFFFFFFFF
    for face, at in faces_shown.items():
        by_object[face] = np.unique(np.asarray(at, dtype=np.int64))

    entries: list[tuple[str, str | None]] = []
    listed: set[str] = set()
    for o in sorted(set(held.tolist()) | set(np.unique(obj).tolist())):
        entries.append((str(o), None))
        listed.add(str(o))
        entries.extend((f"{o}/{part}", str(o)) for part in groups.get(o, ()))
    for face in faces_shown:
        if face not in listed and face not in {n for n, _ in entries}:
            entries.append((face, face.split("/")[0]))

    footprints: dict[str, Footprint] = {}
    for name, parent in entries:
        found = by_object.get(name)
        if found is None or not len(found):
            footprints[name] = Footprint(
                NO_BOX, np.zeros((0, 0), dtype=bool), parent=parent, whole=False
            )
            continue
        ys, xs = np.divmod(found, width)
        box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        mask = np.zeros((box[3] - box[1], box[2] - box[0]), dtype=bool)
        mask[ys - box[1], xs - box[0]] = True
        key = int(name) if parent is None else name
        footprints[name] = Footprint(
            box,
            mask,
            parent=parent,
            whole=key not in hidden and key not in edge,
        )
    return ObjectMap((height, width), footprints, complete=True)


def _frame(path: Path, size: tuple[int, int]) -> np.ndarray:
    height, width = size
    return np.fromfile(path, dtype=np.uint8).reshape(height, width, 4)


def _apart(
    core: np.ndarray, ours: np.ndarray, flags: np.ndarray, cluster: float
) -> tuple[dict, dict[str, np.ndarray]]:
    """Pixels outside the drawer's flags more than 1 of 255 from the core's; the flagged
    pixels and their largest 8-connected group; and every such pixel, as arrays.
    """
    width = core.shape[1]
    gap = np.abs(core.astype(np.int16) - ours.astype(np.int16)).max(axis=2)
    flagged = flags != 0
    apart = (gap > 1) & ~flagged
    ys, xs = np.nonzero(apart)
    fys, fxs = np.nonzero(flagged)
    lists = {
        "past_one_index": (ys.astype(np.uint64) * width + xs).astype(np.uint32),
        "past_one_gap": gap[ys, xs].astype(np.uint8),
        "past_one_core": core[ys, xs],
        "past_one_drawer": ours[ys, xs],
        "flagged_index": (fys.astype(np.uint64) * width + fxs).astype(np.uint32),
        "flagged_flags": flags[fys, fxs].astype(np.uint8),
    }
    labels, groups = ndimage.label(flagged, structure=np.ones((3, 3), dtype=bool))
    largest = int(np.bincount(labels.ravel())[1:].max()) if groups else 0
    return {
        "widest_gap_unflagged": int(gap[~flagged].max()) if (~flagged).any() else 0,
        "past_one": int(apart.sum()),
        "undecided": int(((flags & UNDECIDED) != 0).sum()),
        "coverage": int(((flags & COVERAGE) != 0).sum()),
        "flagged_groups": int(groups),
        "largest_flagged_group": largest,
        "cluster_pixels": cluster,
        "flagged_group_past_cluster": largest > cluster,
    }, lists


def _keep_lists(
    root: Path, case: str, side: str, pixels: dict, lists: dict[str, np.ndarray]
) -> dict | None:
    """Every pixel past 1 of 255 and every flagged pixel of a side, kept losslessly when there
    are any; what names the file (and, for the carried sides, its bytes).
    """
    if not pixels["past_one"] and not len(lists["flagged_index"]):
        return None
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **lists)
    data = buffer.getvalue()
    path = root / f"{case}.{side}.pixels.npz"
    path.write_bytes(data)
    kept = {
        "file": path.name,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "past_one": int(len(lists["past_one_index"])),
        "flagged": int(len(lists["flagged_index"])),
    }
    if side in CARRIED:
        kept["npz_base64"] = base64.b64encode(data).decode("ascii")
    return kept


def _verdict(
    case: str,
    core: np.ndarray,
    ours: np.ndarray,
    core_map: ObjectMap,
    our_map: ObjectMap,
) -> dict:
    fps = Fraction(15)
    reference = ArrayFrames([core], fps)
    candidate = ArrayFrames([ours], fps)
    verdict = compare(
        reference,
        candidate,
        mode="cross",
        maps=HandedMaps({0: core_map}, {0: our_map}),
        changed=lambda i, j: ChangedSet(frozenset()),
        plays=[(0, 1)],
        fps=fps,
        seed=0,
        key=case,
        thresholds=Thresholds(),
        sampled=[0],
    )
    found = verdict.to_dict()
    edges = found.pop("edges")
    found["edge_objects"] = len(edges)
    (frame,) = cheap(reference, candidate, mode="cross")
    found["cheap"] = {
        "flagged": bool(frame.flagged),
        "changed_pixels": int(frame.changed_pixels),
        "clusters": [
            {"box": list(g.box), "pixels": int(g.pixels), "peak": int(g.peak)}
            for g in frame.clusters
        ],
        "below": len(frame.below),
    }
    return found


def main(directory: str, case: str) -> int:
    root = Path(directory)
    record = json.loads((root / f"{case}.json").read_text())
    width, height = record["size"]
    size = (height, width)
    held = np.fromfile(root / f"{case}.held", dtype="<u4").astype(np.int64)
    groups = {int(o): [int(p) for p in parts] for o, parts in record["groups"]}
    cluster = 0.0002 * width * height
    core = _frame(root / f"{case}.core.rgba", size)
    core_rows = np.fromfile(root / f"{case}.core.leaves", dtype=LEAF)
    core_map = object_map(core_rows, size, held, groups)
    out: dict = {
        "case": case,
        "size": [width, height],
        "objects": len(core_map.objects),
    }
    out["run"] = record.get("run")
    # The sides the record says were drawn (a refused arm has no frame).
    arms = record.get("arms", {})
    sides = [
        arm
        for arm in ("exact", "approximate")
        if arm in arms and "reported" in arms[arm]
    ]
    if "stats" in (record.get("control") or {}):
        sides.append("control")
    for side in sides:
        ours = _frame(root / f"{case}.{side}.rgba", size)
        flags = np.fromfile(root / f"{case}.{side}.flags", dtype=np.uint8).reshape(size)
        rows = np.fromfile(root / f"{case}.{side}.leaves", dtype=LEAF)
        our_map = object_map(rows, size, held, groups)
        found = _verdict(case, core, ours, core_map, our_map)
        found["pixels"], lists = _apart(core, ours, flags, cluster)
        found["pixels"]["lists"] = _keep_lists(root, case, side, found["pixels"], lists)
        out[side] = found
    (root / f"{case}.compare.json").write_text(json.dumps(out, indent=1))
    for side in sides:
        found = out[side]
        codes = sorted({f["code"] for f in found["findings"]})
        print(
            f"COMPARE {case} {side}: {found['verdict']} {codes} "
            f"untested={found['counts']['presence_untested']} "
            f"past_one={found['pixels']['past_one']} "
            f"flagged={found['pixels']['undecided'] + found['pixels']['coverage']} "
            f"cheap_flagged={found['cheap']['flagged']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(*sys.argv[1:]))
