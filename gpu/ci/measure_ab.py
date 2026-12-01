"""The pairing of gpu/ci/measure_ab.sh's four runs (base, head, base, head on one runner): per
case, each side's timed frame draws (every one a wall time that includes the read-back's wait),
the core's own rasterize in each run (the runner's drift between runs, which no drawer change
moves), and the head's median against the base's.

    python gpu/ci/measure_ab.py <dir> <ab.json> <ab.md> --base <sha> --head <sha> [--runner <text>]
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

SIDES = ("base", "head")
ROUNDS = (1, 2)


def _runs(root: Path) -> tuple[dict[tuple[str, int], dict[str, dict]], list[str]]:
    """Each run's cases by name, and the runs missing (no directory, or no device record: the
    tool never opened its drawer).
    """
    runs, missing = {}, []
    for side in SIDES:
        for round_ in ROUNDS:
            d = root / f"{side}-{round_}"
            cases = {}
            if not (d / "device.json").exists():
                missing.append(f"{side}-{round_}")
            for path in sorted(d.glob("*.json")):
                if path.name in ("device.json", "contract.json") or path.name.endswith(
                    ".compare.json"
                ):
                    continue
                record = json.loads(path.read_text())
                compared = d / f"{record['name']}.compare.json"
                record["compare"] = (
                    json.loads(compared.read_text()) if compared.exists() else None
                )
                cases[record["name"]] = record
            runs[(side, round_)] = cases
    return runs, missing


def _passing(c: dict) -> str | None:
    """Why a case's draw does not count (refused, failed, compared other than a pass, a pixel
    past 1/255), or None.
    """
    if "error" in c:
        return f"failed: {c['error']}"
    exact = c.get("arms", {}).get("exact")
    if exact is None:
        return "no exact arm"
    if "refused" in exact:
        return f"refused: {exact['refused']}"
    found = (c.get("compare") or {}).get("exact")
    if found is None:
        return "not compared"
    if found.get("verdict") != "pass":
        return f"verdict {found.get('verdict')}"
    if (found.get("pixels") or {}).get("past_one"):
        return f"{found['pixels']['past_one']} pixels past 1/255"
    return None


def pair(root: Path) -> tuple[dict, bool]:
    """The pairing, and whether it is complete (every round ran and holds every case)."""
    runs, missing = _runs(root)
    names = sorted({n for cases in runs.values() for n in cases})
    complete = not missing and bool(names)
    rows = []
    for name in names:
        row: dict = {"case": name, "problems": []}
        for side in SIDES:
            frames, raster, batches = [], [], set()
            for round_ in ROUNDS:
                c = runs[(side, round_)].get(name)
                if c is None:
                    row["problems"].append(f"missing from {side}-{round_}")
                    complete = False
                    continue
                why = _passing(c)
                if why:
                    row["problems"].append(f"{side}-{round_}: {why}")
                exact = c.get("arms", {}).get("exact", {})
                timed = [t["wall_s"] for t in exact.get("timings", []) if "wall_s" in t]
                if not timed:
                    row["problems"].append(f"{side}-{round_}: no timed draw")
                frames += timed
                if "rasterize_s" in c.get("core", {}):
                    raster.append(c["core"]["rasterize_s"])
                if "reported" in exact:
                    batches.add(exact["reported"]["stats"]["batches"])
            row[side] = {
                "frames_s": frames,
                "median_s": statistics.median(frames) if frames else None,
                "core_rasterize_s": raster,
                "batches": sorted(batches),
            }
        # A ratio only for a matched pair: both sides drawn, passing, in every round.
        row["matched"] = not row["problems"]
        b, h = row["base"]["median_s"], row["head"]["median_s"]
        row["head_over_base"] = h / b if row["matched"] and b and h else None
        rows.append(row)
    return {"missing_runs": missing, "complete": complete, "rows": rows}, complete


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("json_out", type=Path)
    parser.add_argument("md_out", type=Path)
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--runner", default="")
    args = parser.parse_args()
    paired, complete = pair(args.root)
    out = {"base": args.base, "head": args.head, "runner": args.runner} | paired
    args.json_out.write_text(json.dumps(out, indent=1))
    lines = [
        f"# One runner, two revisions in alternation (base {args.base[:9]}, head {args.head[:9]})",
        "",
        f"Runner: {args.runner}. Runs in the order base, head, base, head; every frame time a wall"
        " time that includes the read-back's wait; the core's rasterize in each run shows the"
        " runner's drift between runs. A ratio is given only for a matched pair (both sides"
        " drawn and passing in every round).",
        "",
    ]
    if not complete:
        lines += [
            "**INCOMPLETE:** "
            + "; ".join(
                [f"run {m} missing" for m in paired["missing_runs"]]
                + [
                    p
                    for r in paired["rows"]
                    for p in r["problems"]
                    if p.startswith("missing")
                ]
            )
            + (" (no case at all)" if not paired["rows"] else ""),
            "",
        ]
    lines += [
        "| case | base frames s | head frames s | head / base | batches base, head |"
        " core rasterize s base | core rasterize s head | pair |",
        "|---|---|---|---|---|---|---|---|",
    ]

    def fmt(xs: list[float]) -> str:
        return " / ".join(f"{x:.2f}" for x in xs) or "-"

    for row in paired["rows"]:
        b, h = row["base"], row["head"]
        ratio = f"{row['head_over_base']:.3f}" if row["head_over_base"] else "-"
        state = (
            "matched, passing"
            if row["matched"]
            else "NOT MATCHED: " + "; ".join(row["problems"])
        )
        lines.append(
            f"| {row['case']} | {fmt(b['frames_s'])} | {fmt(h['frames_s'])} | {ratio}"
            f" | {b['batches']}, {h['batches']} | {fmt(b['core_rasterize_s'])}"
            f" | {fmt(h['core_rasterize_s'])} | {state} |"
        )
    args.md_out.write_text("\n".join(lines) + "\n")
    if not complete:
        print("measure_ab: incomplete pairing: a run or a case is missing")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
