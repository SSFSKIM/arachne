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


def _runs(root: Path) -> dict[tuple[str, int], dict[str, dict]]:
    runs = {}
    for side in ("base", "head"):
        for round_ in (1, 2):
            d = root / f"{side}-{round_}"
            cases = {}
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
    return runs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("json_out", type=Path)
    parser.add_argument("md_out", type=Path)
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--runner", default="")
    args = parser.parse_args()
    runs = _runs(args.root)
    names = sorted({n for cases in runs.values() for n in cases})
    rows = []
    for name in names:
        row: dict = {"case": name}
        for side in ("base", "head"):
            frames, raster, batches, verdicts = [], [], set(), set()
            for round_ in (1, 2):
                c = runs[(side, round_)].get(name)
                if c is None:
                    continue
                exact = c.get("arms", {}).get("exact", {})
                frames += [
                    t["wall_s"] for t in exact.get("timings", []) if "wall_s" in t
                ]
                if "rasterize_s" in c.get("core", {}):
                    raster.append(c["core"]["rasterize_s"])
                if "reported" in exact:
                    batches.add(exact["reported"]["stats"]["batches"])
                found = (c.get("compare") or {}).get("exact") or {}
                verdicts.add(
                    f"{found.get('verdict')}, past one {(found.get('pixels') or {}).get('past_one')}"
                )
            row[side] = {
                "frames_s": frames,
                "median_s": statistics.median(frames) if frames else None,
                "core_rasterize_s": raster,
                "batches": sorted(batches),
                "verdicts": sorted(verdicts),
            }
        b, h = row["base"]["median_s"], row["head"]["median_s"]
        row["head_over_base"] = h / b if b and h else None
        rows.append(row)
    out = {"base": args.base, "head": args.head, "runner": args.runner, "rows": rows}
    args.json_out.write_text(json.dumps(out, indent=1))
    lines = [
        f"# One runner, two revisions in alternation (base {args.base[:9]}, head {args.head[:9]})",
        "",
        f"Runner: {args.runner}. Runs in the order base, head, base, head; every frame time a wall"
        " time that includes the read-back's wait; the core's rasterize in each run shows the"
        " runner's drift between runs.",
        "",
        "| case | base frames s | head frames s | head / base | batches base, head |"
        " core rasterize s base | core rasterize s head | verdicts base; head |",
        "|---|---|---|---|---|---|---|---|",
    ]

    def fmt(xs: list[float]) -> str:
        return " / ".join(f"{x:.2f}" for x in xs) or "-"

    for row in rows:
        b, h = row["base"], row["head"]
        ratio = f"{row['head_over_base']:.3f}" if row["head_over_base"] else "-"
        lines.append(
            f"| {row['case']} | {fmt(b['frames_s'])} | {fmt(h['frames_s'])} | {ratio}"
            f" | {b['batches']}, {h['batches']} | {fmt(b['core_rasterize_s'])}"
            f" | {fmt(h['core_rasterize_s'])} | {'; '.join(b['verdicts'])}; {'; '.join(h['verdicts'])} |"
        )
    args.md_out.write_text("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
