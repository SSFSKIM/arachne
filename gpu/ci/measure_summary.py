"""The drawer's measurement, summed up: ``measure.json`` and ``measure.md`` from the cases
``gpu/examples/drawer_measure.rs`` wrote and ``gpu/ci/measure_compare.py`` compared.

    python gpu/ci/measure_summary.py <cases dir> <measure.json> <measure.md> [--part <name>]
        [--runner <text>] [--seconds <n>]

Every drawer time is a wall time that includes the read-back's wait (the drawer's read-backs
block); ``counting`` is the per-tile count's pass and its read-back, the wait included. The core's
times are the runner's CPU's: the preparation is not rule 4's reading, which is the L4 host's.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

MIB = 1 << 20
#: WebGPU's default storage binding, and larger bindings a request could name.
DEFAULT_BINDING = 128 * MIB
BINDINGS = [256 * MIB, 512 * MIB, 1024 * MIB, 2048 * MIB, 4096 * MIB]


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _work_bytes(stats: dict) -> int:
    """One pool record's bytes in the drawer's work binding: its own, its scratch's, its rows'
    and its fragment slot's.
    """
    return DEFAULT_BINDING // stats["pool_records"] if stats.get("pool_records") else 0


def _batches_at(fragments: int, record: int, binding: int) -> int:
    """The fewest batches a binding of ``binding`` bytes gives ``fragments`` (a lower bound:
    the drawer packs whole tiles, and splits a tile only past the pool).
    """
    if not fragments or not record:
        return 0
    return math.ceil(fragments / (binding // record))


def _sweep(rows: list[dict], batches: int | None) -> dict:
    """The cost of a batch: the least-squares slope of wall time against batches, the same
    frame drawn with the pool at its full size, a half and a quarter (wall times include the
    read-back's wait); and what the batches past 8 cost at that slope.
    """
    xs = [r["stats"]["batches"] for r in rows]
    ys = [r["wall_s"] for r in rows]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    var = sum((x - mx) ** 2 for x in xs)
    slope = (
        sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / var
        if var
        else None
    )
    extra = None if slope is None or batches is None else slope * max(0, batches - 8)
    return {
        "points": [
            {"pool_records": r["pool_records"], "batches": x, "wall_s": y}
            for r, x, y in zip(rows, xs, ys, strict=True)
        ],
        "seconds_per_batch": slope,
        "cost_of_batches_past_8_s": extra,
    }


def _timed(arm: dict, key: str) -> float | None:
    """The median of a stage's time over the arm's timed draws (the same draws as its frame
    time), never the reported first draw's.
    """
    return _median([t["stats"][key] for t in arm.get("timings", []) if "stats" in t])


def _drawer_frame_times(arm: dict) -> list[float]:
    times = [t["wall_s"] for t in arm.get("timings", []) if "wall_s" in t]
    if not times and "reported" in arm:
        times = [arm["reported"]["wall_s"]]
    return times


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", type=Path)
    parser.add_argument("json_out", type=Path)
    parser.add_argument("md_out", type=Path)
    parser.add_argument("--part", default="")
    parser.add_argument("--runner", default="")
    parser.add_argument("--seconds", type=float, default=0.0)
    args = parser.parse_args()
    root = args.cases
    device = (
        json.loads((root / "device.json").read_text())
        if (root / "device.json").exists()
        else {}
    )
    contract = (
        json.loads((root / "contract.json").read_text())
        if (root / "contract.json").exists()
        else []
    )
    cases = []
    for path in sorted(root.glob("*.json")):
        if path.name in ("device.json", "contract.json") or path.name.endswith(
            ".compare.json"
        ):
            continue
        record = json.loads(path.read_text())
        compared = root / f"{record['name']}.compare.json"
        record["compare"] = (
            json.loads(compared.read_text()) if compared.exists() else None
        )
        cases.append(record)

    rules: dict = {}
    # Rule 1: the device, and the subset's frame time on it.
    kit = [c for c in cases if c["group"] == "kit"]
    refused_kit = sorted(
        {
            c["source"]
            for c in kit
            if "refused" in c.get("core", {})
            or any("refused" in a for a in c.get("arms", {}).values())
        }
    )
    subset = [c for c in kit if c["source"] not in refused_kit]
    rule1 = {
        "device": device.get("device"),
        "pin": device.get("pin"),
        "pipelines_s": device.get("pipelines_s"),
    }
    for label, chosen in (
        ("kit at its own size", [c for c in subset if not c["name"].endswith("x270")]),
        ("kit at 480 x 270", [c for c in subset if c["name"].endswith("480x270")]),
        (
            "stress",
            [
                c
                for c in cases
                if c["group"] == "stress" and "exact" in c.get("arms", {})
            ],
        ),
    ):
        times = [
            _median(_drawer_frame_times(c["arms"]["exact"]))
            for c in chosen
            if "exact" in c.get("arms", {}) and "refused" not in c["arms"]["exact"]
        ]
        times = [t for t in times if t is not None]
        rule1[label] = {
            "frames": len(times),
            "median_s": _median(times),
            "max_s": max(times) if times else None,
            "includes_readback_wait": True,
        }
    rule1["subset"] = sorted({c["source"] for c in subset})
    rule1["outside_subset"] = {
        name: sorted(
            {
                (c.get("core", {}).get("refused") or "")
                + "".join(a.get("refused", "") for a in c.get("arms", {}).values())
                for c in kit
                if c["source"] == name
            }
            - {""}
        )
        for name in refused_kit
    }
    rules["1"] = rule1

    # Rule 2: findings, the pixels apart, the flagged pixels; the controls.
    rule2 = []
    stop = []
    for c in cases:
        found = c.get("compare") or {}
        for side in ("exact", "control"):
            if side not in found:
                continue
            f = found[side]
            row = {
                "case": c["name"],
                "side": side,
                "verdict": f["verdict"],
                "findings": [
                    {k: g[k] for k in ("code", "object", "box", "detail")}
                    for g in f["findings"]
                ],
                "presence_untested": f["counts"]["presence_untested"],
                "past_one": f["pixels"]["past_one"],
                "widest_gap_unflagged": f["pixels"]["widest_gap_unflagged"],
                "undecided": f["pixels"]["undecided"],
                "coverage": f["pixels"]["coverage"],
                "largest_flagged_group": f["pixels"]["largest_flagged_group"],
                "cluster_pixels": f["pixels"]["cluster_pixels"],
            }
            if side == "control":
                obj = str(c.get("control", {}).get("object"))
                codes = [(g["code"], g["object"]) for g in f["findings"]]
                row["control_object"] = obj
                row["control_as_stated"] = codes == [("gate.presence.missing", obj)]
            rule2.append(row)
            if (
                side == "exact"
                and c["group"] == "official"
                and f["pixels"]["flagged_group_past_cluster"]
            ):
                stop.append(
                    f"{c['name']}: undecided pixels in a group of {f['pixels']['largest_flagged_group']}"
                )
    rules["2"] = {"rows": rule2, "design_stop_by_flags": stop}

    # Rule 3: both arms.
    rule3 = {}
    for arm in ("exact", "approximate"):
        drawn = [
            c
            for c in cases
            if arm in c.get("arms", {}) and "refused" not in c["arms"][arm]
        ]
        rows = []
        for c in drawn:
            a = c["arms"][arm]
            stats = a["reported"]["stats"]
            f = (c.get("compare") or {}).get(arm)
            rows.append(
                {
                    "case": c["name"],
                    "record_bytes": stats["record_bytes"],
                    "pool_records": stats["pool_records"],
                    "fragments": stats["fragments"],
                    "batches": stats["batches"],
                    "frame_s": _median(_drawer_frame_times(a)),
                    "findings": None
                    if f is None
                    else [g["code"] for g in f["findings"]],
                    "cheap_flagged": None if f is None else f["cheap"]["flagged"],
                    "cheap_clusters": None
                    if f is None
                    else len(f["cheap"]["clusters"]),
                    "past_one": None if f is None else f["pixels"]["past_one"],
                }
            )
        rule3[arm] = {
            "rows": rows,
            "refused": [
                {"case": c["name"], "reason": c["arms"][arm]["refused"]}
                for c in cases
                if arm in c.get("arms", {}) and "refused" in c["arms"][arm]
            ],
        }
    rules["3"] = rule3

    # Rule 4, on the runner's CPU only.
    rule4 = []
    for c in cases:
        if c["group"] != "official" or "preparation_s" not in c.get("core", {}):
            continue
        core = c["core"]
        rule4.append(
            {
                "case": c["name"],
                "preparation_s": core["preparation_s"],
                "stages": core["stages"],
                "rasterize_s": core["rasterize_s"],
                "whole_s": core["whole_s"],
                "share": core["preparation_s"] / core["whole_s"]
                if core["whole_s"]
                else None,
                "export_s": core["export_s"],
                "threads": c["threads"],
            }
        )
    rules["4"] = {
        "label": "the GPU host's CPU, the tool pinned to two CPUs: rule 4's reading"
        if args.part == "card"
        else "the runner's CPU (a GitHub-hosted runner), not rule 4's reading, which is the L4 host's",
        "rows": rule4,
    }

    # Rule 5, per official stream.
    rule5 = {}
    for c in cases:
        if c["group"] != "official":
            continue
        stream = rule5.setdefault(c["source"], {"frames": []})
        row: dict = {"case": c["name"], "size": c["size"], "frame": c["frame"]}
        if "refused" in c.get("core", {}):
            row["refused"] = {"core": c["core"]["refused"]}
        exact = c.get("arms", {}).get("exact")
        if exact is None:
            pass
        elif "refused" in exact:
            row.setdefault("refused", {})["exact"] = exact["refused"]
        else:
            stats = exact["reported"]["stats"]
            record = _work_bytes(stats)
            row.update(
                {
                    "fragments": stats["fragments"],
                    "batches_at_128_mib": stats["batches"],
                    "discarded_batches": stats["discarded_batches"],
                    "split_tiles": stats["split_tiles"],
                    "pool_records": stats["pool_records"],
                    "work_record_bytes": record,
                    "batches_at_larger_bindings_computed": {
                        f"{b // MIB} MiB": _batches_at(stats["fragments"], record, b)
                        for b in BINDINGS
                    },
                    "binding_for_8_batches_computed_mib": math.ceil(
                        stats["fragments"] * record / 8 / MIB
                    ),
                    "binding_for_1_batch_computed_mib": math.ceil(
                        stats["fragments"] * record / MIB
                    ),
                    "counting_s": _timed(exact, "counting_s"),
                    "deepest": stats["deepest"],
                    "exact_relations": stats["exact_relations"],
                    "table_bytes": stats["table_bytes"],
                    "frame_s": _median(_drawer_frame_times(exact)),
                    "upload_s": _timed(exact, "upload_s"),
                    "draw_s": _timed(exact, "draw_s"),
                }
            )
        if "depth_probe" in c:
            row["depth_probe"] = {
                "depth": c["depth_probe"]["depth"],
                "probe_s": c["depth_probe"]["probe"]["median_s"],
                "reference_s": c["depth_probe"]["reference"]["median_s"],
            }
        sweep = [x for x in c.get("sweep", []) if "wall_s" in x]
        if len(sweep) >= 2:
            row["sweep"] = _sweep(sweep, row.get("batches_at_128_mib"))
        approx = c.get("arms", {}).get("approximate")
        if approx is not None and "refused" in approx:
            row.setdefault("refused", {})["approximate"] = approx["refused"]
        stream["frames"].append(row)
    for stream in rule5.values():
        drawn = [
            r
            for r in stream["frames"]
            if "fragments" in r and r["size"] == [1920, 1080]
        ]
        if drawn:
            densest = max(drawn, key=lambda r: r["fragments"])
            stream["densest_1080p"] = {
                "case": densest["case"],
                "sweep": densest.get("sweep"),
                "fragments": densest["fragments"],
                "batches_at_128_mib": densest["batches_at_128_mib"],
                "over_8_batches": densest["batches_at_128_mib"] > 8,
                "binding_avoiding_extra_batches_mib": densest[
                    "binding_for_8_batches_computed_mib"
                ],
                "binding_for_1_batch_mib": densest["binding_for_1_batch_computed_mib"],
            }
    rules["5"] = rule5

    # The loop bound's price (`--bound-cost`): each case's exact-arm frame (the median of its
    # timed draws, the read-back's wait included) against the ordinary tile's.
    bound_rows = {}
    for c in cases:
        if c["group"] != "bound":
            continue
        exact = c.get("arms", {}).get("exact", {})
        row: dict = {"case": c["name"]}
        if "refused" in c.get("core", {}):
            row["refused"] = c["core"]["refused"]
        elif "refused" in exact:
            row["refused"] = exact["refused"]
        elif "reported" in exact:
            stats = exact["reported"]["stats"]
            times = _drawer_frame_times(exact)
            found = (c.get("compare") or {}).get("exact") or {}
            row.update(
                {
                    "frame_s": _median(times),
                    "frames_s": times,
                    "draw_s": _timed(exact, "draw_s"),
                    "counting_s": _timed(exact, "counting_s"),
                    "reported_frame_s": _median(
                        [
                            t["wall_s"]
                            for t in exact.get("reported_timings", [])
                            if "wall_s" in t
                        ]
                    ),
                    "deep_pixel": exact.get("deep_pixel"),
                    "fragments": stats["fragments"],
                    "deepest": stats["deepest"],
                    "batches": stats["batches"],
                    "exact_relations": stats["exact_relations"],
                    "verdict": found.get("verdict"),
                    "past_one": (found.get("pixels") or {}).get("past_one"),
                }
            )
        bound_rows[c["source"]] = row
    if bound_rows:
        base = bound_rows.get("tile-ordinary", {}).get("frame_s")
        for row in bound_rows.values():
            if base and row.get("frame_s") is not None:
                row["to_ordinary"] = row["frame_s"] / base
        rules["bound"] = {"loop_bound": device.get("loop_bound"), "rows": bound_rows}

    out = {
        "part": args.part,
        "runner": args.runner,
        "seconds": args.seconds,
        "device": device,
        "contract": contract,
        "rules": rules,
        "cases": [
            {k: v for k, v in c.items() if k != "compare"}
            | {"compare": _brief(c.get("compare"))}
            for c in cases
        ],
    }
    args.json_out.write_text(json.dumps(out, indent=1))
    args.md_out.write_text(_markdown(out))
    return 0


def _brief(found: dict | None) -> dict | None:
    """A case's comparison without its listed pixels past the first few."""
    if found is None:
        return None
    brief = dict(found)
    for side in ("exact", "approximate", "control"):
        if side in brief:
            f = dict(brief[side])
            pixels = dict(f["pixels"])
            pixels["past_one_listed"] = pixels["past_one_listed"][:20]
            f["pixels"] = pixels
            brief[side] = f
    return brief


def _ranks(rank: dict | None) -> str:
    if not rank:
        return "-"
    if "refused" in rank:
        return f"refused: {rank['refused']}"
    keys = ("calls", "one_order", "picks", "scans", "fallbacks", "cycle_exits")
    return ", ".join(str(rank.get(k)) for k in keys)


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _markdown(out: dict) -> str:
    r = out["rules"]
    lines = [
        f"# The drawer's measurement on the CI runner ({out['part']})",
        "",
        f"Runner: {out['runner']}; {out['seconds']:.0f} s in all. Every drawer time is a wall "
        "time that includes the read-back's wait.",
        "",
        "## Rule 1: the runner",
        "",
        f"- pin: {out['device'].get('pin')}",
        f"- pipelines made in {_fmt(out['device'].get('pipelines_s'), 1)} s",
    ]
    for label in ("kit at its own size", "kit at 480 x 270", "stress"):
        x = r["1"].get(label, {})
        lines.append(
            f"- {label}: {x.get('frames')} frames, median {_fmt(x.get('median_s'))} s,"
            f" max {_fmt(x.get('max_s'))} s"
        )
    lines.append(f"- subset: {', '.join(r['1']['subset']) or '-'}")
    for name, why in r["1"]["outside_subset"].items():
        lines.append(f"- outside the subset: {name}: {'; '.join(why)}")
    lines += [
        "",
        "## Rule 2: the order",
        "",
        "| case | side | verdict | findings | untested | past one | widest | flagged | largest group |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in r["2"]["rows"]:
        codes = (
            ", ".join(
                f"{f['code']} {f['object'] or ''}".strip() for f in row["findings"]
            )
            or "-"
        )
        if row["side"] == "control":
            codes += f" (control {row['control_object']}: {'as stated' if row['control_as_stated'] else 'NOT as stated'})"
        lines.append(
            f"| {row['case']} | {row['side']} | {row['verdict']} | {codes} | {row['presence_untested']}"
            f" | {row['past_one']} | {row['widest_gap_unflagged']} | {row['undecided'] + row['coverage']}"
            f" | {row['largest_flagged_group']} |"
        )
    lines += [
        "",
        f"Design stop by undecided groups: {r['2']['design_stop_by_flags'] or 'none'}",
        "",
    ]
    lines += ["## Rule 3: the two arms", ""]
    for arm, x in r["3"].items():
        rows = x["rows"]
        if not rows:
            continue
        findings = sum(1 for row in rows if row["findings"])
        lines.append(
            f"- {arm}: record {rows[0]['record_bytes']} B, pool {rows[0]['pool_records']} records;"
            f" {len(rows)} frames, median frame {_fmt(_median([row['frame_s'] for row in rows if row['frame_s'] is not None]))} s;"
            f" {findings} frames with findings; {sum(1 for row in rows if row['cheap_flagged'])} cheap-pass flags;"
            f" refused {len(x['refused'])}"
        )
    lines += [
        "",
        f"## Rule 4 ({r['4']['label']})",
        "",
        "| case | preparation s | rasterize s | whole s | share |",
        "|---|---|---|---|---|",
    ]
    for row in r["4"]["rows"]:
        lines.append(
            f"| {row['case']} | {_fmt(row['preparation_s'])} | {_fmt(row['rasterize_s'])} | {_fmt(row['whole_s'])} | {_fmt(row['share'], 2)} |"
        )
    lines += ["", "## Rule 5: memory and progress", ""]
    for name, x in r["5"].items():
        lines.append(f"### {name}")
        lines.append("")
        lines.append(
            "| case | fragments | batches @128 MiB | count pass s (its wait included) | deepest | exact relations | frame s"
            " | synthetic depth probe s | reference draw s | refused |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|")
        for row in x["frames"]:
            lines.append(
                f"| {row['case']} | {_fmt(row.get('fragments'))} | {_fmt(row.get('batches_at_128_mib'))}"
                f" | {_fmt(row.get('counting_s'))} | {_fmt(row.get('deepest'))} | {_fmt(row.get('exact_relations'))}"
                f" | {_fmt(row.get('frame_s'))} | {_fmt(row.get('depth_probe', {}).get('probe_s'))}"
                f" | {_fmt(row.get('depth_probe', {}).get('reference_s'))} | {row.get('refused', '-')} |"
            )
        if "densest_1080p" in x:
            d = x["densest_1080p"]
            lines.append("")
            lines.append(
                f"Densest 1080p frame: {d['case']}, {d['fragments']} fragments, {d['batches_at_128_mib']} batches"
                f" at 128 MiB; 8 or fewer batches need at least {d['binding_avoiding_extra_batches_mib']} MiB,"
                f" one at least {d['binding_for_1_batch_mib']} MiB (lower bounds computed from the counts,"
                f" tile packing ignored; not requested)."
            )
            if d.get("sweep"):
                lines.append(
                    f"A batch costs {_fmt(d['sweep']['seconds_per_batch'])} s (pool swept to a half and a"
                    f" quarter); the batches past 8 cost {_fmt(d['sweep']['cost_of_batches_past_8_s'])} s a frame."
                )
        lines.append("")
    if "bound" in r:
        lines += [
            f"## The loop bound's price (N = {r['bound']['loop_bound']}, one 64 x 64 tile)",
            "",
            "Every column is the median of the same timed draws (the frame alone; the reported"
            " draw, which also places the leaves, timed apart).",
            "",
            "| case | frame s | x ordinary | reported draw s | draw s | count pass s (its wait included)"
            " | fragments | deepest | exact relations | deep pixel: resolve, crossing"
            " | its ranks (traced, untimed): calls, one order, picks, pairs scanned, cycle picks, cycle exits"
            " | verdict | past one | refused |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for name, row in r["bound"]["rows"].items():
            deep = row.get("deep_pixel") or {}
            lines.append(
                f"| {name} | {_fmt(row.get('frame_s'))} | {_fmt(row.get('to_ordinary'), 2)}"
                f" | {_fmt(row.get('reported_frame_s'))} | {_fmt(row.get('draw_s'))} | {_fmt(row.get('counting_s'))}"
                f" | {_fmt(row.get('fragments'))} | {_fmt(row.get('deepest'))} | {_fmt(row.get('exact_relations'))}"
                f" | {_fmt(deep.get('resolve'))}, {_fmt(deep.get('crossing'))} | {_ranks(deep.get('rank'))}"
                f" | {_fmt(row.get('verdict'))}"
                f" | {_fmt(row.get('past_one'))} | {row.get('refused', '-')} |"
            )
        lines.append("")
    if out["contract"]:
        lines += ["## The official streams against the fixture contract", ""]
        for c in out["contract"]:
            for check in c["checks"]:
                lines.append(
                    f"- {c['stream']}: {'PASS' if check['ok'] else 'FAIL'} {check['check']} ({check['found']})"
                )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())
