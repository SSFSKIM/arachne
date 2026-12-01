"""The drawer's measurement, summed up: ``measure.json`` and ``measure.md`` from the cases
``gpu/examples/drawer_measure.rs`` wrote and ``gpu/ci/measure_compare.py`` compared.

    python gpu/ci/measure_summary.py <cases dir> <measure.json> <measure.md> [--part <name>]
        [--runner <text>] [--seconds <n>]

It reads only what the run's ``manifest.json`` names: every case and arm the run was to draw is
accounted for as compared, refused, failed or not run, and a record of another run is ignored.
It exits 1, after writing both files, when the harness failed anywhere: a case that failed or
was not run, a comparison missing or not this run's, ``presence_untested`` above 0, or a stress
that did not exercise what it stands for. Predicted findings (the negative controls', the
approximate arm's) are reported apart and are no failure.

Times: every drawer time is a wall time that includes the read-back's wait (the drawer's
read-backs block). ``counting`` is the per-tile count's pass and its read-back, the wait included;
the extra lap splits it into its setup, its pass and its read-back alone. The case's first draw
(``reported``) is apart from its warm laps. The core's times are the CPU's the run is on: on the
CI runner, the preparation is not rule 4's reading, which is the L4 host's.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

MIB = 1 << 20
#: The count of batches past which rule 5 makes the larger binding the default request.
BATCH_TRIGGER = 8


def _median(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def _load(path: Path) -> dict | list | None:
    return json.loads(path.read_text()) if path.exists() else None


def _sweep(rows: list[dict], batches: int | None) -> dict:
    """The cost of a batch: the least-squares slope of wall time against batches, the same
    frame drawn with the pool at its full size, a half and a quarter; and what the batches past
    the trigger would cost at that slope.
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
    extra = (
        None
        if slope is None or batches is None
        else slope * max(0, batches - BATCH_TRIGGER)
    )
    return {
        "points": [
            {"pool_records": r["pool_records"], "batches": x, "wall_s": y}
            for r, x, y in zip(rows, xs, ys, strict=True)
        ],
        "seconds_per_batch": slope,
        "cost_of_batches_past_8_s": extra,
        "timing": "wall time of a whole draw, read-back waits included",
    }


def _warm_times(arm: dict) -> list[float]:
    return [t["wall_s"] for t in arm.get("timings", []) if "wall_s" in t]


def _largest_binding(device: dict) -> int | None:
    if device.get("largest_binding"):
        return int(device["largest_binding"])
    found = re.search(
        r"adapter limits: .*?max_storage_buffer_binding_size: (\d+)",
        device.get("device") or "",
    )
    return int(found.group(1)) if found else None


def _status(
    record: dict | None, compared: dict | None, manifest: dict, want: dict
) -> dict[str, tuple[str, str | None]]:
    """Each side of one expected case: compared, refused, failed (with why) or not run."""
    arms = manifest.get("arms", [])
    sides: dict[str, tuple[str, str | None]] = {}
    every = [*arms, *(["control"] if want.get("control") else [])]
    if record is None:
        return dict.fromkeys(every, ("not run", "no record of this run"))
    if "error" in record:
        return dict.fromkeys(every, ("failed", record["error"]))
    for arm in arms:
        drawn = record.get("arms", {}).get(arm)
        core = record.get("core", {})
        if drawn is None:
            sides[arm] = (
                ("refused", core["refused"])
                if "refused" in core
                else ("failed", core.get("error") or "the arm has no record")
            )
        elif "error" in drawn:
            sides[arm] = ("failed", drawn["error"])
        elif "refused" in drawn:
            sides[arm] = ("refused", drawn["refused"])
        elif not manifest.get("compare"):
            sides[arm] = ("drawn", "no comparison asked")
        elif compared is None or arm not in compared:
            sides[arm] = (
                "failed",
                f"no comparison of this run (exit {record.get('compare_exit')})",
            )
        else:
            sides[arm] = ("compared", None)
    if want.get("control"):
        control = record.get("control") or {}
        if "error" in control:
            sides["control"] = ("failed", control["error"])
        elif "refused" in control:
            sides["control"] = ("refused", control["refused"])
        elif "stats" not in control:
            sides["control"] = ("failed", "the control has no record")
        elif compared is None or "control" not in compared:
            sides["control"] = ("failed", "no comparison of the control")
        else:
            sides["control"] = ("compared", None)
    return sides


def _required(c: dict, manifest: dict) -> list[str]:
    """What a drawn case had to measure and did not: a timed lap or the split lap that failed
    (the frame drew once), the sweep, the conservative reading or the depth probe where asked,
    the witness's trace, a bound case's timed reported laps and its deep pixel's counted ranks; a
    typed refusal of the workload is none of these.
    """
    out = []
    name = c["name"]
    for arm, a in c.get("arms", {}).items():
        if "reported" not in a:
            continue
        out.extend(
            f"{name} {arm}: a timed lap failed: {t['error']}"
            for t in a.get("timings", [])
            if "error" in t
        )
        if arm == "exact":
            lap = a.get("split_lap") or {}
            if "stats" not in lap:
                out.append(
                    f"{name} exact: the split lap failed: {lap.get('error', 'no record')}"
                )
            if "error" in (a.get("cycle_witness") or {}):
                out.append(
                    f"{name}: the witness's trace failed: {a['cycle_witness']['error']}"
                )
        if c["group"] == "bound":
            out.extend(
                f"{name} {arm}: a timed reported lap failed: {t['error']}"
                for t in a.get("reported_timings", [])
                if "error" in t
            )
            deep = a.get("deep_pixel")
            rank = (deep or {}).get("rank")
            if deep is None:
                out.append(f"{name} {arm}: no deep pixel")
            elif rank is None:
                out.append(f"{name} {arm}: the deep pixel's ranks were not counted")
            elif "error" in rank:
                out.append(
                    f"{name} {arm}: the deep pixel's trace failed: {rank['error']}"
                )
    exact_drawn = "reported" in (c.get("arms", {}).get("exact") or {})
    sweep = c.get("sweep")
    if (
        manifest.get("sweep")
        and exact_drawn
        and c["group"] == "official"
        and c["size"] == [1920, 1080]
    ):
        if not sweep:
            out.append(f"{name}: the sweep did not run")
        out.extend(
            f"{name}: the sweep at {row['pool_records']} failed: {row['error']}"
            for row in sweep or []
            if "error" in row
        )
    if manifest.get("depth_probe") and exact_drawn and c["group"] == "official":
        probe = c.get("depth_probe")
        if probe is None:
            out.append(f"{name}: the depth probe did not run")
        elif "error" in probe:
            out.append(f"{name}: the depth probe failed: {probe['error']}")
    triangles = (c.get("core", {}).get("rows") or {}).get("triangles", 0)
    if manifest.get("conservative") and triangles:
        cons = c.get("conservative")
        if cons is None:
            out.append(f"{name}: the conservative reading did not run")
        elif "error" in cons:
            out.append(f"{name}: the conservative bench device failed: {cons['error']}")
        elif (
            "unavailable" not in cons
            and cons["boxes"]["fragments"] != cons["box_pixels"]
        ):
            out.append(
                f"{name}: the drawn boxes ({cons['boxes']['fragments']}) do not reconcile with"
                f" the boxes' pixel sum ({cons['box_pixels']})"
            )
    return out


def _frame_times(chosen: list[dict]) -> dict:
    times = []
    not_drawn = []
    for c in chosen:
        exact = c.get("arms", {}).get("exact")
        if exact is None or "reported" not in exact:
            not_drawn.append(c["name"])
            continue
        t = _median(_warm_times(exact))
        if t is not None:
            times.append(t)
    return {
        "frames": len(times),
        "median_s": _median(times),
        "max_s": max(times) if times else None,
        "not_drawn": not_drawn,
        "timing": "exact arm; per frame the median of its warm laps (draw_data), read-back "
        "waits included; the median over frames",
    }


def _timed(arm: dict, key: str) -> float | None:
    """The median of a stage's time over the arm's timed draws (the same draws as its frame
    time), never the reported first draw's.
    """
    return _median([t["stats"][key] for t in arm.get("timings", []) if "stats" in t])


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", type=Path)
    parser.add_argument("json_out", type=Path)
    parser.add_argument("md_out", type=Path)
    parser.add_argument("--part", default="")
    parser.add_argument("--runner", default="")
    parser.add_argument("--seconds", type=float, default=0.0)
    parser.add_argument("--cpu-model", default=None)
    parser.add_argument("--cpu-count", type=int, default=None)
    args = parser.parse_args()
    out = summarise(args.cases, args.part, args.runner, args.seconds)
    out["runner_cpu"] = {"model": args.cpu_model, "count": args.cpu_count}
    args.json_out.write_text(json.dumps(out, indent=1) + "\n")
    args.md_out.write_text(_markdown(out))
    return 1 if out["harness"]["failures"] else 0


def summarise(root: Path, part: str, runner: str, seconds: float) -> dict:
    device = _load(root / "device.json") or {}
    manifest = _load(root / "manifest.json")
    contract = _load(root / "contract.json") or []
    failures: list[str] = []
    if manifest is None:
        manifest = {"run": None, "arms": [], "compare": False, "cases": []}
        failures.append("no manifest.json: the run declared nothing it was to draw")
    run = manifest["run"]
    names = [c["name"] for c in manifest["cases"]]
    if not names:
        failures.append("the manifest names no case: the run measured nothing")
    failures.extend(
        f"--only {p} matches no case of this run"
        for p in manifest.get("only", [])
        if not any(n.startswith(p) for n in names)
    )
    if device.get("run") != run:
        failures.append("device.json is not this run's")

    cases: list[dict] = []
    statuses: dict[str, dict[str, tuple[str, str | None]]] = {}
    for want in manifest["cases"]:
        name = want["name"]
        record = _load(root / f"{name}.json")
        if record is not None and record.get("run") != run:
            record = None
        compared = _load(root / f"{name}.compare.json")
        if compared is not None and compared.get("run") != run:
            compared = None
        sides = _status(record, compared, manifest, want)
        statuses[name] = sides
        failures.extend(
            f"{name} {side}: {state}: {why}"
            for side, (state, why) in sides.items()
            if state in ("failed", "not run")
        )
        if record is not None and "error" not in record:
            record["compare"] = compared
            cases.append(record)
    ignored = sorted(
        p.name
        for p in root.glob("*.json")
        if p.name not in ("device.json", "manifest.json", "contract.json")
        and not p.name.endswith(".compare.json")
        and p.stem not in statuses
    )

    for c in cases:
        found = c.get("compare") or {}
        failures.extend(
            f"{c['name']} {side}: presence untested "
            f"{found[side]['counts']['presence_untested']}"
            for side in ("exact", "approximate", "control")
            if side in found and found[side]["counts"]["presence_untested"]
        )
        failures.extend(_required(c, manifest))
        exact = c.get("arms", {}).get("exact") or {}
        if (
            c["name"] == "stress-cycle-of-three-from-above"
            and "reported" in exact
            and not (exact.get("cycle_witness") or {}).get("exercised")
        ):
            failures.append(
                f"{c['name']}: no counterexample to a global sort (no three objects each"
                " decided over the next across the frame's pixels)"
            )
        # Rule 5's stress: the pixel ends in the bounded refusal, the tile splits and draws.
        if c["name"] == "stress-pixel-of-2000" and "one pixel's resolve holds" not in (
            exact.get("refused") or ""
        ):
            failures.append(f"{c['name']}: not refused at the resolve's bound")
        if c["name"] == "stress-tile-of-100-deep" and not (
            "reported" in exact and exact["reported"]["stats"]["split_tiles"] > 0
        ):
            failures.append(f"{c['name']}: no tile split and drawn")

    rules: dict = {}
    # Rule 1: the device, and the declared subset's frame time on it.
    kit = [c for c in cases if c["group"] == "kit"]
    fixtures = sorted({c["source"] for c in kit})
    reasons = {
        f: sorted(
            {
                why
                for c in kit
                if c["source"] == f
                for why in c.get("declared", {}).get("outside", [])
            }
        )
        for f in fixtures
    }
    subset = [f for f in fixtures if not reasons[f]]
    outside = {f: why for f, why in reasons.items() if why}
    own = [c for c in kit if not c["name"].endswith("x270")]
    at480 = [c for c in kit if c["name"].endswith("480x270")]
    rules["1"] = {
        "device": device.get("device"),
        "pin": device.get("pin"),
        "pin_admitted": device.get("pin_admitted"),
        "built_at": device.get("built_at"),
        "affinity": device.get("affinity"),
        "pipelines_s": device.get("pipelines_s"),
        "subset": subset,
        "outside_subset": outside,
        "subset_rule": "every frame's prepared frame holds only triangles and path layers of "
        "one colour (no point blocks, no gradient or lit layers)",
        "subset at its own size (rule 1's reading)": _frame_times(
            [c for c in own if c["source"] in subset]
        ),
        "subset at 480 x 270": _frame_times(
            [c for c in at480 if c["source"] in subset]
        ),
        "every kit fixture drawn, at its own size (not rule 1's reading)": _frame_times(
            own
        ),
        "every kit fixture drawn, at 480 x 270 (not rule 1's reading)": _frame_times(
            at480
        ),
        "stress": _frame_times([c for c in cases if c["group"] == "stress"]),
    }

    # Rule 2: the exact arm and the controls; what lies outside the subset is not counted.
    def counted(c: dict) -> bool:
        return c["group"] != "kit" or c["source"] in subset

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
                "group": c["group"],
                "side": side,
                "counted": counted(c),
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
                "lists": f["pixels"].get("lists"),
            }
            if side == "control":
                obj = str(c.get("control", {}).get("object"))
                codes = [(g["code"], g["object"]) for g in f["findings"]]
                row["control_object"] = obj
                row["control_as_stated"] = codes == [("gate.presence.missing", obj)]
                row["control_caught"] = ("gate.presence.missing", obj) in codes
                row["predicted"] = True
            elif counted(c) and f["findings"]:
                stop.append(
                    f"{c['name']}: exact-arm findings "
                    f"{sorted({g['code'] for g in f['findings']})} (a stop if of method)"
                )
            if (
                side == "exact"
                and c["group"] == "official"
                and f["pixels"]["flagged_group_past_cluster"]
            ):
                stop.append(
                    f"{c['name']}: undecided pixels in a group of "
                    f"{f['pixels']['largest_flagged_group']}"
                )
            rule2.append(row)
    unavailable = []
    for name, sides in statuses.items():
        if "exact" not in sides or sides["exact"][0] == "compared":
            continue
        if name.startswith("kit-") and not any(
            name.startswith(f"kit-{f}-") for f in subset
        ):
            continue
        state, why = sides["exact"]
        unavailable.append(f"{name}: {state}" + (f" ({why})" if why else ""))
    if stop:
        reading = "stop candidates: " + "; ".join(stop)
    elif unavailable:
        reading = f"no stop on compared frames; {len(unavailable)} unavailable"
    else:
        reading = "no stop: every expected frame compared"
    rules["2"] = {
        "rows": rule2,
        "stop_candidates": stop,
        "unavailable": unavailable,
        "stop_reading": reading,
    }

    # Rule 3: both arms (the approximate arm's findings are predicted: it prices the exact one).
    rule3 = {}
    for arm in ("exact", "approximate"):
        rows = []
        for c in cases:
            a = c.get("arms", {}).get(arm)
            if a is None or "reported" not in a:
                continue
            stats = a["reported"]["stats"]
            f = (c.get("compare") or {}).get(arm)
            rows.append(
                {
                    "case": c["name"],
                    "counted": counted(c),
                    "record_bytes": stats["record_bytes"],
                    "pool_records": stats["pool_records"],
                    "fragments": stats["fragments"],
                    "batches": stats["batches"],
                    "frame_s": _median(_warm_times(a)),
                    "findings": None
                    if f is None
                    else [g["code"] for g in f["findings"]],
                    "cheap_flagged": None if f is None else f["cheap"]["flagged"],
                    "cheap_clusters": None
                    if f is None
                    else len(f["cheap"]["clusters"]),
                    "past_one": None if f is None else f["pixels"]["past_one"],
                    "lists": None if f is None else f["pixels"].get("lists"),
                }
            )
        rule3[arm] = {
            "rows": rows,
            "refused": [
                {"case": c["name"], "reason": c["arms"][arm]["refused"]}
                for c in cases
                if arm in c.get("arms", {}) and "refused" in c["arms"][arm]
            ],
            "findings_predicted": arm == "approximate",
        }
    rules["3"] = rule3

    # Rule 4: the core's preparation share.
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
        "label": f"the GPU host's CPU, the tool on CPUs {device.get('affinity')}: rule 4's reading"
        if part == "card"
        else "the runner's CPU (a GitHub-hosted runner), not rule 4's reading, which is the "
        "L4 host's",
        "rows": rule4,
    }

    # Rule 5, per official stream.
    largest = _largest_binding(device)
    streams: dict = {}
    for c in cases:
        if c["group"] != "official":
            continue
        stream = streams.setdefault(c["source"], {"frames": []})
        stream["frames"].append(_rule5_row(c))
    sampled = [
        r for s in streams.values() for r in s["frames"] if r["size"] == [1920, 1080]
    ]
    drawn = [r for r in sampled if "fragments" in r]
    over = [r["case"] for r in drawn if r["batches_at_default"] > BATCH_TRIGGER]
    trigger: dict = {
        "frames_sampled_1080p": len(sampled),
        "frames_drawn_1080p": len(drawn),
        "not_drawn_1080p": [r["case"] for r in sampled if "fragments" not in r],
        "over_8_batches": over,
        "fired": bool(over),
    }
    if drawn:
        densest = max(drawn, key=lambda r: r["fragments"])
        within = sorted(
            int(k.split()[0])
            for k, v in densest["batches_packed_at"].items()
            if v is not None and v <= BATCH_TRIGGER
        )
        trigger["densest"] = {
            "case": densest["case"],
            "fragments": densest["fragments"],
            "batches_at_default": densest["batches_at_default"],
            "batches_packed_at": densest["batches_packed_at"],
            "smallest_probed_binding_within_8_mib": within[0] if within else None,
            "sweep": densest.get("sweep"),
        }
    trigger["reading"] = (
        f"the 8-batch trigger fires on {', '.join(over)}"
        if over
        else "no drawn 1080p frame needs more than 8 batches at the default binding, so the "
        "default stays and no largest-binding draw is needed (the dispatcher kept the default)"
    )
    rules["5"] = {
        "largest_binding_mib": None if largest is None else largest / MIB,
        "streams": streams,
        "trigger": trigger,
    }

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
            times = _warm_times(exact)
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

    return {
        "part": part,
        "runner": runner,
        "seconds": seconds,
        "run": run,
        "device": device,
        "contract": contract,
        "harness": {
            "failures": failures,
            "ignored_files_of_no_case": ignored,
            "statuses": {
                name: {k: {"state": s, "why": w} for k, (s, w) in sides.items()}
                for name, sides in statuses.items()
            },
        },
        "rules": rules,
        "cases": cases,
    }


def _rule5_row(c: dict) -> dict:
    row: dict = {"case": c["name"], "size": c["size"], "frame": c["frame"]}
    if "refused" in c.get("core", {}):
        row["refused"] = {"core": c["core"]["refused"]}
    exact = c.get("arms", {}).get("exact")
    if exact is not None and "reported" not in exact:
        row.setdefault("refused", {})["exact"] = exact.get("refused") or exact.get(
            "error"
        )
    elif exact is not None:
        stats = exact["reported"]["stats"]
        lap = (exact.get("split_lap") or {}).get("stats") or {}
        row.update(
            {
                "fragments": stats["fragments"],
                "batches_at_default": stats["batches"],
                "discarded_batches": stats["discarded_batches"],
                "split_tiles": stats["split_tiles"],
                "pool_records": stats["pool_records"],
                "batches_packed_at": {
                    f"{b['binding_mib']} MiB": b["batches"]
                    for b in lap.get("binding_batches", [])
                },
                "count_first_draw_s": stats["counting_s"],
                "count_warm_s": _median(
                    [
                        t["stats"]["counting_s"]
                        for t in exact.get("timings", [])
                        if "stats" in t
                    ]
                ),
                "count_setup_s": lap.get("count_setup_s"),
                "count_pass_s": lap.get("count_pass_s"),
                "count_readback_s": lap.get("count_readback_s"),
                "deepest": stats["deepest"],
                "exact_relations": stats["exact_relations"],
                "table_bytes": stats["table_bytes"],
                "first_draw_s": exact["reported"]["wall_s"],
                "frame_s": _median(_warm_times(exact)),
            }
        )
    sweep = [x for x in c.get("sweep", []) if "wall_s" in x]
    if len(sweep) >= 2:
        row["sweep"] = _sweep(sweep, row.get("batches_at_default"))
    approx = c.get("arms", {}).get("approximate")
    if approx is not None and "refused" in approx:
        row.setdefault("refused", {})["approximate"] = approx["refused"]
    if "conservative" in c:
        row["conservative"] = c["conservative"]
    probe = c.get("depth_probe")
    if probe is not None and "error" not in probe:
        row["depth_probe"] = {
            "depth": probe["depth"],
            "probe_s": probe["probe"]["median_s"],
            "reference_s": probe["reference"]["median_s"],
        }
    return row


def _ranks(rank: dict | None) -> str:
    if not rank:
        return "-"
    if "refused" in rank:
        return f"refused: {rank['refused']}"
    if "error" in rank:
        return f"error: {rank['error']}"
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
    h = out["harness"]
    tally: dict[str, int] = {}
    for sides in h["statuses"].values():
        for x in sides.values():
            tally[x["state"]] = tally.get(x["state"], 0) + 1
    lines = [
        f"# The drawer's measurement ({out['part']})",
        "",
        f"Runner: {out['runner']}; CPU {out.get('runner_cpu', {}).get('model')}"
        f" x {out.get('runner_cpu', {}).get('count')}; {out['seconds']:.0f} s in all;"
        f" run {out['run']}. Every "
        "drawer time is a wall time that includes the read-back's wait; a case's first draw is "
        "apart from its warm laps.",
        "",
        "## The harness",
        "",
        "- expected sides: "
        + (", ".join(f"{k} {v}" for k, v in sorted(tally.items())) or "-"),
        f"- harness failures: {len(h['failures'])}",
    ]
    lines += [f"  - {f}" for f in h["failures"]]
    if h["ignored_files_of_no_case"]:
        lines.append(
            f"- ignored, no case of this run: {len(h['ignored_files_of_no_case'])} files"
        )
    r1 = r["1"]
    lines += [
        "",
        "## Rule 1: the runner",
        "",
        f"- pin: {r1['pin']} (admitted by the start check: {r1['pin_admitted']})",
        f"- built at {r1['built_at']}; CPUs {r1['affinity']}",
        f"- pipelines made in {_fmt(r1['pipelines_s'], 1)} s",
        f"- subset ({r1['subset_rule']}): {', '.join(r1['subset']) or '-'}",
    ]
    lines += [
        f"- outside the subset, not counted: {name}: {'; '.join(why)}"
        for name, why in r1["outside_subset"].items()
    ]
    for label in (
        "subset at its own size (rule 1's reading)",
        "subset at 480 x 270",
        "every kit fixture drawn, at its own size (not rule 1's reading)",
        "every kit fixture drawn, at 480 x 270 (not rule 1's reading)",
        "stress",
    ):
        x = r1[label]
        lines.append(
            f"- {label}: {x['frames']} frames, median {_fmt(x['median_s'])} s,"
            f" max {_fmt(x['max_s'])} s; not drawn {len(x['not_drawn'])}"
        )
    lines += ["", "## Rule 2: the order", "", f"**{r['2']['stop_reading']}**", ""]
    lines += [f"- unavailable: {u}" for u in r["2"]["unavailable"]]
    for c in out["cases"]:
        w = (c.get("arms", {}).get("exact") or {}).get("cycle_witness")
        if not w:
            continue
        edges = "; ".join(
            f"{e['front']} over {e['behind']} at {e['at']}"
            for e in w.get("decided", [])
        )
        found = (
            "a counterexample to a global sort (three objects each over the next, at three"
            " pixels)"
            if w.get("exercised")
            else "no counterexample to a global sort"
        )
        lines.append(
            f"- cycle stress, {c['name']}: {found} ({w.get('cycle') or '-'}); pairs decided:"
            f" {edges or '-'}; a pixel whose own pairs cycle: {w.get('pixel_cycle') or 'none'}"
            " (a cyclic resolve in one pixel is not proved here: pending, task 5's deep"
            " non-transitive probe)"
        )
    lines += [
        "",
        "| case | side | counted | verdict | findings | untested | past one | widest "
        "| flagged | largest group | lists kept |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in r["2"]["rows"]:
        codes = (
            ", ".join(
                f"{f['code']} {f['object'] or ''}".strip() for f in row["findings"]
            )
            or "-"
        )
        if row["side"] == "control":
            state = (
                "as stated"
                if row["control_as_stated"]
                else "caught, not as stated"
                if row["control_caught"]
                else "NOT caught"
            )
            codes += f" (predicted; control {row['control_object']}: {state})"
        lists = row["lists"]
        kept = (
            "-"
            if not lists
            else f"{lists['file']} ({lists['past_one']} + {lists['flagged']})"
        )
        lines.append(
            f"| {row['case']} | {row['side']} | {'yes' if row['counted'] else 'no'}"
            f" | {row['verdict']} | {codes} | {row['presence_untested']} | {row['past_one']}"
            f" | {row['widest_gap_unflagged']} | {row['undecided'] + row['coverage']}"
            f" | {row['largest_flagged_group']} | {kept} |"
        )
    lines += ["", "## Rule 3: the two arms", ""]
    for arm, x in r["3"].items():
        rows = [row for row in x["rows"] if row["counted"]]
        if not rows:
            continue
        findings = sum(1 for row in rows if row["findings"])
        predicted = " (predicted)" if x["findings_predicted"] else ""
        lines.append(
            f"- {arm}: record {rows[0]['record_bytes']} B, pool {rows[0]['pool_records']}"
            f" records; {len(rows)} frames, median frame"
            f" {_fmt(_median([row['frame_s'] for row in rows]))} s; {findings} frames with"
            f" findings{predicted}; {sum(1 for row in rows if row['cheap_flagged'])} cheap-pass"
            f" flags; refused {len(x['refused'])}"
        )
    lines += [
        "",
        f"## Rule 4 ({r['4']['label']})",
        "",
        "| case | preparation s | rasterize s | whole s | share |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {row['case']} | {_fmt(row['preparation_s'])} | {_fmt(row['rasterize_s'])}"
        f" | {_fmt(row['whole_s'])} | {_fmt(row['share'], 2)} |"
        for row in r["4"]["rows"]
    ]
    lines += _rule5_markdown(r["5"])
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
        lines += [
            "## The official streams against the fixture contract",
            "",
            "Checked on the decoded stream: decoded counts, view invariance, placement updates,"
            " index bounds; geometry identity (arrow prototypes, sphere connectivity) is not"
            " verified. The stored counts are compared "
            "with it, not trusted.",
            "",
        ]
        lines += [
            f"- {c['stream']}:"
            f" {'PASS' if check['ok'] is True else 'FAIL' if check['ok'] is False else 'UNVERIFIED'}"
            f" {check['check']}"
            f" ({check['found']})"
            for c in out["contract"]
            for check in c["checks"]
        ]
    return "\n".join(lines) + "\n"


def _rule5_markdown(r5: dict) -> list[str]:
    lines = [
        "",
        "## Rule 5: memory and progress",
        "",
        f"The adapter's largest storage binding: {_fmt(r5['largest_binding_mib'], 0)} MiB."
        " Batches at other bindings are packed from the frame's own counts as the drawer packs"
        " them (whole tiles, a tile past the pool split per pixel), not drawn. Count times: the"
        " case's first draw; its warm laps' median; and one extra lap's setup, pass and"
        " read-back, each waited for alone.",
        "",
    ]
    for name, x in r5["streams"].items():
        lines += [
            f"### {name}",
            "",
            "| case | fragments | batches | packed at | count first / warm s "
            "| setup / pass / read-back s | deepest | exact relations | frame s "
            "| synthetic depth probe s | reference draw s | refused |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        for row in x["frames"]:
            probe = row.get("depth_probe") or {}
            packed = ", ".join(
                f"{k}: {_fmt(v)}"
                for k, v in (row.get("batches_packed_at") or {}).items()
            )
            lines.append(
                f"| {row['case']} | {_fmt(row.get('fragments'))}"
                f" | {_fmt(row.get('batches_at_default'))} | {packed or '-'}"
                f" | {_fmt(row.get('count_first_draw_s'))} / {_fmt(row.get('count_warm_s'))}"
                f" | {_fmt(row.get('count_setup_s'))} / {_fmt(row.get('count_pass_s'))}"
                f" / {_fmt(row.get('count_readback_s'))} | {_fmt(row.get('deepest'))}"
                f" | {_fmt(row.get('exact_relations'))} | {_fmt(row.get('frame_s'))}"
                f" | {_fmt(probe.get('probe_s'))} | {_fmt(probe.get('reference_s'))}"
                f" | {row.get('refused', '-')} |"
            )
        conservative = [row for row in x["frames"] if "conservative" in row]
        if conservative:
            lines += [
                "",
                "The box against native conservative rasterisation (a bench device of its"
                " own; a measurement outside WebGPU's core; each time is a draw's submission"
                " to completion and excludes its counter read-back, unlike the drawer's"
                " frame times, which include the read-back's wait):",
                "",
            ]
        for row in conservative:
            c = row["conservative"]
            if "unavailable" in c:
                lines.append(
                    f"- {row['case']}: unavailable: {c['unavailable']} ({c.get('adapter')})"
                )
            elif "error" in c:
                lines.append(f"- {row['case']}: error: {c['error']}")
            else:
                lines.append(
                    f"- {row['case']}: {c['triangles']} triangles; boxes {c['box_pixels']}"
                    f" pixels ({c['boxes']['fragments']} drawn,"
                    f" {_fmt(_median(c['boxes']['laps_s']))} s); conservative"
                    f" {c['conservative']['fragments']}"
                    f" ({_fmt(_median(c['conservative']['laps_s']))} s); plain"
                    f" {c['plain']['fragments']} ({_fmt(_median(c['plain']['laps_s']))} s)"
                )
        lines.append("")
    t = r5["trigger"]
    lines.append(f"**The 8-batch trigger:** {t['reading']}.")
    if "densest" in t:
        d = t["densest"]
        lines.append(
            f"Densest drawn 1080p frame: {d['case']}, {d['fragments']} fragments,"
            f" {d['batches_at_default']} batches at the default; packed at"
            f" {d['batches_packed_at']}."
        )
        if d.get("sweep"):
            lines.append(
                f"A batch costs {_fmt(d['sweep']['seconds_per_batch'])} s (pool swept to a"
                " half and a quarter); the batches past 8 cost"
                f" {_fmt(d['sweep']['cost_of_batches_past_8_s'])} s a frame."
            )
    if t["not_drawn_1080p"]:
        lines.append(
            f"Not drawn at 1080p (refused): {', '.join(t['not_drawn_1080p'])}."
        )
    lines.append("")
    return lines


if __name__ == "__main__":
    raise SystemExit(main())
