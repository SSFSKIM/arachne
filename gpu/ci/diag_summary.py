"""The drawer's diagnosis's summary (gpu/examples/drawer_diag.rs): measure.json and measure.md.

    python gpu/ci/diag_summary.py --label lavapipe|card --json <out.json> --md <out.md>
        [--cases <dir>] [--shape <shape.json>] [--compile <compile.jsonl>] [--part <name>]
        [--runner <text>] [--cpu-model <text>] [--cpu-count <n>] [--seconds <n>]

Every time is labelled by the adapter that measured it (``--label``: the software adapter,
lavapipe, or the card) and by its clock: a pass's GPU time between its timestamps where the
device wrote them for every lap, else its wall time from submission to completion. Exits 1 after
writing both files when the run failed a case, a case's comparison is missing or not this run's,
a record is another run's, or a compile gave no reading.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

#: The resolve's cuts (``drawer_diag``'s ladder), in order.
CUTS = [
    "prologue",
    "list",
    "setup",
    "orders",
    "pairs",
    "full",
    "f32",
    "flat",
    "enumerate",
]

#: The compile's controlled contrasts: each a variant against the one it differs from in one
#: respect.
CONTRASTS = [
    ("the bound: 512 against 116", "resolve-exact", "resolve-116"),
    ("the soft binary64 tier: in against out", "resolve-exact", "resolve-nof64"),
    (
        "the state's memory at 116: private against storage",
        "private-116",
        "resolve-116",
    ),
    (
        "the state's memory at 512: private against storage",
        "private-512",
        "resolve-exact",
    ),
    ("the bound in private memory: 512 against 116", "private-512", "private-116"),
    ("the counting resolve against the drawer's", "resolve-counting", "resolve-exact"),
    (
        "the exact arm's resolve against the approximate's",
        "resolve-exact",
        "resolve-approximate",
    ),
    (
        "the exact layer list pipeline: soft binary64 in against out",
        "lists-layer-exact",
        "lists-layer-exact-nof64",
    ),
]


def median(xs) -> float | None:
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def split_table(laps: list[dict]) -> dict[str, dict]:
    """Each step's median wall time and, where every lap has one, its median GPU time."""
    steps = sorted({k for lap in laps for k in lap.get("steps", {})})
    out = {}
    for k in steps:
        entries = [lap["steps"][k] for lap in laps if k in lap.get("steps", {})]
        gpus = [e.get("gpu_s") for e in entries]
        out[k] = {
            "wall_s": median(e.get("wall_s") for e in entries),
            "gpu_s": median(gpus)
            if gpus and all(g is not None for g in gpus)
            else None,
            "passes": max((e.get("passes", 0) for e in entries), default=0),
        }
    return out


def step_time(laps: list[dict], step: str) -> tuple[float | None, str | None]:
    """A step's median time over laps and its clock: the GPU's where it has one, else the wall."""
    t = split_table(laps).get(step)
    if not t:
        return (None, None)
    if t["gpu_s"] is not None:
        return (t["gpu_s"], "gpu")
    return (t["wall_s"], "wall")


def ladder_steps(ladder: dict) -> dict:
    """The resolve's time at each cut, and each step's as the difference of two cuts."""
    cuts: dict[str, float | None] = {}
    clocks = set()
    for name in CUTS:
        if name in ladder:
            t, clock = step_time(ladder[name].get("split", []), "resolve")
            cuts[name] = t
            clocks.add(clock)

    def d(a: str, b: str) -> float | None:
        if cuts.get(a) is None or cuts.get(b) is None:
            return None
        return cuts[a] - cuts[b]

    return {
        "clock": clocks.pop() if len(clocks) == 1 else "mixed",
        "cuts": cuts,
        "steps": {
            "list": d("list", "prologue"),
            "setup": d("setup", "list"),
            "orders": d("orders", "setup"),
            "pairs": d("pairs", "orders"),
            "rank_and_composite": d("full", "pairs"),
            "soft_binary64": d("full", "f32"),
            "flat_saves": d("full", "flat"),
            "enumeration": d("enumerate", "list"),
        },
        "equals_drawer": ladder.get("full", {}).get("equals_drawer"),
        "first_s": {n: ladder[n].get("first_s") for n in ladder},
    }


def _peel_key(side: str) -> tuple[int, int]:
    k = side.rpartition("-")[2]
    return (1, 0) if k == "all" else (0, int(k))


def choose_k(verdicts: dict[str, dict[str, str]], family: str = "peel") -> dict:
    """The least K whose peel of `family` (``peel``: by the planes in 32 bits; ``peel64``: by the
    core's own depths) no case blocks at, of the cases that drew one; each peel's blocking cases.
    """
    prefix = f"{family}-"
    peeled = {c: v for c, v in verdicts.items() if any(s.startswith(prefix) for s in v)}
    sides = sorted(
        {s for v in peeled.values() for s in v if s.startswith(prefix)}, key=_peel_key
    )
    blocking = {
        s: sorted(c for c, v in peeled.items() if v.get(s) == "block") for s in sides
    }
    k = next(
        (
            s
            for s in sides
            if not s.endswith("-all")
            and not blocking[s]
            and all(s in v for v in peeled.values())
        ),
        None,
    )
    return {
        "family": family,
        "order": sides,
        "blocking": blocking,
        "k": int(k.rpartition("-")[2]) if k else None,
        "cases": len(peeled),
    }


def compile_rows(lines: list[dict]) -> dict[str, dict]:
    """Each compile's reading by name, with its whole time: its pipeline's making and its first
    draw (where a software adapter compiles a fragment stage).
    """
    rows = {}
    for line in lines:
        r = dict(line)
        p, f = r.get("pipeline_s"), r.get("first_draw_s")
        r["total_s"] = None if p is None else p + (f or 0.0)
        rows[r["name"]] = r
    return rows


def compile_contrasts(rows: dict[str, dict]) -> list[dict]:
    out = []
    for contrast, a, b in CONTRASTS:
        ta = rows.get(a, {}).get("total_s")
        tb = rows.get(b, {}).get("total_s")
        ratio = ta / tb if ta is not None and tb else None
        out.append(
            {"contrast": contrast, "a": a, "b": b, "a_s": ta, "b_s": tb, "ratio": ratio}
        )
    return out


def _share(stage: dict, part: str, whole: str) -> float | None:
    return stage[part] / stage[whole] if stage.get(whole) else None


def _stage_row(v: dict, s: dict) -> dict:
    return {
        "variant": v["name"],
        "default": v["default"],
        "entry": s["entry"],
        "functions": s["functions"],
        "soft_functions": s["soft_functions"],
        "size": s["size"],
        "soft_share": _share(s, "soft_size", "size"),
        "loops": s["loops"],
        "const_loops": s["const_loops"],
        "inlined": s["inlined"],
        "soft_inlined_share": _share(s, "soft_inlined", "inlined"),
        "unrolled": s["unrolled"],
        "soft_unrolled_share": _share(s, "soft_unrolled", "unrolled"),
        "spirv_words": s["spirv_words"],
        "spirv_words_unchecked": s["spirv_words_unchecked"],
        "private_bytes": s["private_bytes"],
        "function_bytes": s["function_bytes"],
    }


def shape_table(shape: dict) -> dict:
    rows = []
    for v in shape.get("variants", []):
        if "error" in v:
            rows.append({"variant": v["name"], "error": v["error"]})
        rows.extend(_stage_row(v, s) for s in v.get("stages", []))
    return {
        "rows": rows,
        "files": shape.get("files", []),
        "unroll_most": shape.get("unroll_most"),
    }


def _load(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _trim(record: dict) -> dict:
    """A record without each lap's pass list but the first's (the steps keep their sums)."""

    def laps(xs):
        return [
            x if i == 0 else {k: v for k, v in x.items() if k != "passes"}
            for i, x in enumerate(xs)
        ]

    out = json.loads(json.dumps(record))
    for arm in (out.get("split") or {}).values():
        arm["split"] = laps(arm.get("split", []))
    for entry in list((out.get("ladder") or {}).values()) + list(
        (out.get("peel") or {}).values()
    ):
        if "split" in entry:
            entry["split"] = laps(entry["split"])
    if out.get("workgroup"):
        out["workgroup"]["split"] = laps(out["workgroup"].get("split", []))
    return out


def summarize(
    *,
    label: str,
    cases: Path | None,
    shape: dict | None,
    compile_lines: list[dict] | None,
    meta: dict | None = None,
) -> tuple[dict, list[str]]:
    failures: list[str] = []
    measure: dict = {"label": label, "meta": meta or {}}
    if compile_lines is not None:
        rows = compile_rows(compile_lines)
        measure["compile"] = {"rows": rows, "contrasts": compile_contrasts(rows)}
        # A compile past its limit or past the job's budget is a reading of its own (shown in
        # the table); one that failed otherwise, or left no reading, is the harness's failure.
        for name, r in rows.items():
            if r.get("skipped") or r.get("exit") == 124:
                continue
            if r.get("total_s") is None or r.get("error"):
                failures.append(f"compile {name}: {r.get('error') or 'no reading'}")
    if shape is not None:
        measure["shape"] = shape_table(shape)
    if cases is None:
        return measure, failures
    device = _load(cases / "device.json") or {}
    run = _load(cases / "run.json")
    measure["device"] = device
    if run is None:
        failures.append("run.json missing: the tool did not finish")
        run = {}
    measure["run"] = {
        k: run.get(k) for k in ("run", "written", "skipped", "failures", "wall_s")
    }
    failures += [f"case {f}" for f in run.get("failures", [])]
    records: dict[str, dict] = {}
    for path in sorted(cases.glob("*.json")):
        if path.name in ("device.json", "run.json") or path.name.endswith(
            ".compare.json"
        ):
            continue
        r = _load(path)
        if r is None:
            failures.append(f"{path.name}: unreadable")
            continue
        if r.get("run") != device.get("run"):
            failures.append(f"{path.name}: another run's record")
            continue
        records[r["name"]] = r
    measure["b"], measure["deep"], measure["ladder"], measure["workgroup"] = (
        {},
        {},
        {},
        {},
    )
    measure["baseline"], measure["counts"] = {}, {}
    verdicts: dict[str, dict[str, str]] = {}
    peel_rows: dict[str, dict] = {}
    for name, r in records.items():
        group = r.get("group")
        if group == "counts":
            if "counts" in r:
                measure["counts"][name] = r["counts"]
            continue
        if "split" in r:
            entry = {
                "core_whole_s": (r.get("core") or {}).get("whole_s"),
                "stats": (r.get("drawer") or {}).get("stats"),
                "first_s": (r.get("drawer") or {}).get("first_s"),
            }
            for arm, a in r["split"].items():
                laps = a.get("split", [])
                entry[arm] = {
                    "plain_median_s": median(a.get("plain_s", [])),
                    "plain_s": a.get("plain_s"),
                    "split_wall_median_s": median(lap.get("wall_s") for lap in laps),
                    "steps": split_table(laps),
                }
            measure["deep" if group == "deep" else "b"][name] = entry
        if "ladder" in r:
            measure["ladder"][name] = ladder_steps(r["ladder"])
        if "workgroup" in r:
            w = r["workgroup"]
            exact = ((r.get("split") or {}).get("exact") or {}).get("split", [])
            wg_t, wg_clock = step_time(w.get("split", []), "resolve")
            dr_t, dr_clock = step_time(exact, "resolve")
            measure["workgroup"][name] = {
                "resolve_s": wg_t,
                "clock": wg_clock,
                "drawer_resolve_s": dr_t,
                "drawer_clock": dr_clock,
                "compared": w.get("compared"),
                "mismatched": w.get("mismatched"),
                "first_apart": w.get("first_apart"),
                "first_s": w.get("first_s"),
            }
        if "baseline" in r:
            b = r["baseline"]
            plain = ((r.get("split") or {}).get("exact") or {}).get("plain_s", [])

            def gpu(laps):
                sums = []
                for lap in laps:
                    times = [g for _, g in lap.get("passes", [])]
                    sums.append(
                        sum(times)
                        if times and all(t is not None for t in times)
                        else None
                    )
                return (
                    median(sums) if sums and all(s is not None for s in sums) else None
                )

            measure["baseline"][name] = {
                "triangles": b.get("triangles"),
                "opaque_triangles": b.get("opaque_triangles"),
                "layers": b.get("layers"),
                "blocks": b.get("blocks"),
                "opaque_median_s": median(lap["wall_s"] for lap in b.get("opaque", [])),
                "opaque_gpu_s": gpu(b.get("opaque", [])),
                "wboit_median_s": median(lap["wall_s"] for lap in b.get("wboit", [])),
                "wboit_gpu_s": gpu(b.get("wboit", [])),
                "drawer_plain_median_s": median(plain),
                "timestamps": b.get("timestamps"),
            }
        sides = r.get("sides") or []
        if sides:
            compared = _load(cases / f"{name}.compare.json")
            if compared is None:
                failures.append(f"{name}: no comparison")
                continue
            if compared.get("run") != device.get("run"):
                failures.append(f"{name}: the comparison is another run's")
                continue
            found = compared.get("sides", {})
            verdicts[name] = {
                s: found.get(s, {}).get("verdict", "missing") for s in sides
            }
            for s in sides:
                if s not in found:
                    failures.append(f"{name} {s}: not compared")
            cost = {}
            for side, p in (r.get("peel") or {}).items():
                t, clock = step_time(p.get("split", []), "resolve")
                cost[side] = {
                    "resolve_s": t,
                    "clock": clock,
                    "first_s": p.get("first_s"),
                }
            peel_rows[name] = {
                "group": group,
                "deepest": ((r.get("drawer") or {}).get("stats") or {}).get("deepest"),
                "verdicts": verdicts[name],
                "codes": {
                    s: sorted(
                        {f.get("code") for f in found.get(s, {}).get("findings", [])}
                    )
                    for s in sides
                },
                "widest": {
                    s: (found.get(s, {}).get("gaps") or {}).get("widest") for s in sides
                },
                "past_16": {
                    s: (found.get(s, {}).get("gaps") or {}).get("past_16")
                    for s in sides
                },
                # Where a side blocks: its findings' objects and boxes, its largest clusters.
                "where": {
                    s: {
                        "findings": [
                            {k: f.get(k) for k in ("code", "object", "box", "detail")}
                            for f in found.get(s, {}).get("findings", [])[:4]
                        ],
                        "clusters": (
                            (found.get(s, {}).get("cheap") or {}).get("clusters") or []
                        )[:3],
                    }
                    for s in sides
                    if found.get(s, {}).get("verdict") == "block"
                },
                "cost": cost,
            }
    measure["peel"] = {
        **choose_k(verdicts, "peel"),
        "peel64": choose_k(verdicts, "peel64"),
        "cases_table": peel_rows,
    }
    measure["peel"]["drawer_blocks"] = sorted(
        c for c, v in verdicts.items() if v.get("drawer") == "block"
    )
    measure["cases"] = {n: _trim(r) for n, r in records.items()}
    return measure, failures


def _ms(x: float | None) -> str:
    return "—" if x is None else f"{x * 1000:.1f}"


def _s(x: float | None) -> str:
    return "—" if x is None else f"{x:.1f}"


def _pct(x: float | None) -> str:
    return "—" if x is None else f"{100 * x:.0f}%"


def markdown(measure: dict) -> str:
    label = measure["label"]
    out: list[str] = []
    meta = measure.get("meta") or {}
    out.append(
        f"## The drawer's diagnosis ({label}{', ' + meta['part'] if meta.get('part') else ''})"
    )
    out.append("")
    if meta:
        out.append(
            "Runner: "
            + ", ".join(
                f"{k} {v}" for k, v in meta.items() if k != "part" and v is not None
            )
        )
    device = measure.get("device")
    if device:
        pin = device.get("pin") or {}
        out.append(
            f"Device: {pin.get('adapter')} ({pin.get('driver')}), timestamps "
            f"{device.get('timestamps')}, run {device.get('run')}; the drawer's pipelines made in "
            f"{_s(device.get('pipelines_s'))} s."
        )
    out.append("")
    if "compile" in measure:
        out.append(f"### A. Each pipeline made alone, cold ({label}; seconds)")
        out.append("")
        out.append(
            "| pipeline | the drawer's | module | pipeline | first draw | whole | driver cache bytes | status |"
        )
        out.append("|---|---|---|---|---|---|---|---|")
        for name, r in measure["compile"]["rows"].items():
            out.append(
                f"| {name} | {'yes' if r.get('default') else 'no'} | {_s(r.get('module_s'))} | "
                f"{_s(r.get('pipeline_s'))} | {_s(r.get('first_draw_s'))} | {_s(r.get('total_s'))} | "
                f"{r.get('cache_bytes', '—')} | {r.get('skipped') or r.get('error') or r.get('exit', 'ok')} |"
            )
        out.append("")
        out.append("| contrast | a | b | a s | b s | a / b |")
        out.append("|---|---|---|---|---|---|")
        for c in measure["compile"]["contrasts"]:
            ratio = "—" if c["ratio"] is None else f"{c['ratio']:.2f}"
            out.append(
                f"| {c['contrast']} | {c['a']} | {c['b']} | {_s(c['a_s'])} | {_s(c['b_s'])} | {ratio} |"
            )
        out.append("")
    if "shape" in measure:
        sh = measure["shape"]
        out.append(
            "### A. Each entry point's shape (naga, overrides applied; size = statements + emitted "
            f"expressions; unrolled: loops of a constant trip of at most {sh.get('unroll_most')}; "
            "soft = the soft binary64 functions' share)"
        )
        out.append("")
        out.append(
            "| variant | entry | functions (soft) | size (soft) | loops (constant) | inlined (soft) | unrolled (soft) | SPIR-V words (unchecked) | private / function bytes |"
        )
        out.append("|---|---|---|---|---|---|---|---|---|")
        for r in sh["rows"]:
            if "error" in r:
                out.append(
                    f"| {r['variant']} | error: {r['error'][:200]} | | | | | | | |"
                )
                continue
            out.append(
                f"| {r['variant']} | {r['entry']} | {r['functions']} ({r['soft_functions']}) | "
                f"{r['size']} ({_pct(r['soft_share'])}) | {r['loops']} ({r['const_loops']}) | "
                f"{r['inlined']} ({_pct(r['soft_inlined_share'])}) | {r['unrolled']} "
                f"({_pct(r['soft_unrolled_share'])}) | {r['spirv_words']} ({r['spirv_words_unchecked']}) | "
                f"{r['private_bytes']} / {r['function_bytes']} |"
            )
        out.append("")
        out.append("| file | lines | code lines | functions |")
        out.append("|---|---|---|---|")
        out.extend(
            f"| {f['file']} | {f['lines']} | {f['code_lines']} | {f['functions']} |"
            for f in sh["files"]
        )
        out.append("")
    for group, title in (
        ("b", "B. The kit frame, pass by pass"),
        ("deep", "D. The deep cases, pass by pass"),
    ):
        if not measure.get(group):
            continue
        out.append(f"### {title} ({label}; ms, median of laps; GPU where timestamps)")
        out.append("")
        for name, e in measure[group].items():
            stats = e.get("stats") or {}
            out.append(
                f"**{name}**: {stats.get('fragments')} fragments, deepest {stats.get('deepest')}, "
                f"{stats.get('batches')} batches; the core's whole draw {_ms(e.get('core_whole_s'))} ms; "
                f"the drawer's first draw {_s(e.get('first_s'))} s"
            )
            for arm in ("exact", "approximate"):
                if arm not in e:
                    continue
                a = e[arm]
                out.append("")
                out.append(
                    f"{arm}: whole draw {_ms(a['plain_median_s'])} ms (laps {a.get('plain_s')}); "
                    f"split draw {_ms(a['split_wall_median_s'])} ms"
                )
                out.append("")
                out.append("| step | wall | GPU | passes |")
                out.append("|---|---|---|---|")
                for step, t in a["steps"].items():
                    out.append(
                        f"| {step} | {_ms(t['wall_s'])} | {_ms(t['gpu_s'])} | {t['passes']} |"
                    )
            out.append("")
    if measure.get("ladder"):
        out.append(
            f"### B/D. The resolve's ladder ({label}; ms of the resolve passes, median)"
        )
        out.append("")
        out.append("| case | clock | " + " | ".join(CUTS) + " | equals the drawer |")
        out.append("|---|---|" + "---|" * len(CUTS) + "---|")
        for name, cut in measure["ladder"].items():
            out.append(
                f"| {name} | {cut['clock']} | "
                + " | ".join(_ms(cut["cuts"].get(c)) for c in CUTS)
                + f" | {cut['equals_drawer']} |"
            )
        out.append("")
        steps = [
            "list",
            "setup",
            "orders",
            "pairs",
            "rank_and_composite",
            "soft_binary64",
            "flat_saves",
            "enumeration",
        ]
        out.append("| case | " + " | ".join(steps) + " |")
        out.append("|---|" + "---|" * len(steps))
        for name, cut in measure["ladder"].items():
            out.append(
                f"| {name} | "
                + " | ".join(_ms(cut["steps"].get(s)) for s in steps)
                + " |"
            )
        out.append("")
    if measure.get("workgroup"):
        out.append(
            f"### F(i). The resolve a workgroup a pixel, timing only ({label}; ms)"
        )
        out.append("")
        out.append(
            "| case | the drawer's resolve | the workgroup's | drawer / workgroup | pixels apart / compared |"
        )
        out.append("|---|---|---|---|---|")
        for name, w in measure["workgroup"].items():
            ratio = (
                f"{w['drawer_resolve_s'] / w['resolve_s']:.2f}"
                if w["drawer_resolve_s"] and w["resolve_s"]
                else "—"
            )
            out.append(
                f"| {name} | {_ms(w['drawer_resolve_s'])} ({w['drawer_clock']}) | "
                f"{_ms(w['resolve_s'])} ({w['clock']}) | {ratio} | {w['mismatched']} / {w['compared']} |"
            )
        out.append("")
    peel = measure.get("peel")
    if peel and (peel.get("cases") or (peel.get("peel64") or {}).get("cases")):
        families = [
            peel,
            peel.get("peel64") or {"family": "peel64", "order": [], "blocking": {}},
        ]
        out.append(
            f"### F(ii). Peels against the core, XJ's cross comparison ({label})"
        )
        out.append("")
        out.append(
            f"The drawer's own frame blocks in: {peel['drawer_blocks'] or 'none'}"
        )
        out.append("")
        for fam in families:
            what = (
                "by the planes read in 32 bits"
                if fam["family"] == "peel"
                else "by the core's own 64-bit depths"
            )
            if not fam["order"]:
                out.append(f"{fam['family']} ({what}): not drawn in this run")
                out.append("")
                continue
            out.append(
                f"{fam['family']} ({what}): K = {fam['k']}, the least peel no case blocks at, of "
                f"{fam.get('cases')} cases"
            )
            out.append("")
            out.append("| peel | blocking cases |")
            out.append("|---|---|")
            out.extend(
                f"| {side} | {', '.join(fam['blocking'][side]) or 'none'} |"
                for side in fam["order"]
            )
            out.append("")
        every = [side for fam in families for side in fam["order"]]
        sides = ["drawer", *every]
        out.append("| case | deepest | " + " | ".join(sides) + " |")
        out.append("|---|---|" + "---|" * len(sides))
        for name, row in peel["cases_table"].items():
            cells = []
            for side in sides:
                v = row["verdicts"].get(side)
                if v is None:
                    cells.append("")
                    continue
                codes = ",".join(row["codes"].get(side) or [])
                cells.append(f"{v} ({row['widest'].get(side)}; {codes})")
            out.append(f"| {name} | {row['deepest']} | " + " | ".join(cells) + " |")
        out.append("")
        for fam in families:
            last = fam["order"][-1] if fam["order"] else None
            where = [
                (name, row["where"][last])
                for name, row in peel["cases_table"].items()
                if last and last in row.get("where", {})
            ]
            if not where:
                continue
            out.append(
                f"Where {last} still blocks (findings: object, box; the largest clusters):"
            )
            out.append("")
            out.extend(
                f"- {name}: "
                + "; ".join(f"{f['object']} {f['box']}" for f in w["findings"])
                + " | "
                + "; ".join(
                    f"{c['box']} {c['pixels']} px peak {c['peak']}"
                    for c in w["clusters"]
                )
                for name, w in where
            )
            out.append("")
        costed = {
            n: r
            for n, r in peel["cases_table"].items()
            if any(c.get("resolve_s") is not None for c in r["cost"].values())
        }
        if costed:
            out.append(f"Peel cost, the resolve passes (ms, {label}):")
            out.append("")
            out.append("| case | " + " | ".join(every) + " |")
            out.append("|---|" + "---|" * len(every))
            out.extend(
                f"| {name} | "
                + " | ".join(
                    _ms((r["cost"].get(side) or {}).get("resolve_s")) for side in every
                )
                + " |"
                for name, r in costed.items()
            )
            out.append("")
    if measure.get("baseline"):
        out.append(
            f"### C. A conventional baseline, not a proposal ({label}; ms, read-back included)"
        )
        out.append("")
        out.append(
            "| case | triangles (opaque) | layers, blocks not drawn | depth-buffered | GPU | WBOIT | GPU | the drawer's whole draw |"
        )
        out.append("|---|---|---|---|---|---|---|---|")
        for name, b in measure["baseline"].items():
            out.append(
                f"| {name} | {b['triangles']} ({b['opaque_triangles']}) | {b['layers']}, {b['blocks']} | "
                f"{_ms(b['opaque_median_s'])} | {_ms(b['opaque_gpu_s'])} | {_ms(b['wboit_median_s'])} | "
                f"{_ms(b['wboit_gpu_s'])} | {_ms(b['drawer_plain_median_s'])} |"
            )
        out.append("")
    if measure.get("counts"):
        out.append(
            "### G. Where the deep pixels come from (the drawer's count pass; the CPU's reading of the prepared frame)"
        )
        out.append("")
        for name, c in measure["counts"].items():
            out.append(
                f"**{name}**: {c.get('fragments')} fragments over {c.get('pixels')} pixels; "
                f"{c.get('triangles')} triangles of {c.get('surfaces')} surfaces, {c.get('layers')} layers, "
                f"{c.get('blocks')} blocks; pixels of at least 64: {c.get('at_least_64')}, past 116: "
                f"{c.get('past_116')}, at least 118: {c.get('at_least_118')}"
            )
            out.append("")
            out.append(
                "| depth | "
                + " | ".join(str(b[0]) for b in c.get("histogram", []))
                + " |"
            )
            out.append("|---|" + "---|" * len(c.get("histogram", [])))
            out.append(
                "| pixels | "
                + " | ".join(str(b[1]) for b in c.get("histogram", []))
                + " |"
            )
            out.append("")
            out.append(
                f"Classes of the {c.get('read')} deepest pixels read: {c.get('classes')}; "
                f"their medians: {c.get('medians')}"
            )
            out.append("")
            out.append(
                "| x, y | count | triangles | covering a point | surfaces | per surface | opaque | most sharing a corner | with a corner inside | slivers | median area | class |"
            )
            out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
            for p in (c.get("deepest_pixels") or [])[:10]:
                area = p.get("median_area")
                out.append(
                    f"| {p['x']}, {p['y']} | {p['count']} | {p['triangles']} | {p['covering_order_points']} | "
                    f"{p['surfaces']} | {p.get('triangles_per_surface', 0):.1f} | {p['opaque']} | "
                    f"{p['hub']} | {p['with_corner_inside']} | "
                    f"{p['slivers']} | {'—' if area is None else f'{area:.3f}'} | {p['class']} |"
                )
            out.append("")
    run = measure.get("run") or {}
    if run.get("skipped"):
        out.append(f"Not drawn (the deadline): {', '.join(run['skipped'])}")
        out.append("")
    if measure.get("failures"):
        out.append("### Failures")
        out.append("")
        out += [f"- {f}" for f in measure["failures"]]
        out.append("")
    return "\n".join(out)


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--label", required=True, choices=["lavapipe", "card"])
    p.add_argument("--json", required=True, type=Path)
    p.add_argument("--md", required=True, type=Path)
    p.add_argument("--cases", type=Path)
    p.add_argument("--shape", type=Path)
    p.add_argument("--compile", type=Path)
    p.add_argument("--part")
    p.add_argument("--runner")
    p.add_argument("--cpu-model")
    p.add_argument("--cpu-count")
    p.add_argument("--seconds")
    a = p.parse_args(argv)
    shape = _load(a.shape) if a.shape else None
    lines = None
    if a.compile:
        lines = []
        if a.compile.exists():
            for text in a.compile.read_text().splitlines():
                if text.strip():
                    lines.append(json.loads(text))
    cases = a.cases if a.cases and a.cases.exists() else None
    meta = {
        "part": a.part,
        "runner": a.runner,
        "cpu": a.cpu_model,
        "cpus": a.cpu_count,
        "seconds": a.seconds,
    }
    measure, failures = summarize(
        label=a.label, cases=cases, shape=shape, compile_lines=lines, meta=meta
    )
    if a.cases and cases is None:
        failures.append(f"{a.cases}: no cases written")
    if a.shape and shape is None:
        failures.append(f"{a.shape}: no shape written")
    measure["failures"] = failures
    a.json.write_text(json.dumps(measure, indent=1))
    a.md.write_text(markdown(measure))
    for f in failures:
        print(f"DIAG-SUMMARY FAILURE: {f}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
