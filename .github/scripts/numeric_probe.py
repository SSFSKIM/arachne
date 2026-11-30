"""Probe which OpenBLAS kernels this CPU runs without fault, and what each
computes: the measurement the numeric policy's kernel (arachne/numeric_policy.py)
is chosen from.

``numeric_probe.py run --python NAME=PATH ... --out FILE`` runs, for each
named interpreter (each with its own NumPy and SciPy), each configuration of
:data:`CONFIGS`, each group of :data:`GROUPS` in a fresh process. A group
checks what it computes against a reference that uses no BLAS and keeps a
sha256 of each result, so that runs on other CPUs can be compared bit for
bit. A process that dies (a fault, an illegal instruction) is recorded with
its signal. The CPU's model and flags come from /proc/cpuinfo.

``numeric_probe.py summary DIR`` reads every probe's file under DIR and
prints, per configuration and group, which CPUs ran it clean, wrong or not
at all, and whether each result's bytes agree across CPUs.

``numeric_probe.py child GROUP`` is one group, run under the environment the
parent set.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
POLICY_FILE = ROOT / "arachne" / "numeric_policy.py"

#: The variables a configuration sets; any the probe inherits is dropped.
VARIABLES = (
    "NPY_DISABLE_CPU_FEATURES",
    "OPENBLAS_CORETYPE",
    "OPENBLAS_L2_SIZE",
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "GOTO_NUM_THREADS",
)

#: A configuration's name: its kernel (``None``: OpenBLAS picks), whether
#: NumPy's features are capped as the policy caps them, and the L2 size
#: OpenBLAS is told (``None``: it reads the CPU's). OpenBLAS 0.3.34 retunes
#: every kernel's blocking on a host reporting a 1 MB L2 with AVX-512 (Zen 4
#: and 5), forced kernels included; a 2 MB L2 keeps it from doing so.
CONFIGS = {
    "auto": (None, False, None),
    "auto capped": (None, True, None),
    "Haswell capped": ("Haswell", True, None),
    "Haswell capped L2=2048": ("Haswell", True, "2048"),
    "Sandybridge capped": ("Sandybridge", True, None),
    "Sandybridge capped L2=2048": ("Sandybridge", True, "2048"),
    "SkylakeX capped": ("SkylakeX", True, None),
}

GROUPS = ("gemm64", "gemm32", "gemv", "linalg", "scipy", "ml32", "ufunc", "attest")

#: A product's shapes, (m, k, n): those a render makes (points by a 3x3 or
#: 4x4), and larger ones that take OpenBLAS's blocked paths.
SHAPES = (
    (1000, 3, 3),
    (3, 3, 3),
    (4, 4, 4),
    (1000, 4, 4),
    (64, 64, 64),
    (120, 200, 90),
    (256, 256, 256),
    # Inner dimensions past what a Haswell kernel's stack buffer holds
    # under OpenBLAS 0.3.34's Zen 4 blocking (k >= ~299).
    (300, 401, 300),
    (64, 512, 64),
)


def _policy():
    spec = importlib.util.spec_from_file_location("numeric_policy_probe", POLICY_FILE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# -- the groups, run in a child -------------------------------------------


def _child(group: str) -> None:
    import numpy as np

    # Loaded after NumPy: its bootstrap then leaves the environment alone.
    policy = _policy()
    rng = np.random.default_rng(0)
    checks: dict[str, dict] = {}

    def keep(name, value, error, bound):
        value = np.ascontiguousarray(value)
        checks[name] = {
            "sha256": hashlib.sha256(value.tobytes()).hexdigest(),
            "error": float(error),
            "bound": float(bound),
            "ok": bool(np.isfinite(error) and error <= bound),
        }

    def product_error(got, a, b, dtype):
        """``got`` against a@b summed by einsum in double (no BLAS), in units
        of what k products in ``dtype`` may lose.
        """
        a64, b64 = a.astype(np.float64), b.astype(np.float64)
        exact = np.einsum("ij,jk->ik", a64, b64, optimize=False)
        scale = np.einsum("ij,jk->ik", np.abs(a64), np.abs(b64), optimize=False)
        k = a.shape[1]
        unit = k * float(np.finfo(dtype).eps) * np.maximum(scale, 1e-300)
        return float(np.max(np.abs(got.astype(np.float64) - exact) / unit))

    if group in ("gemm64", "gemm32"):
        dtype = np.float64 if group == "gemm64" else np.float32
        for m, k, n in SHAPES:
            a = rng.standard_normal((m, k)).astype(dtype)
            b = rng.standard_normal((k, n)).astype(dtype)
            got = a @ b
            keep(f"{m}x{k}x{n}", got, product_error(got, a, b, dtype), 4)
            got = np.dot(b.T.copy(), a.T.copy())
            keep(f"{m}x{k}x{n} dot^T", got, product_error(got.T, a, b, dtype), 4)
    elif group == "gemv":
        for dtype in (np.float64, np.float32):
            name = np.dtype(dtype).name
            a = rng.standard_normal((200, 300)).astype(dtype)
            x = rng.standard_normal((300, 1)).astype(dtype)
            got = a @ x[:, 0]
            keep(f"{name} gemv", got, product_error(got[:, None], a, x, dtype), 4)
            v = rng.standard_normal((1, 300)).astype(dtype)
            got = np.dot(v[0], x[:, 0])
            keep(
                f"{name} dot",
                np.array([got]),
                product_error(np.array([[got]]), v, x, dtype),
                4,
            )
    elif group == "linalg":
        n = 50
        eps = float(np.finfo(np.float64).eps)
        a = rng.standard_normal((n, n))
        s = a + a.T
        w, v = np.linalg.eigh(s)
        residual = np.einsum("ij,jk->ik", s, v) - v * w
        keep(
            "eigh",
            np.concatenate([w, v.ravel()]),
            _norm(residual) / (_norm(s) * n * eps),
            100,
        )
        u, d, vt = np.linalg.svd(a[:, :30])
        back = np.einsum("ij,j,jk->ik", u[:, :30], d, vt)
        keep("svd", d, _norm(back - a[:, :30]) / (_norm(a) * n * eps), 100)
        b = rng.standard_normal(n)
        x = np.linalg.solve(a, b)
        residual = np.einsum("ij,j->i", a, x) - b
        keep("solve", x, _norm(residual) / (_norm(a) * _norm(x) * n * eps), 100)
        inv = np.linalg.inv(a)
        keep(
            "inv",
            inv,
            _norm(np.einsum("ij,jk->ik", a, inv) - np.eye(n))
            / (n * eps * np.linalg.cond(a)),
            100,
        )
    elif group == "scipy":
        try:
            import scipy.linalg as sl
        except ImportError:
            checks["absent"] = {"sha256": "", "error": 0.0, "bound": 0.0, "ok": True}
        else:
            n = 50
            eps = float(np.finfo(np.float64).eps)
            a = rng.standard_normal((n, n))
            s = a + a.T
            w, v = sl.eigh(s)
            residual = np.einsum("ij,jk->ik", s, v) - v * w
            keep(
                "eigh",
                np.concatenate([w, v.ravel()]),
                _norm(residual) / (_norm(s) * n * eps),
                100,
            )
            d = sl.svdvals(a)
            keep(
                "svdvals",
                d,
                abs(float(np.sum(d**2)) - _norm(a) ** 2) / (_norm(a) ** 2 * n * eps),
                100,
            )
            x = sl.solve(a, s[:, 0])
            residual = np.einsum("ij,j->i", a, x) - s[:, 0]
            keep("solve", x, _norm(residual) / (_norm(a) * _norm(x) * n * eps), 100)
            r = sl.expm(0.1 * (a - a.T))
            keep(
                "expm",
                r,
                _norm(np.einsum("ij,kj->ik", r, r) - np.eye(n)) / (n * eps),
                1000,
            )
    elif group == "ml32":
        # A small network's forward pass and an attention head in single
        # precision: products, tanh and a softmax's exp.
        f32 = np.float32
        x = rng.standard_normal((64, 128)).astype(f32)
        w1 = (rng.standard_normal((128, 256)) / 11).astype(f32)
        w2 = (rng.standard_normal((256, 10)) / 16).astype(f32)
        h = np.tanh(x @ w1)
        logits = h @ w2
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        p = e / e.sum(axis=1, keepdims=True)
        h64 = np.tanh(
            np.einsum("ij,jk->ik", x.astype(float), w1.astype(float), optimize=False)
        )
        l64 = np.einsum("ij,jk->ik", h64, w2.astype(float), optimize=False)
        e64 = np.exp(l64 - l64.max(axis=1, keepdims=True))
        p64 = e64 / e64.sum(axis=1, keepdims=True)
        keep("mlp", p, float(np.max(np.abs(p - p64))), 1e-4)
        q, kk, v = (rng.standard_normal((32, 64)).astype(f32) for _ in range(3))
        scores = q @ kk.T / f32(8)
        e = np.exp(scores - scores.max(axis=1, keepdims=True))
        out = (e / e.sum(axis=1, keepdims=True)) @ v
        s64 = (
            np.einsum("ij,kj->ik", q.astype(float), kk.astype(float), optimize=False)
            / 8
        )
        e64 = np.exp(s64 - s64.max(axis=1, keepdims=True))
        o64 = np.einsum(
            "ij,jk->ik",
            e64 / e64.sum(axis=1, keepdims=True),
            v.astype(float),
            optimize=False,
        )
        keep("attention", out, float(np.max(np.abs(out - o64))), 1e-4)
    elif group == "attest":
        # The policy's own attestation groups (numeric_policy.digests), with
        # the time they take against the 0.1 s budget.
        import time

        start = time.perf_counter()
        found = policy.digests()
        seconds = time.perf_counter() - start
        for name, value in found.items():
            checks[name] = {
                "sha256": value,
                "error": seconds,
                "bound": 0.1,
                "ok": seconds <= 0.1,
            }
    elif group == "ufunc":
        import math

        for dtype in (np.float64, np.float32):
            name = np.dtype(dtype).name
            eps = float(np.finfo(dtype).eps)
            x = np.linspace(-20, 20, 40001).astype(dtype)
            xs = x.astype(float).tolist()
            for fn, ref in (
                ("exp", math.exp),
                ("sin", math.sin),
                ("cos", math.cos),
                ("tanh", math.tanh),
            ):
                got = getattr(np, fn)(x)
                exact = np.array([ref(v) for v in xs])
                error = (
                    np.max(np.abs(got - exact) / np.maximum(np.abs(exact), 1e-30)) / eps
                )
                if fn in ("sin", "cos"):
                    error = np.max(np.abs(got - exact)) / eps
                keep(f"{name} {fn}", got, error, 8)
            y = np.linspace(0.01, 50, 40001).astype(dtype)
            got = np.log(y)
            exact = np.array([math.log(v) for v in y.astype(float).tolist()])
            keep(f"{name} log", got, np.max(np.abs(got - exact)) / eps, 8)
    else:
        raise SystemExit(f"no group {group!r}")

    print(json.dumps({"checks": checks, "in_force": policy.in_force()}))


def _norm(a) -> float:
    import numpy as np

    a = np.asarray(a, dtype=np.float64)
    return float(np.sqrt(np.sum(a * a)))


# -- the parent -------------------------------------------------------------


def _cpu() -> dict:
    try:
        info = Path("/proc/cpuinfo").read_text()
    except OSError:
        return {"model": "unknown", "family": "", "model_number": "", "flags": []}
    lines = info.splitlines()

    def field(name):
        return next(
            (
                line.split(":", 1)[1].strip()
                for line in lines
                if line.split(":")[0].strip() == name
            ),
            "",
        )

    return {
        "model": field("model name"),
        "family": field("cpu family"),
        "model_number": field("model"),
        "flags": field("flags").split(),
    }


def _run(args) -> None:
    policy = _policy()
    base = {k: v for k, v in os.environ.items() if k not in VARIABLES}
    found = {"cpu": _cpu(), "pythons": {}, "results": []}
    for entry in args.python:
        label, python = entry.split("=", 1)
        versions = subprocess.run(
            [
                python,
                "-c",
                "import json, numpy; v = {'numpy': numpy.__version__}\n"
                "try:\n import scipy; v['scipy'] = scipy.__version__\nexcept ImportError: pass\n"
                "print(json.dumps(v))",
            ],
            capture_output=True,
            text=True,
            env=base,
        )
        found["pythons"][label] = json.loads(versions.stdout or "{}")
        for config, (kernel, capped, l2) in CONFIGS.items():
            env = dict(base, OPENBLAS_NUM_THREADS="1")
            if kernel:
                env["OPENBLAS_CORETYPE"] = kernel
            if l2:
                env["OPENBLAS_L2_SIZE"] = l2
            if capped:
                env["NPY_DISABLE_CPU_FEATURES"] = policy.POLICY[
                    "NPY_DISABLE_CPU_FEATURES"
                ]
            for group in GROUPS:
                done = subprocess.run(
                    [python, __file__, "child", group],
                    capture_output=True,
                    text=True,
                    env=env,
                    timeout=600,
                )
                row = {"python": label, "config": config, "group": group}
                if done.returncode < 0:
                    row["status"] = "died"
                    row["signal"] = signal.Signals(-done.returncode).name
                elif done.returncode != 0:
                    row["status"] = "error"
                else:
                    out = json.loads(done.stdout.strip().splitlines()[-1])
                    row["checks"] = out["checks"]
                    row["in_force"] = out["in_force"]
                    row["status"] = (
                        "ok"
                        if all(c["ok"] for c in out["checks"].values())
                        else "wrong"
                    )
                if done.stderr.strip():
                    row["stderr"] = done.stderr.strip()[-2000:]
                found["results"].append(row)
                print(
                    f"{label:7} {config:20} {group:7} {row['status']}"
                    + (f" {row.get('signal', '')}" if row["status"] == "died" else ""),
                    flush=True,
                )
    Path(args.out).write_text(json.dumps(found, indent=1))


def _arch(flags: list[str]) -> str:
    if "avx512_fp16" in flags:
        return "AVX-512 (FP16)"
    if "avx512f" in flags:
        return "AVX-512"
    if "avx2" in flags:
        return "AVX2"
    return "no AVX2"


def _summary(args) -> None:
    probes = [json.loads(p.read_text()) for p in sorted(Path(args.dir).rglob("*.json"))]
    lines = ["# Numeric probe", "", f"{len(probes)} probes.", "", "## CPUs", ""]
    cpus: dict[str, int] = {}
    for probe in probes:
        key = f"{probe['cpu']['model']} (family {probe['cpu']['family']} model {probe['cpu']['model_number']}, {_arch(probe['cpu']['flags'])})"
        cpus[key] = cpus.get(key, 0) + 1
    lines += [f"- {cpu}: {n}" for cpu, n in sorted(cpus.items())]
    for label in sorted({p for probe in probes for p in probe["pythons"]}):
        version = next(
            probe["pythons"][label] for probe in probes if label in probe["pythons"]
        )
        kernels = sorted(
            {
                f"{b['version']} {b['kernel']}"
                for probe in probes
                for r in probe["results"]
                if r["python"] == label and r["config"] == "auto" and "in_force" in r
                for b in r["in_force"]["blas"]
            }
        )
        lines += [
            "",
            f"## {label}: {version}; OpenBLAS picks: {', '.join(kernels)}",
            "",
            "| configuration | group | CPUs clean | wrong | died | bytes across CPUs |",
            "|---|---|---|---|---|---|",
        ]
        for config in CONFIGS:
            for group in GROUPS:
                rows = [
                    (probe["cpu"]["model"], r)
                    for probe in probes
                    for r in probe["results"]
                    if r["python"] == label
                    and r["config"] == config
                    and r["group"] == group
                ]
                clean = {m for m, r in rows if r["status"] == "ok"}
                wrong = {m for m, r in rows if r["status"] == "wrong"}
                died = {
                    f"{m} ({r.get('signal', r['status'])})"
                    for m, r in rows
                    if r["status"] in ("died", "error")
                }
                hashes: dict[str, set] = {}
                for model, r in rows:
                    for name, check in r.get("checks", {}).items():
                        hashes.setdefault(name, set()).add((model, check["sha256"]))
                differ = sorted(
                    n for n, seen in hashes.items() if len({h for _, h in seen}) > 1
                )
                same = "all equal" if not differ else "differ: " + ", ".join(differ)
                lines.append(
                    f"| {config} | {group} | {len(clean)} | {', '.join(sorted(wrong)) or '-'} | {', '.join(sorted(died)) or '-'} | {same} |"
                )
    text = "\n".join(lines) + "\n"
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
            out.write(text)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--python", action="append", required=True, metavar="NAME=PATH")
    run.add_argument("--out", required=True)
    child = commands.add_parser("child")
    child.add_argument("group", choices=GROUPS)
    summary = commands.add_parser("summary")
    summary.add_argument("dir")
    args = parser.parse_args()
    if args.command == "child":
        _child(args.group)
    elif args.command == "run":
        _run(args)
    else:
        _summary(args)


if __name__ == "__main__":
    sys.exit(main())
