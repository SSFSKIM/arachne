"""The numeric policy: one arithmetic for NumPy and BLAS on every x86_64 host.

What a render computes with NumPy depends on the CPU it runs on. NumPy picks
its vectorised loops per CPU feature at import, and AVX-512's loops move the
last bits of ``exp`` and of products. OpenBLAS, which NumPy's matrix products
call, picks a kernel per CPU, and with it the order of a product's sums. The
same scene then draws frames that differ in their last bits from one host
family to another. The policy fixes all three, unless the caller has set them:

- NumPy's CPU features are capped below AVX-512 (:data:`NUMPY_DISABLED`),
  a set every x86_64 host family production and the gate run on supports;
- OpenBLAS runs one kernel (:data:`OPENBLAS_KERNEL`) whatever the CPU,
  blocked as on every host (:data:`OPENBLAS_L2_SIZE`);
- BLAS runs one thread (:data:`BLAS_THREADS`), so a product's sums are not
  split by thread count.

The policy is set through the environment that NumPy and OpenBLAS read when
they load, so it must come before NumPy is first imported: importing this
module runs :func:`bootstrap`, and its import is the first statement of
``arachne/__init__.py``, which every entry point (the ``arachne`` command,
``python -m arachne``, an import) runs before anything imports NumPy.
Forked render workers inherit the loaded libraries and their state. A
variable the caller set, even to an empty string, is left as it is.

The kernel needs AVX2 and FMA. On an x86_64 CPU without them, or whose
features cannot be read, no OpenBLAS variable is set (OpenBLAS picks its
own kernel, as without Arachne) and the difference is reported.

On a CPU that is not x86_64 (arm64 included) the policy does nothing: it
sets no variable, and :func:`in_force` reports no policy. These values are
x86_64's, and an arm64 build has neither the features nor the kernels they
name.

A process that imported NumPy before Arachne is too late for the policy:
the bootstrap then sets nothing (the environment would claim an arithmetic
the process does not run), and each render records the arithmetic actually
in force (:func:`at_render`), with a ``render.numeric_policy`` finding when
it differs from the policy's.

The policy names an arithmetic; a CPU attests that it computes it
(:func:`attestation`). Fixed inputs, products of the shapes a render makes
and of inner dimensions past 299, and ``exp`` and ``log``, are computed
under the policy and their bytes' digests compared with those pinned here
(:data:`ATTESTED`), which hosts of several families computed alike. A host
of a family never measured attests itself the first time it renders. A run
whose frames count (a gate, a reading of record, an identity proof) sets
``ARACHNE_NUMERIC_IDENTITY=1`` (:data:`IDENTITY`): its renders then refuse
to start under any difference from the policy or its digests. Elsewhere a
render warns, with a ``render.numeric_policy`` finding.

This module imports nothing but the standard library until asked what is
in force, so that importing it never loads NumPy.
"""

from __future__ import annotations

__all__ = [
    "BLAS_THREADS",
    "NUMPY_DISABLED",
    "OPENBLAS_KERNEL",
    "OPENBLAS_L2_SIZE",
    "ATTESTED",
    "IDENTITY",
    "POLICY",
    "NumericIdentityError",
    "applies",
    "at_render",
    "attestation",
    "bootstrap",
    "in_force",
]

import copy
import hashlib
import os
import platform
import sys
import threading
import time
from typing import Any

#: NumPy's CPU features the policy turns off: every AVX-512 group NumPy
#: 2.4 and 2.5 dispatch to (X86_V4 is AVX-512 F/CD/VL/BW/DQ; AVX512_SPR
#: adds FP16). With them off, ``exp`` and ``log`` computed the same bytes
#: on Zen 3, Zen 4, Zen 5 and Granite Rapids hosts; with them on, not.
#: NumPy ignores a name the CPU lacks.
NUMPY_DISABLED = ("X86_V4", "AVX512_ICL", "AVX512_SPR")

#: The one OpenBLAS kernel: AVX2 and FMA, which every host family has.
#: SkylakeX's dies of an illegal instruction on a host without AVX-512,
#: since OpenBLAS runs a forced kernel without checking the CPU.
OPENBLAS_KERNEL = "Haswell"

#: The L2 size, in KB, OpenBLAS is told. From 0.3.34 (NumPy 2.5.2 on)
#: OpenBLAS blocks every kernel, a forced one included, for a host that
#: reports a 1 MB L2 and AVX-512 (Zen 4 and 5) as it does for none other:
#: the Haswell kernel then overruns its stack at an inner dimension past
#: about 300, and the bits of deeper products differ (OpenBLAS issues #6287,
#: #6026 and #6021; fixed on its develop branch by #6213, in no release).
#: Told 2 MB, it blocks as everywhere; on other hosts and earlier releases
#: nothing changes. Drop this once NumPy's bundled OpenBLAS carries #6213,
#: after the kernel probe is run again on it.
OPENBLAS_L2_SIZE = 2048

#: BLAS threads.
BLAS_THREADS = 1

#: The policy as the environment carries it: the variable, its value.
POLICY: dict[str, str] = {
    "NPY_DISABLE_CPU_FEATURES": " ".join(NUMPY_DISABLED),
    "OPENBLAS_CORETYPE": OPENBLAS_KERNEL,
    "OPENBLAS_L2_SIZE": str(OPENBLAS_L2_SIZE),
    "OPENBLAS_NUM_THREADS": str(BLAS_THREADS),
}

#: The environment variable a run whose frames count sets to ``1``: its
#: renders refuse to start unless the policy holds and this CPU computes
#: the pinned digests.
IDENTITY = "ARACHNE_NUMERIC_IDENTITY"

#: The digests, per group of :func:`digests`, of what the policy computes:
#: computed alike on Zen 3, Zen 4 and Zen 5 hosts under NumPy 2.4.1, 2.5.1,
#: 2.5.4 and 2.5.5 (whose groups' operations also computed alike on a
#: Granite Rapids host). A change of the groups or the policy re-pins them,
#: from hosts of several families, never from one.
ATTESTED: dict[str, str] = {
    "float64 products": "feff7b40b21acd45a5f5ec2c977108e31703989115a76f5e988e0808199e022e",
    "float64 deep products": "44d854fd3052ec228506714a6f73c35d0c91290e53291a6cbc8d0fa156599c46",
    "float64 exp": "5ed7f5fe3edf4754eca87dc007344d7411bb532370cdc3ae067bfa8adb501394",
    "float64 log": "713945ca7ccc59c9744287bdaace588d151ef5284b07451257bed4d3f628bc4b",
    "float32 products": "8a30d7a293264f6207a52174330738a0ae275b15cd7c870f35c628afccbdc490",
    "float32 deep products": "0d4efdf1b87b996dbcbcebedcfa1bbb842df73429f2a09e623d9f9789049087b",
    "float32 exp": "1bb19047ffb2504e2b2df9013153d548089960f648e7162fbfede06a26d3189b",
    "float32 log": "c61c1b42570055e20a9233424f8e2cafa29808512e6ecc6284f2b0d49c554525",
}


class NumericIdentityError(RuntimeError):
    """A run whose frames count (:data:`IDENTITY`) would render under an
    arithmetic other than the policy's.
    """


#: What :func:`bootstrap` found and did, in this process (:func:`_plan`).
BOOTSTRAP: dict[str, Any] = {}

#: The groups of :func:`digests` that run only where OpenBLAS's L2 setting
#: is known to keep its blocking the policy's (:func:`_l2_safe`).
DEEP_GROUPS = ("float64 deep products", "float32 deep products")


def applies() -> bool:
    """Whether this CPU is x86_64, the one the policy's values name."""
    return platform.machine().lower() in ("x86_64", "amd64")


def _numpy_loaded() -> bool:
    return "numpy" in sys.modules or "numpy._core._multiarray_umath" in sys.modules


def _capable(host: dict[str, Any]) -> str | None:
    """Why ``host`` cannot run the policy's kernel (AVX2 and FMA), or
    ``None`` when it can.
    """
    if not host["known"]:
        return "this CPU's features could not be read, and the policy's kernel needs AVX2 and FMA"
    missing = [name.upper() for name in ("avx2", "fma") if name not in host["flags"]]
    if missing:
        return (
            f"this CPU lacks {' and '.join(missing)}, which the policy's kernel needs"
        )
    return None


def _affected(host: dict[str, Any]) -> bool:
    """Whether OpenBLAS 0.3.34 reblocks every kernel on ``host`` unless told
    a 2 MB L2 (:data:`OPENBLAS_L2_SIZE`): an AMD CPU with AVX-512.
    """
    return host["vendor"] == "AuthenticAMD" and "avx512f" in host["flags"]


def _plan(
    environ: Any, *, applies: bool, numpy_loaded: bool, host: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, str]]:
    """What the bootstrap records, and the variables it sets, in a process
    whose environment is ``environ``.

    The record: ``applies``, whether the policy is x86_64's to set here;
    ``numpy_loaded``, whether NumPy was imported before it; ``set``, the
    variables it sets; ``caller``, the policy's variables the caller had
    set, with their values; ``capable`` and ``reason``, whether the CPU runs
    the policy's kernel and why not (``None`` where no policy applies);
    ``affected``, whether OpenBLAS 0.3.34 reblocks on it; and ``l2``, the
    L2 size OpenBLAS reads as it loads: ``None`` when it reads the CPU's,
    ``"unknown"`` when it loaded before.

    Nothing is set once NumPy is loaded (the environment would claim an
    arithmetic the process does not run), and no OpenBLAS variable on a CPU
    that cannot run the kernel: OpenBLAS then picks its own, as it would
    without Arachne, and the difference is reported.
    """
    caller = {name: environ[name] for name in POLICY if name in environ}
    record: dict[str, Any] = {
        "applies": applies,
        "numpy_loaded": numpy_loaded,
        "set": [],
        "caller": caller,
        "capable": None,
        "reason": None,
        "affected": applies and _affected(host),
    }
    setting: dict[str, str] = {}
    if applies:
        record["reason"] = _capable(host)
        record["capable"] = record["reason"] is None
        if not numpy_loaded:
            for name, value in POLICY.items():
                if name in caller:
                    continue
                if name.startswith("OPENBLAS_") and not record["capable"]:
                    continue
                setting[name] = value
    record["set"] = list(setting)
    record["l2"] = (
        "unknown"
        if numpy_loaded
        else {**caller, **setting}.get(
            "OPENBLAS_L2_SIZE", environ.get("OPENBLAS_L2_SIZE")
        )
    )
    return record, setting


def bootstrap() -> None:
    """Set the policy's variables the caller has not set, before NumPy
    loads (:func:`_plan`). Runs once per process.
    """
    if BOOTSTRAP:
        return
    on_x86 = applies()
    record, setting = _plan(
        os.environ,
        applies=on_x86,
        numpy_loaded=_numpy_loaded(),
        host=_host() if on_x86 else _NO_HOST,
    )
    os.environ.update(setting)
    BOOTSTRAP.update(record)


def _avx512_in_use(
    baseline: list[str], dispatch: list[str], features: dict[str, bool]
) -> list[str]:
    """The AVX-512 targets NumPy runs: those it was built for, whatever
    the environment says, and those it dispatches to that are on together
    with the AVX-512 foundation they extend (``X86_V4`` from NumPy 2.4,
    ``AVX512F`` before), so that a NumPy that knows the cap by other names
    is caught too.
    """

    def wide(name: str) -> bool:
        return name == "X86_V4" or name.startswith("AVX512")

    built = [name for name in baseline if wide(name)]
    base = "X86_V4" if "X86_V4" in dispatch or "X86_V4" in baseline else "AVX512F"
    if base not in baseline and not features.get(base):
        return built
    return built + [
        name
        for name in dispatch
        if wide(name) and features.get(name) and name not in built
    ]


def _assess(
    record: dict[str, Any], numpy_info: dict[str, Any], blas: list[dict[str, Any]]
) -> list[tuple[str, bool]]:
    """How what is in force differs from the policy, each difference with
    whether the caller chose it (set the variable it comes from), from the
    bootstrap's ``record``, NumPy's AVX-512 targets in use and the loaded
    OpenBLAS libraries.
    """
    caller = record["caller"]
    found: list[tuple[str, bool]] = []
    if record.get("capable") is False:
        found.append((f"OpenBLAS picks its own kernel: {record['reason']}", False))
    if numpy_info["avx512"]:
        chosen = "NPY_DISABLE_CPU_FEATURES" in caller
        found.append(("NumPy uses " + ", ".join(numpy_info["avx512"]), chosen))
    if not blas:
        found.append(("no OpenBLAS is loaded", False))
    for library in blas:
        name = os.path.basename(library["path"])
        if (library["kernel"] or "").lower() != OPENBLAS_KERNEL.lower():
            chosen = "OPENBLAS_CORETYPE" in caller
            found.append((f"{name} runs the {library['kernel']} kernel", chosen))
        if library["threads"] != BLAS_THREADS:
            chosen = "OPENBLAS_NUM_THREADS" in caller
            found.append((f"{name} runs {library['threads']} threads", chosen))
    l2 = record.get("l2")
    if l2 == "unknown":
        if record.get("affected"):
            found.append(
                ("OpenBLAS's L2 setting is unknown: it loaded before Arachne", False)
            )
    elif l2 != str(OPENBLAS_L2_SIZE):
        said = (
            f"OpenBLAS is told an L2 of {l2} KB"
            if l2
            else "OpenBLAS reads the CPU's L2 size"
        )
        found.append((said, "OPENBLAS_L2_SIZE" in caller))
    return found


def in_force() -> dict[str, Any]:
    """The arithmetic this process runs, as the loaded libraries report it,
    and how it differs from the policy. A snapshot: the caller may change
    it freely.

    - ``machine``: the CPU architecture.
    - ``policy``: the policy's variables and values, or ``None`` where it
      does not apply (not x86_64).
    - ``bootstrap``: what the bootstrap found and did (:func:`_plan`).
    - ``numpy``: its ``version``; ``baseline``, the features it was built
      for; ``enabled``, the dispatched features it has on; ``avx512``, the
      AVX-512 targets it runs (:func:`_avx512_in_use`).
    - ``blas``: each OpenBLAS loaded in the process (NumPy's, and SciPy's
      once SciPy's linear algebra is imported): ``path``, ``version``,
      ``kernel`` and ``threads``, from OpenBLAS's own functions.
    - ``openblas_l2_size``: the L2 size OpenBLAS read as it loaded, which it
      reports through no function: the setting the bootstrap left in effect
      (``None``: the CPU's; ``"unknown"``: it loaded before Arachne).
    - ``attestation``: whether this CPU computes the policy's pinned
      digests (:func:`attestation`); run once per process, and only while
      the rest of the policy holds.
    - ``differences``: how what is in force differs from the policy, one
      line each, a digest this CPU computes otherwise included; empty when
      it holds, or where no policy applies. ``unexpected``: those the
      caller did not choose by setting a variable.

    Imports NumPy.
    """
    import numpy
    from numpy._core import _multiarray_umath as umath

    record = copy.deepcopy(BOOTSTRAP)
    features = umath.__cpu_features__
    baseline = list(umath.__cpu_baseline__)
    dispatch = list(umath.__cpu_dispatch__)
    avx512 = _avx512_in_use(baseline, dispatch, features)
    blas = _openblas()
    policy = dict(POLICY) if applies() else None
    found = _assess(record, {"avx512": avx512}, blas) if policy is not None else []
    if policy is None:
        attested: dict[str, Any] = {
            "status": "skipped",
            "reason": f"no policy on {platform.machine()}",
        }
    elif found:
        attested = {"status": "skipped", "reason": "the policy does not hold"}
    else:
        attested = attestation()
        found += [
            (
                f"on {attested['cpu']}, {group} computes other bytes than the policy's",
                False,
            )
            for group in attested["differ"]
        ]
        found += [
            (
                f"on {attested['cpu']}, {group} was not run: OpenBLAS's L2 is not known to be safe",
                False,
            )
            for group in attested["not_run"]
        ]
    return {
        "machine": platform.machine(),
        "policy": policy,
        "bootstrap": record,
        "numpy": {
            "version": numpy.__version__,
            "baseline": baseline,
            "enabled": [name for name in dispatch if features.get(name)],
            "avx512": avx512,
        },
        "blas": blas,
        "openblas_l2_size": record.get("l2"),
        "attestation": attested,
        "differences": [text for text, _ in found],
        "unexpected": [text for text, chosen in found if not chosen],
    }


def at_render() -> dict[str, Any]:
    """What a render records of its arithmetic (:func:`in_force`).

    When what is in force differs from the policy: in a run whose frames
    count (:data:`IDENTITY`), :class:`NumericIdentityError`, whatever the
    cause; elsewhere, a ``render.numeric_policy`` finding, once per process,
    for every difference the caller did not choose (NumPy loaded first, a
    CPU that cannot run the kernel or computes other digests, a library
    the policy did not reach). A difference the caller chose (a variable it
    set) is not reported outside such a run.
    """
    found = in_force()
    differences = found["differences"]
    if not differences:
        return found
    if os.environ.get(IDENTITY) == "1":
        raise NumericIdentityError(
            f"{IDENTITY} is set, and the numeric policy does not hold: "
            + "; ".join(differences)
        )
    if found["unexpected"]:
        from .frame_ir.lint import raise_finding

        lead = (
            "NumPy was imported before Arachne, so the numeric policy is not in force"
            if found["bootstrap"].get("numpy_loaded")
            else "The numeric policy does not hold"
        )
        raise_finding(
            "render.numeric_policy",
            "numpy",
            f"{lead} ({'; '.join(found['unexpected'])}): frames may differ in"
            " their last bits from those of another CPU family",
        )
    return found


def unattested(found: dict[str, Any]) -> str | None:
    """Why the arithmetic ``found`` (:func:`in_force`) is not the policy's,
    with the CPU, the libraries' versions and the groups whose digests
    differ, as one message; ``None`` when nothing the caller did not choose
    differs.
    """
    if not found["unexpected"]:
        return None
    attested = found["attestation"]
    cpu = attested.get("cpu") or _cpu()
    libraries = ", ".join(
        f"OpenBLAS {library['version']} ({os.path.basename(library['path'])})"
        for library in found["blas"]
    )
    said = (
        f"the numeric policy does not hold on {cpu}: {'; '.join(found['unexpected'])}"
        f" (NumPy {found['numpy']['version']}, {libraries or 'no OpenBLAS'})"
    )
    if attested.get("differ"):
        said += "; groups computing other bytes: " + ", ".join(attested["differ"])
    return said


#: This process's :func:`attestation`, once made, and the lock its first
#: making holds.
_attested: dict[str, Any] | None = None
_attesting = threading.Lock()


def _l2_safe() -> bool:
    """Whether OpenBLAS's L2 setting keeps its blocking the policy's: told
    the policy's size, or on a CPU it does not reblock on.
    """
    return BOOTSTRAP.get("l2") == str(OPENBLAS_L2_SIZE) or not _affected(_host())


def attestation() -> dict[str, Any]:
    """Whether this CPU computes, under the policy, the bytes the policy's
    hosts computed: each group of :func:`digests` against :data:`ATTESTED`.

    ``status`` is ``match``, ``mismatch``, ``unpinned`` (a group with no
    pin) or ``incomplete`` (groups not run); ``cpu``, the CPU's model;
    ``groups``, the digests computed; ``differ``, the groups whose digest
    is not the pinned one; ``not_run``, the deep products where OpenBLAS's
    L2 setting is not known to be safe (:func:`_l2_safe`), which on such a
    CPU can fault; ``seconds``, what computing them took. Made once per
    process, by whichever thread asks first (forked workers inherit it);
    each caller gets its own copy. Imports NumPy.
    """
    global _attested
    with _attesting:
        if _attested is None:
            deep = _l2_safe()
            start = time.perf_counter()
            computed = digests(deep=deep)
            seconds = time.perf_counter() - start
            differ = [g for g, digest in computed.items() if ATTESTED.get(g) != digest]
            unpinned = [g for g in computed if g not in ATTESTED]
            not_run = [] if deep else list(DEEP_GROUPS)
            status = (
                "unpinned"
                if unpinned
                else "mismatch"
                if differ
                else "incomplete"
                if not_run
                else "match"
            )
            _attested = {
                "status": status,
                "cpu": _cpu(),
                "groups": computed,
                "differ": differ,
                "not_run": not_run,
                "seconds": round(seconds, 4),
            }
        return copy.deepcopy(_attested)


def digests(deep: bool = True) -> dict[str, str]:
    """The sha256 of what each group computes from fixed inputs: products in
    double and single precision of the shapes a render makes (points by a
    3x3 or a 4x4, a matrix by a vector) and of inner dimensions past 299,
    where OpenBLAS's blocking matters; and ``exp`` and ``log``, whose
    vectorised loops NumPy picks per CPU feature. The inputs are made with
    integer arithmetic and exact scalings, the same on every CPU. Without
    ``deep``, the deep products (:data:`DEEP_GROUPS`) are left out.
    """
    import numpy as np

    def values(count: int, salt: int) -> Any:
        """``count`` values in [-0.5, 0.5), exactly, from a hash of their
        index.
        """
        index = np.arange(count, dtype=np.uint64)
        mixed = (index * np.uint64(2654435761) + np.uint64(salt)) % np.uint64(2**32)
        return mixed.astype(np.float64) / 2.0**32 - 0.5

    def digest(*results: Any) -> str:
        sha = hashlib.sha256()
        for result in results:
            sha.update(np.ascontiguousarray(result).tobytes())
        return sha.hexdigest()

    def products(dtype: Any, shapes: tuple[tuple[int, int, int], ...]) -> str:
        found = []
        for salt, (m, k, n) in enumerate(shapes):
            a = values(m * k, 2 * salt).reshape(m, k).astype(dtype)
            b = values(k * n, 2 * salt + 1).reshape(k, n).astype(dtype)
            found.append(a @ b)
        return digest(*found)

    small = ((1000, 3, 3), (4, 4, 4), (1000, 4, 4), (300, 200, 1))
    deeper = ((300, 401, 300), (64, 512, 64))
    x = values(4096, 7)
    found = {}
    for dtype in (np.float64, np.float32):
        name = np.dtype(dtype).name
        found[f"{name} products"] = products(dtype, small)
        if deep:
            found[f"{name} deep products"] = products(dtype, deeper)
        found[f"{name} exp"] = digest(np.exp((x * 40).astype(dtype)))
        found[f"{name} log"] = digest(np.log(((x + 0.5001) * 50).astype(dtype)))
    return found


def _cpu() -> str:
    """The CPU's model, as the system names it."""
    return str(_host()["model"])


#: A host whose features are not read: where no policy applies.
_NO_HOST: dict[str, Any] = {"model": "", "vendor": "", "flags": [], "known": False}

#: The flags the policy reads.
_FLAGS = ("avx2", "fma", "avx512f")

#: This process's :func:`_host`, once read.
_host_info: dict[str, Any] | None = None


def _host() -> dict[str, Any]:
    """The CPU: its ``model``, ``vendor``, the ``flags`` of :data:`_FLAGS`
    it has, and whether they were ``known``. Read once, as the policy is
    set, since a file opened while a scene runs is one of its inputs:
    ``/proc/cpuinfo`` on Linux (whose flags are those the kernel lets
    programs use), the system's own answers on macOS.
    """
    global _host_info
    if _host_info is None:
        _host_info = _read_host()
    return _host_info


def _read_host() -> dict[str, Any]:
    found: dict[str, Any] = {
        "model": platform.machine(),
        "vendor": "",
        "flags": [],
        "known": False,
    }
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo") as info:
                fields: dict[str, str] = {}
                for line in info:
                    if not line.strip():
                        break
                    key, _, value = line.partition(":")
                    fields[key.strip()] = value.strip()
        except OSError:
            return found
        flags = fields.get("flags", "").split()
        found.update(
            model=fields.get("model name", found["model"]),
            vendor=fields.get("vendor_id", ""),
            flags=[name for name in _FLAGS if name in flags],
            known="flags" in fields,
        )
    elif sys.platform == "darwin":
        brand = _sysctl("machdep.cpu.brand_string")
        found["model"] = brand or platform.processor() or found["model"]
        if applies():
            names = {
                "avx2": "hw.optional.avx2_0",
                "fma": "hw.optional.fma",
                "avx512f": "hw.optional.avx512f",
            }
            have = {flag: _sysctl(name, number=True) for flag, name in names.items()}
            found.update(
                vendor=_sysctl("machdep.cpu.vendor") or "",
                flags=[flag for flag, on in have.items() if on],
                known=have["avx2"] is not None and have["fma"] is not None,
            )
    return found


def _sysctl(name: str, number: bool = False) -> Any:
    """macOS's ``sysctlbyname(name)``: a string, or with ``number`` an
    integer; ``None`` when it has no such name.
    """
    import ctypes

    system = ctypes.CDLL(
        "/usr/lib/libSystem.B.dylib", mode=os.RTLD_NOLOAD | os.RTLD_LAZY
    )
    size = ctypes.c_size_t(0)
    if system.sysctlbyname(name.encode(), None, ctypes.byref(size), None, 0) != 0:
        return None
    buffer = ctypes.create_string_buffer(size.value)
    if system.sysctlbyname(name.encode(), buffer, ctypes.byref(size), None, 0) != 0:
        return None
    if number:
        return int.from_bytes(buffer.raw[: size.value], "little")
    return buffer.value.decode(errors="replace")


def _openblas() -> list[dict[str, Any]]:
    """Each OpenBLAS library loaded in this process, as it reports itself."""
    import ctypes

    found = []
    for path in _loaded_libraries():
        if "openblas" not in os.path.basename(path).lower():
            continue
        try:
            # Only a library already loaded: never load one to ask it.
            library = ctypes.CDLL(path, mode=os.RTLD_NOLOAD | os.RTLD_LAZY)
        except OSError:
            continue
        config = _call(library, "openblas_get_config", ctypes.c_char_p)
        kernel = _call(library, "openblas_get_corename", ctypes.c_char_p)
        threads = _call(library, "openblas_get_num_threads", ctypes.c_int)
        if config is None and kernel is None:
            continue
        words = config.decode().split() if config else []
        found.append(
            {
                "path": path,
                "version": words[1] if len(words) > 1 else None,
                "kernel": kernel.decode() if kernel else None,
                "threads": threads,
            }
        )
    return found


def _call(library: Any, name: str, restype: Any) -> Any:
    """``name`` called in ``library`` with no argument, under any of the
    symbol names OpenBLAS builds give it (SciPy's are prefixed and, for
    64-bit integers, suffixed); ``None`` if it has none of them.
    """
    for prefix in ("", "scipy_"):
        for suffix in ("", "64_", "_64"):
            function = getattr(library, f"{prefix}{name}{suffix}", None)
            if function is not None:
                function.restype = restype
                function.argtypes = []
                return function()
    return None


def _loaded_libraries() -> list[str]:
    """The shared libraries loaded in this process, by path (Linux and
    macOS; none elsewhere), as the dynamic loader lists them: no file is
    opened, since one opened while a scene runs is one of its inputs.
    """
    import ctypes

    if sys.platform.startswith("linux"):

        class Info(ctypes.Structure):
            _fields_ = [
                ("addr", ctypes.c_void_p),
                ("name", ctypes.c_char_p),
                ("phdr", ctypes.c_void_p),
                ("phnum", ctypes.c_uint16),
            ]

        paths: list[str] = []

        def visit(info: Any, size: int, data: Any) -> int:
            name = info.contents.name
            if name:
                path = os.fsdecode(name)
                if path.startswith("/") and path not in paths:
                    paths.append(path)
            return 0

        visitor = ctypes.CFUNCTYPE(
            ctypes.c_int, ctypes.POINTER(Info), ctypes.c_size_t, ctypes.c_void_p
        )(visit)
        try:
            ctypes.CDLL(None).dl_iterate_phdr(visitor, None)
        except (AttributeError, OSError):
            return []
        return paths
    if sys.platform == "darwin":
        system = ctypes.CDLL(
            "/usr/lib/libSystem.B.dylib", mode=os.RTLD_NOLOAD | os.RTLD_LAZY
        )
        system._dyld_image_count.restype = ctypes.c_uint32
        system._dyld_get_image_name.restype = ctypes.c_char_p
        system._dyld_get_image_name.argtypes = [ctypes.c_uint32]
        return [
            system._dyld_get_image_name(index).decode()
            for index in range(system._dyld_image_count())
        ]
    return []


bootstrap()
