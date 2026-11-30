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

import hashlib
import os
import platform
import sys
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


#: What :func:`bootstrap` found and did, in this process: ``applies``,
#: whether the policy is x86_64's to set here; ``numpy_loaded``, whether
#: NumPy was imported before it; ``set``, the variables it set; ``caller``,
#: the policy's variables the caller had set, with their values.
BOOTSTRAP: dict[str, Any] = {}


def applies() -> bool:
    """Whether this CPU is x86_64, the one the policy's values name."""
    return platform.machine().lower() in ("x86_64", "amd64")


def _numpy_loaded() -> bool:
    return "numpy" in sys.modules or "numpy._core._multiarray_umath" in sys.modules


def bootstrap() -> None:
    """Set the policy's variables the caller has not set, before NumPy
    loads; on another CPU than x86_64, or once NumPy is loaded, set none.
    Runs once per process.
    """
    if BOOTSTRAP:
        return
    found: dict[str, Any] = {
        "applies": applies(),
        "numpy_loaded": _numpy_loaded(),
        "set": [],
        "caller": {name: os.environ[name] for name in POLICY if name in os.environ},
    }
    if found["applies"] and not found["numpy_loaded"]:
        for name, value in POLICY.items():
            if name not in os.environ:
                os.environ[name] = value
                found["set"].append(name)
    BOOTSTRAP.update(found)
    if found["applies"]:
        _cpu()


def in_force() -> dict[str, Any]:
    """The arithmetic this process runs, as the loaded libraries report it,
    and how it differs from the policy.

    - ``machine``: the CPU architecture.
    - ``policy``: the policy's variables and values, or ``None`` where it
      does not apply (not x86_64).
    - ``bootstrap``: what the bootstrap found and did (:data:`BOOTSTRAP`).
    - ``numpy``: its ``version``; ``baseline``, the features it was built
      for; ``enabled``, the dispatched features it uses; ``disabled``,
      those the policy turns off that it still uses (none, when it holds).
    - ``blas``: each OpenBLAS loaded in the process (NumPy's, and SciPy's
      once SciPy's linear algebra is imported): ``path``, ``version``,
      ``kernel`` and ``threads``, from OpenBLAS's own functions.
    - ``openblas_l2_size``: the L2 size OpenBLAS is told, which it reports
      through no function: read from the environment, which OpenBLAS read
      as it loaded. ``None`` when unset (it reads the CPU's).
    - ``attestation``: whether this CPU computes the policy's pinned
      digests (:func:`attestation`); run once per process, and only while
      the rest of the policy holds.
    - ``differences``: how what is in force differs from the policy, one
      line each, a digest this CPU computes otherwise included; empty when
      it holds, or where no policy applies.

    Imports NumPy.
    """
    import numpy
    from numpy._core import _multiarray_umath as umath

    features = umath.__cpu_features__
    enabled = [name for name in umath.__cpu_dispatch__ if features.get(name)]
    still = [name for name in NUMPY_DISABLED if features.get(name)]
    blas = _openblas()
    policy = dict(POLICY) if applies() else None
    differences: list[str] = []
    if policy is not None:
        if still:
            differences.append("NumPy uses " + ", ".join(still))
        if not blas:
            differences.append("no OpenBLAS is loaded")
        for library in blas:
            name = os.path.basename(library["path"])
            if (library["kernel"] or "").lower() != OPENBLAS_KERNEL.lower():
                differences.append(f"{name} runs the {library['kernel']} kernel")
            if library["threads"] != BLAS_THREADS:
                differences.append(f"{name} runs {library['threads']} threads")
        if os.environ.get("OPENBLAS_L2_SIZE") != str(OPENBLAS_L2_SIZE):
            told = os.environ.get("OPENBLAS_L2_SIZE")
            differences.append(
                f"OpenBLAS is told an L2 of {told} KB"
                if told
                else "OpenBLAS reads the CPU's L2 size"
            )
    if policy is None:
        attested = {"status": "skipped", "reason": f"no policy on {platform.machine()}"}
    elif differences:
        attested = {"status": "skipped", "reason": "the policy does not hold"}
    else:
        attested = attestation()
        differences += [
            f"on {attested['cpu']}, {group} computes other bytes than the policy's"
            for group in attested["differ"]
        ]
    return {
        "machine": platform.machine(),
        "policy": policy,
        "bootstrap": dict(BOOTSTRAP),
        "numpy": {
            "version": numpy.__version__,
            "baseline": list(umath.__cpu_baseline__),
            "enabled": enabled,
            "disabled": still,
        },
        "blas": blas,
        "openblas_l2_size": os.environ.get("OPENBLAS_L2_SIZE"),
        "attestation": attested,
        "differences": differences,
    }


def at_render() -> dict[str, Any]:
    """What a render records of its arithmetic (:func:`in_force`).

    When what is in force differs from the policy: in a run whose frames
    count (:data:`IDENTITY`), :class:`NumericIdentityError`, whatever the
    cause; elsewhere, a ``render.numeric_policy`` finding, once per process,
    when NumPy loaded before the bootstrap or this CPU computes other
    digests. A difference the caller chose (a variable it set) is not
    reported outside such a run.
    """
    found = in_force()
    differences = found["differences"]
    if not differences:
        return found
    said = "; ".join(differences)
    if os.environ.get(IDENTITY) == "1":
        raise NumericIdentityError(
            f"{IDENTITY} is set, and the numeric policy does not hold: {said}"
        )
    from .frame_ir.lint import raise_finding

    if found["bootstrap"].get("numpy_loaded"):
        raise_finding(
            "render.numeric_policy",
            "numpy",
            "NumPy was imported before Arachne, so the numeric policy is not in"
            f" force ({said}): frames may differ in their last bits from those"
            " of another CPU family",
        )
    elif found["attestation"].get("differ"):
        raise_finding(
            "render.numeric_policy",
            "numpy",
            f"This CPU does not compute the numeric policy's arithmetic ({said}):"
            " its frames may differ in their last bits from those of the hosts"
            " that pinned it",
        )
    return found


#: This process's :func:`attestation`, once made.
_attested: dict[str, Any] | None = None


def attestation() -> dict[str, Any]:
    """Whether this CPU computes, under the policy, the bytes the policy's
    hosts computed: each group of :func:`digests` against :data:`ATTESTED`.

    ``status`` is ``match``, ``mismatch`` or ``unpinned`` (a group with no
    pin); ``cpu``, the CPU's model; ``groups``, the digests computed;
    ``differ``, the groups whose digest is not the pinned one; ``seconds``,
    what computing them took. Run once per process (forked workers inherit
    it). Imports NumPy.
    """
    global _attested
    if _attested is not None:
        return _attested
    start = time.perf_counter()
    computed = digests()
    seconds = time.perf_counter() - start
    differ = [g for g, digest in computed.items() if ATTESTED.get(g) != digest]
    unpinned = [g for g in computed if g not in ATTESTED]
    status = "match" if not differ else "unpinned" if unpinned else "mismatch"
    _attested = {
        "status": status,
        "cpu": _cpu(),
        "groups": computed,
        "differ": differ,
        "seconds": round(seconds, 4),
    }
    return _attested


def digests() -> dict[str, str]:
    """The sha256 of what each group computes from fixed inputs: products in
    double and single precision of the shapes a render makes (points by a
    3x3 or a 4x4, a matrix by a vector) and of inner dimensions past 299,
    where OpenBLAS's blocking matters; and ``exp`` and ``log``, whose
    vectorised loops NumPy picks per CPU feature. The inputs are made with
    integer arithmetic and exact scalings, the same on every CPU.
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
    deep = ((300, 401, 300), (64, 512, 64))
    x = values(4096, 7)
    found = {}
    for dtype in (np.float64, np.float32):
        name = np.dtype(dtype).name
        found[f"{name} products"] = products(dtype, small)
        found[f"{name} deep products"] = products(dtype, deep)
        found[f"{name} exp"] = digest(np.exp((x * 40).astype(dtype)))
        found[f"{name} log"] = digest(np.log(((x + 0.5001) * 50).astype(dtype)))
    return found


def _cpu() -> str:
    """The CPU's model, as the system names it: read once, as the policy is
    set, since a file opened while a scene runs is one of its inputs.
    """
    global _cpu_model
    if _cpu_model is None:
        _cpu_model = platform.machine()
        try:
            with open("/proc/cpuinfo") as info:
                for line in info:
                    if line.startswith("model name"):
                        _cpu_model = line.split(":", 1)[1].strip()
                        break
        except OSError:
            _cpu_model = platform.processor() or platform.machine()
    return _cpu_model


#: The CPU's model, once read (:func:`_cpu`).
_cpu_model: str | None = None


def _openblas() -> list[dict[str, Any]]:
    """Each OpenBLAS library loaded in this process, as it reports itself."""
    import ctypes

    found = []
    for path in _loaded_libraries():
        if "openblas" not in os.path.basename(path).lower():
            continue
        try:
            library = ctypes.CDLL(path)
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
        system = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
        system._dyld_image_count.restype = ctypes.c_uint32
        system._dyld_get_image_name.restype = ctypes.c_char_p
        system._dyld_get_image_name.argtypes = [ctypes.c_uint32]
        return [
            system._dyld_get_image_name(index).decode()
            for index in range(system._dyld_image_count())
        ]
    return []


bootstrap()
