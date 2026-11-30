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
Forked render workers inherit the loaded libraries and their state. A variable the caller set, even to an empty
string, is left as it is.

On a CPU that is not x86_64 (arm64 included) the policy does nothing: it
sets no variable, and :func:`in_force` reports no policy. These values are
x86_64's, and an arm64 build has neither the features nor the kernels they
name.

A process that imported NumPy before Arachne is too late for the policy:
the bootstrap then sets nothing (the environment would claim an arithmetic
the process does not run), and each render records the arithmetic actually
in force (:func:`at_render`), with a ``render.numeric_policy`` finding when
it differs from the policy's.

This module imports nothing but the standard library until asked what is
in force, so that importing it never loads NumPy.
"""

from __future__ import annotations

__all__ = [
    "BLAS_THREADS",
    "NUMPY_DISABLED",
    "OPENBLAS_KERNEL",
    "OPENBLAS_L2_SIZE",
    "POLICY",
    "applies",
    "at_render",
    "bootstrap",
    "in_force",
]

import os
import platform
import sys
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
#: about 300, and the bits of deeper products differ. Told 2 MB, it blocks
#: as everywhere; on other hosts and earlier releases nothing changes.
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
    - ``differences``: how what is in force differs from the policy, one
      line each; empty when it holds, or where no policy applies.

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
        "differences": differences,
    }


def at_render() -> dict[str, Any]:
    """What a render records of its arithmetic (:func:`in_force`). Where
    NumPy was loaded before the bootstrap and what is in force differs from
    the policy, a ``render.numeric_policy`` finding says so, once per process.
    """
    found = in_force()
    if found["differences"] and found["bootstrap"].get("numpy_loaded"):
        from .frame_ir.lint import raise_finding

        raise_finding(
            "render.numeric_policy",
            "numpy",
            "NumPy was imported before Arachne, so the numeric policy is not in"
            " force (" + "; ".join(found["differences"]) + "): frames may differ"
            " in their last bits from those of another CPU family",
        )
    return found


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
    macOS; none elsewhere).
    """
    if sys.platform.startswith("linux"):
        paths: list[str] = []
        try:
            with open("/proc/self/maps") as maps:
                for line in maps:
                    fields = line.split(maxsplit=5)
                    if len(fields) == 6 and fields[5].startswith("/"):
                        path = fields[5].strip()
                        if path not in paths:
                            paths.append(path)
        except OSError:
            return []
        return paths
    if sys.platform == "darwin":
        import ctypes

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
