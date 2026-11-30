"""The numeric policy (:mod:`arachne.numeric_policy`) is in force wherever
Arachne runs on x86_64, from the moment NumPy first loads, and nowhere else.

Each test runs a fresh process, since a process loads NumPy once. What is in
force is read from NumPy's own report of its features and from OpenBLAS's
functions, never from the environment variables that asked for it.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from arachne import numeric_policy

#: The policy's variables, which a test's process starts without unless
#: the test sets them.
VARIABLES = tuple(numeric_policy.POLICY)

X86_64 = numeric_policy.applies()

#: Installed in a test's process, ahead of everything else on its path:
#: records, as NumPy finishes its first import, the CPU features NumPy
#: reports enabled and what is in force (``in_force``).
SITECUSTOMIZE = textwrap.dedent(
    """
    import importlib.abc
    import importlib.machinery
    import json
    import os
    import sys


    def _record():
        from numpy._core import _multiarray_umath as umath

        policy = sys.modules.get("arachne.numeric_policy")
        found = {
            "arachne_loading": "arachne" in sys.modules,
            "enabled": [
                name for name in umath.__cpu_dispatch__ if umath.__cpu_features__[name]
            ],
            "in_force": policy.in_force() if policy else None,
        }
        with open(os.environ["NUMERIC_POLICY_RECORD"], "w") as out:
            json.dump(found, out)


    class _AfterNumPy(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "numpy":
                return None
            sys.meta_path.remove(self)
            spec = importlib.machinery.PathFinder.find_spec(name, path)
            execute = spec.loader.exec_module

            def exec_module(module):
                execute(module)
                _record()

            spec.loader.exec_module = exec_module
            return spec


    sys.meta_path.insert(0, _AfterNumPy())
    """
)


def _environment(**settings: str) -> dict[str, str]:
    """This process's environment without the policy's variables, with
    ``settings``.
    """
    env = {k: v for k, v in os.environ.items() if k not in VARIABLES}
    env.update(settings)
    return env


def _run(args: list[str], env: dict[str, str]) -> subprocess.CompletedProcess:
    done = subprocess.run(args, env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    return done


def _python(code: str, **settings: str) -> dict:
    """What ``code`` prints, as JSON, run in a fresh interpreter."""
    done = _run([sys.executable, "-c", textwrap.dedent(code)], _environment(**settings))
    return json.loads(done.stdout.strip().splitlines()[-1])


def _cpu() -> str:
    try:
        info = Path("/proc/cpuinfo").read_text()
    except OSError:
        return "unknown"
    return next(
        (
            line.split(":", 1)[1].strip()
            for line in info.splitlines()
            if line.startswith("model name")
        ),
        "unknown",
    )


def _holds(found: dict) -> None:
    """``found`` (``in_force``) shows the policy where it applies, and none
    of it where it does not.
    """
    if X86_64:
        assert found["policy"] == numeric_policy.POLICY
        assert found["differences"] == [], found
        assert found["openblas_l2_size"] == str(numeric_policy.OPENBLAS_L2_SIZE)
        assert not set(found["numpy"]["enabled"]) & set(numeric_policy.NUMPY_DISABLED)
        assert found["blas"], found
        for library in found["blas"]:
            assert library["kernel"].lower() == numeric_policy.OPENBLAS_KERNEL.lower()
            assert library["threads"] == numeric_policy.BLAS_THREADS
    else:
        assert found["policy"] is None
        assert found["differences"] == []
        assert found["bootstrap"]["set"] == []


@pytest.mark.parametrize("form", ["console script", "python -m"])
def test_each_command_runs_under_the_policy_from_numpys_first_import(form, tmp_path):
    (tmp_path / "sitecustomize.py").write_text(SITECUSTOMIZE)
    record = tmp_path / "record.json"
    path = os.pathsep.join(filter(None, [str(tmp_path), os.environ.get("PYTHONPATH")]))
    env = _environment(PYTHONPATH=path, NUMERIC_POLICY_RECORD=str(record))
    command = {
        "console script": [str(Path(sys.executable).with_name("arachne"))],
        "python -m": [sys.executable, "-m", "arachne"],
    }[form]
    _run([*command, "--help"], env)

    found = json.loads(record.read_text())
    # NumPy first loaded under the package's import, with the policy's
    # module already run.
    assert found["arachne_loading"]
    assert found["in_force"] is not None
    _holds(found["in_force"])
    assert found["enabled"] == found["in_force"]["numpy"]["enabled"]
    if X86_64:
        assert sorted(found["in_force"]["bootstrap"]["set"]) == sorted(VARIABLES)


def test_a_callers_own_settings_are_left_alone():
    found = _python(
        """
        import json, os
        import arachne
        from arachne import numeric_policy
        print(json.dumps({
            "env": {name: os.environ.get(name) for name in numeric_policy.POLICY},
            "in_force": numeric_policy.in_force(),
        }))
        """,
        OPENBLAS_CORETYPE="Sandybridge",
        OPENBLAS_L2_SIZE="1024",
        NPY_DISABLE_CPU_FEATURES="",
    )
    bootstrap = found["in_force"]["bootstrap"]
    assert bootstrap["caller"] == {
        "OPENBLAS_CORETYPE": "Sandybridge",
        "OPENBLAS_L2_SIZE": "1024",
        "NPY_DISABLE_CPU_FEATURES": "",
    }
    assert found["env"]["OPENBLAS_L2_SIZE"] == "1024"
    assert found["env"]["OPENBLAS_CORETYPE"] == "Sandybridge"
    assert found["env"]["NPY_DISABLE_CPU_FEATURES"] == ""
    if X86_64:
        assert bootstrap["set"] == ["OPENBLAS_NUM_THREADS"]
        assert found["in_force"]["blas"]
        for library in found["in_force"]["blas"]:
            assert library["kernel"].lower() == "sandybridge"
            assert library["threads"] == numeric_policy.BLAS_THREADS
        differences = found["in_force"]["differences"]
        assert any("Sandybridge kernel" in d for d in differences)
        assert "OpenBLAS is told an L2 of 1024 KB" in differences
    else:
        assert bootstrap["set"] == []
        assert found["env"]["OPENBLAS_NUM_THREADS"] is None


def test_forked_render_workers_inherit_the_policy():
    found = _python(
        """
        import json
        import arachne
        from arachne import numeric_policy
        from arachne.renderer import workers
        print(json.dumps({
            "parent": numeric_policy.in_force(),
            "workers": workers.run([numeric_policy.in_force] * 2),
        }))
        """
    )
    _holds(found["parent"])
    for worker in found["workers"]:
        assert worker == found["parent"]


def test_numpy_loaded_first_leaves_the_environment_and_says_so_at_render():
    found = _python(
        """
        import json, os
        import numpy
        import arachne
        from arachne import numeric_policy
        from arachne.frame_ir import lint
        record = numeric_policy.at_render()
        print(json.dumps({
            "env": {name: os.environ.get(name) for name in numeric_policy.POLICY},
            "record": record,
            "findings": [[f.code, f.subject, f.message] for f in lint.raised],
        }))
        """
    )
    assert found["env"] == dict.fromkeys(VARIABLES)
    assert found["record"]["bootstrap"]["numpy_loaded"]
    assert found["record"]["bootstrap"]["set"] == []
    if found["record"]["differences"]:
        ((code, subject, message),) = found["findings"]
        assert (code, subject) == ("render.numeric_policy", "numpy")
        for difference in found["record"]["differences"]:
            assert difference in message
    else:
        # Not x86_64, or a host whose own choice is the policy's.
        assert found["findings"] == []


def test_a_render_records_the_arithmetic_and_a_preempted_policy(monkeypatch):
    from arachne import Scene, Square
    from arachne.frame_ir import lint

    from .timeline.conftest import render

    class OneSquare(Scene):
        def construct(self):
            self.add(Square())
            self.wait(0.1)

    monkeypatch.setattr(lint, "raised", [])
    scene, _ = render(OneSquare, 10)
    assert scene.renderer.numeric == numeric_policy.in_force()

    monkeypatch.setitem(numeric_policy.BOOTSTRAP, "numpy_loaded", True)
    real = numeric_policy.in_force

    def differing():
        return {**real(), "differences": ["libopenblas.so runs the SkylakeX kernel"]}

    monkeypatch.setattr(numeric_policy, "in_force", differing)
    scene, _ = render(OneSquare, 10)
    assert scene.renderer.numeric["differences"] == [
        "libopenblas.so runs the SkylakeX kernel"
    ]
    assert [(f.code, f.subject) for f in lint.raised] == [
        ("render.numeric_policy", "numpy")
    ]


def test_products_and_exp_under_the_policy_match_a_reference_without_blas(
    record_property,
):
    """Matrix products in the shapes a render makes, in single and double
    precision, and ``exp``, computed under the policy in a fresh process:
    against a reference summed in Python, one product at a time. A kernel
    that faults or writes nothing fails here; the CPU is recorded with it.
    """
    found = _python(
        """
        import json, math
        import arachne
        import numpy as np
        from arachne import numeric_policy

        rng = np.random.default_rng(0)
        worst = {}
        for dtype in (np.float64, np.float32):
            for m, k, n in ((1000, 3, 3), (3, 3, 3), (4, 4, 4), (64, 64, 64), (120, 200, 90)):
                a = rng.standard_normal((m, k)).astype(dtype)
                b = rng.standard_normal((k, n)).astype(dtype)
                got = (a @ b).astype(np.float64)
                rows = a.astype(np.float64).tolist()
                cols = b.astype(np.float64).T.tolist()
                # Each entry's error, in units of what summing k products
                # in the dtype may lose: a few at most for any kernel.
                scale = k * float(np.finfo(dtype).eps)
                worst[f"{np.dtype(dtype).name} {m}x{k}x{n}"] = max(
                    abs(got[i, j] - math.fsum(x * y for x, y in zip(rows[i], cols[j])))
                    / (scale * math.fsum(abs(x * y) for x, y in zip(rows[i], cols[j])))
                    for i in range(m) for j in range(n)
                )
        x = np.linspace(-20, 20, 4001)
        exp = np.exp(x)
        # In units of the double's epsilon.
        worst["exp"] = max(
            abs(e - math.exp(v)) / math.exp(v) for e, v in zip(exp.tolist(), x.tolist())
        ) / float(np.finfo(np.float64).eps)
        print(json.dumps({"worst": worst, "in_force": numeric_policy.in_force()}))
        """
    )
    record_property("cpu", _cpu())
    record_property("numeric_policy", json.dumps(found["in_force"]))
    _holds(found["in_force"])
    for case, error in found["worst"].items():
        assert math.isfinite(error), (case, _cpu())
        assert error <= 4, (case, error, _cpu())


def test_this_cpu_attests_the_policys_digests(record_property):
    """Under the policy, this CPU computes the pinned digests (on x86_64);
    elsewhere the attestation is skipped, and says so.
    """
    found = _python(
        """
        import json
        import arachne
        from arachne import numeric_policy
        print(json.dumps(numeric_policy.in_force()))
        """
    )
    attested = found["attestation"]
    record_property("cpu", _cpu())
    record_property("attestation", json.dumps(attested))
    if X86_64:
        assert attested["status"] == "match", (_cpu(), attested)
        assert set(attested["groups"]) == set(numeric_policy.ATTESTED)
        assert attested["seconds"] < 0.1, attested
    else:
        assert attested == {
            "status": "skipped",
            "reason": f"no policy on {found['machine']}",
        }


@pytest.mark.skipif(not X86_64, reason="the digests are x86_64's")
def test_a_digest_this_cpu_computes_otherwise_is_named_with_the_cpu(monkeypatch):
    monkeypatch.setattr(numeric_policy, "_attested", None)
    monkeypatch.setitem(numeric_policy.ATTESTED, "float64 exp", "0" * 64)
    found = numeric_policy.in_force()
    attested = found["attestation"]
    assert attested["status"] == "mismatch"
    assert attested["differ"] == ["float64 exp"]
    assert found["differences"] == [
        f"on {attested['cpu']}, float64 exp computes other bytes than the policy's"
    ]


def _mismatched(real):
    """``in_force`` as on a CPU that computes ``float64 exp`` otherwise."""

    def found():
        report = real()
        return {
            **report,
            "attestation": {
                "status": "mismatch",
                "cpu": "Some CPU",
                "groups": {},
                "differ": ["float64 exp"],
                "seconds": 0.0,
            },
            "differences": [
                "on Some CPU, float64 exp computes other bytes than the policy's"
            ],
        }

    return found


def test_a_run_whose_frames_count_refuses_an_unattested_cpu(monkeypatch):
    from arachne.frame_ir import lint

    monkeypatch.setattr(lint, "raised", [])
    monkeypatch.setattr(
        numeric_policy, "in_force", _mismatched(numeric_policy.in_force)
    )
    monkeypatch.setenv(numeric_policy.IDENTITY, "1")
    with pytest.raises(
        numeric_policy.NumericIdentityError, match="Some CPU, float64 exp"
    ):
        numeric_policy.at_render()
    assert lint.raised == []


def test_elsewhere_an_unattested_cpu_warns(monkeypatch):
    from arachne.frame_ir import lint

    monkeypatch.setattr(lint, "raised", [])
    monkeypatch.setattr(
        numeric_policy, "in_force", _mismatched(numeric_policy.in_force)
    )
    monkeypatch.delenv(numeric_policy.IDENTITY, raising=False)
    numeric_policy.at_render()
    ((code, subject, message),) = [(f.code, f.subject, f.message) for f in lint.raised]
    assert (code, subject) == ("render.numeric_policy", "numpy")
    assert "on Some CPU, float64 exp computes other bytes" in message


def test_a_run_whose_frames_count_refuses_a_policy_the_caller_changed():
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            "import arachne\nfrom arachne import numeric_policy\nnumeric_policy.at_render()",
        ],
        env=_environment(
            OPENBLAS_CORETYPE="Sandybridge", **{numeric_policy.IDENTITY: "1"}
        ),
        capture_output=True,
        text=True,
        timeout=120,
    )
    if X86_64:
        assert done.returncode != 0
        assert "NumericIdentityError" in done.stderr
        assert "Sandybridge kernel" in done.stderr
    else:
        assert done.returncode == 0, done.stderr


def test_what_is_in_force_is_read_without_opening_a_file():
    """A render reads what is in force while its scene's code is on the
    stack, where every file opened is one of the scene's inputs: reading it
    must open none (the libraries' list and the CPU's model included).
    """
    found = _python(
        """
        import ctypes, json, sys
        import arachne
        from arachne import numeric_policy

        opened = []

        def audit(event, args):
            if event == "open":
                opened.append(str(args[0]))

        sys.addaudithook(audit)
        numeric_policy.in_force()
        numeric_policy.at_render()
        print(json.dumps(opened))
        """
    )
    assert found == []
