"""A diagnostic, to be deleted before merge: where and how hard the committed
scene's lead finds its start from rest. It reports through a warning, so that
its numbers stand in the run's warnings summary, and asserts nothing of them.
"""

from __future__ import annotations

import dataclasses
import math
import warnings
from pathlib import Path

import numpy as np
import pytest

arachne_sim = pytest.importorskip("arachne_sim")

from arachne.lint import lint  # noqa: E402
from arachne.session import Session  # noqa: E402
from arachne.simulation import fluid as fluid_module  # noqa: E402

from . import fluid_scenes  # noqa: E402

KINDS = {
    arachne_sim.FLOW_NON_FINITE: "flow_non_finite",
    arachne_sim.FLOW_SPEED: "flow_speed",
    arachne_sim.FLOW_DIVERGENCE: "flow_divergence",
}


def _corners() -> list[tuple[float, float]]:
    """The box's corners: half extents (0.25, 0.375) about (-2.0, 0.125),
    turned by 0.25 rad.
    """
    c, s = math.cos(0.25), math.sin(0.25)
    return [
        (-2.0 + c * hx - s * hy, 0.125 + s * hx + c * hy)
        for hx, hy in ((0.25, 0.375), (-0.25, 0.375), (-0.25, -0.375), (0.25, -0.375))
    ]


def _peak(velocity: np.ndarray, row: int, declaration) -> str:
    speed = np.hypot(velocity[row, ..., 0], velocity[row, ..., 1])
    i, j = np.unravel_index(int(np.argmax(speed)), speed.shape)
    x0, y0 = declaration.origin
    x, y = x0 + (i + 0.5) * declaration.cell, y0 + (j + 0.5) * declaration.cell
    near = min(_corners(), key=lambda corner: math.hypot(corner[0] - x, corner[1] - y))
    away = math.hypot(near[0] - x, near[1] - y) / declaration.cell
    return (
        f"peak cell speed {float(speed[i, j]):.6g} u/s at cell ({i}, {j}),"
        f" centre ({x:.5f}, {y:.5f}); nearest box corner ({near[0]:.5f},"
        f" {near[1]:.5f}), {away:.2f} cells away"
    )


def test_where_the_committed_scene_s_lead_finds_its_start():
    declared = fluid_scenes.literal_flow()._declaration
    lines = [f"cells {declared.cells}, cell {declared.cell}, origin {declared.origin}"]
    lines.append(f"box corners {[(round(x, 5), round(y, 5)) for x, y in _corners()]}")
    crate = fluid_module.build(declared)
    crate.bake(declared.rows)
    lines.append(f"substeps {crate.substeps}, lead {crate.lead} ticks")
    for (row, kind, lead, _), value in zip(
        crate.findings().tolist(), crate.finding_values().tolist(), strict=True
    ):
        lines.append(
            f"found {KINDS[kind]} at row {row}, {lead} ticks before it: value {value!r}"
        )
    # The same flow from its declaration, rows 0 and 1: the lead's first two
    # moments (the state as declared and projected, then one tick on).
    start = dataclasses.replace(declared, lead=0)
    early = fluid_module.build(start)
    velocity, _ = early.bake(2)
    velocity = np.frombuffer(velocity, "<f4").reshape(2, *declared.cells, 2)
    lines.extend(
        f"row {row} of a bake with no lead: {_peak(velocity, row, start)}"
        for row in (0, 1)
    )
    lines.extend(
        f"no lead: found {KINDS[kind]} at row {row}: value {value!r}"
        for (row, kind, _, _), value in zip(
            early.findings().tolist(), early.finding_values().tolist(), strict=True
        )
    )
    session = Session.open(
        Path(fluid_scenes.__file__),
        "LiteralFlow",
        config={"pixel_width": 96, "pixel_height": 54, "frame_rate": 15},
    )
    try:
        lines.extend(
            f"lint {finding.code} {dict(finding.detail)}: message"
            f" {finding.message!r}; fix {finding.fix!r}"
            for finding in lint(session, rules=()).findings
            if finding.code.startswith("sim.")
        )
    finally:
        session.close()
    warnings.warn("FLUID DIAGNOSTIC\n" + "\n".join(lines), UserWarning, stacklevel=1)
