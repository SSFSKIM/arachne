"""The fluid's binding: it takes its numbers in the stored type only, refuses what it cannot
compute with a value error that says why, bakes once into bytes of the declared sizes, reports
what it found as rows, and lets other threads run while it bakes.
"""

from __future__ import annotations

import importlib.util
import sys
import threading
import time

import arachne_sim
import numpy as np
import pytest
from arachne_sim import Fluid


def f32(x: float) -> np.float32:
    return np.float32(x)


def vec(*xs: float) -> np.ndarray:
    return np.array(xs, dtype=np.float32)


def channel(**changes) -> Fluid:
    """A channel of 64 by 16 cells with a banded inflow on the left, an outflow on the right,
    a lid along the bottom and a slip top, past a box and a ball, with a disc of dye.
    """
    given = {
        "cells": (64, 16),
        "cell": f32(0.0625),
        "origin": vec(-2.0, -0.5),
        "viscosity": f32(0.01),
        "speed": f32(1.0),
        "length": f32(0.25),
        "speed_limit": f32(2.0),
        "sides": [
            ("inflow", f32(1.0), vec(-0.25, 0.0, 1.0, 0.0, 0.25, 0.5)),
            ("outflow",),
            ("wall", f32(0.25)),
            ("slip",),
        ],
        "obstacles": [
            ("cuboid", vec(0.125, 0.125), vec(-1.0, 0.0), f32(0.3)),
            ("ball", f32(0.12), vec(0.0, 0.1), f32(0.0)),
        ],
        "dye": [("ball", f32(0.15), vec(-1.5, 0.2), f32(0.0), f32(0.75))],
        "lead": 3,
    }
    given.update(changes)
    return Fluid(**given)


def test_a_python_float_is_refused_for_the_stored_type():
    with pytest.raises(TypeError, match="float32"):
        channel(viscosity=0.01)
    with pytest.raises(TypeError, match="float32"):
        channel(origin=np.array([-2.0, -0.5]))
    assert channel().cells == (64, 16)


def test_what_a_fluid_refuses_is_a_value_error_that_says_why():
    with pytest.raises(ValueError, match="not 60 by 16"):
        channel(cells=(60, 16))
    too_many = arachne_sim.CELL_LIMIT + 1
    with pytest.raises(ValueError, match=f"more than the limit of {too_many - 1}"):
        channel(cells=(too_many, 1))
    with pytest.raises(ValueError, match="1 inflow sides and 0 outflow sides"):
        channel(sides=[("inflow", f32(1.0)), ("slip",), ("slip",), ("slip",)])
    with pytest.raises(ValueError, match="four sides"):
        channel(sides=[("slip",)] * 3)
    with pytest.raises(ValueError, match='The top side is .*"outflow"'):
        channel(sides=[("inflow", f32(1.0)), ("outflow",), ("slip",), ("lid",)])
    with pytest.raises(ValueError, match='"capsule"'):
        channel(obstacles=[("disc", f32(0.1), vec(0.0, 0.0), f32(0.0))])
    with pytest.raises(ValueError, match="obstacle 0 reaches the left side"):
        channel(obstacles=[("ball", f32(0.2), vec(-2.0, 0.0), f32(0.0))])
    with pytest.raises(ValueError, match="obstacle 0 covers no cell's centre"):
        channel(obstacles=[("ball", f32(0.01), vec(0.0, 0.0), f32(0.0))])
    concentration = "is a concentration, 0 or more, not"
    with pytest.raises(ValueError, match=f"region 0's value {concentration} -0.75"):
        channel(dye=[("ball", f32(0.15), vec(-1.5, 0.2), f32(0.0), f32(-0.75))])
    negative = ("inflow", f32(1.0), vec(-0.25, 0.0, -1.0))
    with pytest.raises(ValueError, match=f"an inflow's dye {concentration} -1"):
        channel(sides=[negative, ("outflow",), ("wall", f32(0.25)), ("slip",)])


def test_a_bake_is_bytes_of_the_declared_sizes_and_a_fluid_bakes_once():
    fluid = channel()
    nx, ny = fluid.cells
    velocity, dye = fluid.bake(20)
    assert (type(velocity), type(dye)) == (bytes, bytes)
    assert (len(velocity), len(dye)) == (20 * nx * ny * 2 * 4, 20 * nx * ny * 4)
    assert all(memoryview(rows).readonly for rows in (velocity, dye))
    rows = np.frombuffer(velocity, dtype="<f4").reshape(20, nx, ny, 2)
    assert np.isfinite(rows).all()
    assert rows[:, 0, :, 0].mean() > 0.5
    assert fluid.ticks == fluid.lead + 19 == 22
    with pytest.raises(ValueError, match="bakes once"):
        fluid.bake(20)
    with pytest.raises(ValueError, match="one row or more"):
        channel().bake(0)
    for rows in (2**60, 2**40):
        with pytest.raises(ValueError, match="more than memory can hold"):
            channel().content_bytes(rows)
        with pytest.raises(ValueError, match="more than memory can hold"):
            channel().flow_bytes(rows)


def test_the_bytes_are_the_crate_s_however_they_are_asked_for():
    velocity, dye = channel().bake(12)
    flow = channel().flow_bytes(12)
    nx, ny = channel().cells
    shape = np.array([nx, ny], dtype="<u4").tobytes()
    assert flow == b"dye" + shape + dye + b"velocity" + shape + b"\x02\0\0\0" + velocity
    assert channel().declaration_bytes() == channel().declaration_bytes()
    assert channel().declaration_bytes() != channel(lead=4).declaration_bytes()
    content = channel().content_bytes(12)
    assert content.startswith(b"ARBK")
    assert dye in content
    assert velocity in content


def test_identity_units_and_settings():
    fluid = channel()
    producer, version, solver, _, integrator, build, features = fluid.identity()
    assert (producer, solver, features) == ("arachne-sim", "arachne-sim", ["f32"])
    assert version == arachne_sim.World(2).identity()[1]
    assert integrator == (
        f"fluid: upwind3, tvd dye, ab2, {fluid.substeps} substeps, multigrid 2 cycles, "
        f"start ramp {arachne_sim.START_RAMP} ticks"
    )
    assert build == arachne_sim.World(2).identity()[5]
    assert fluid.units() == ("u/s", "1")
    assert np.float32(2e-4) == arachne_sim.DIV_TOL
    assert type(arachne_sim.START_RAMP) is int
    assert arachne_sim.START_RAMP > 0
    kinds = {
        arachne_sim.FLOW_NON_FINITE,
        arachne_sim.FLOW_SPEED,
        arachne_sim.FLOW_DIVERGENCE,
        arachne_sim.NON_FINITE,
        arachne_sim.SPEED,
        arachne_sim.ANGULAR_SPEED,
        arachne_sim.TUNNELLED,
        arachne_sim.SPEED_CAPPED,
        arachne_sim.ANGULAR_SPEED_CAPPED,
    }
    assert len(kinds) == 9, "a fluid's kinds are apart from a world's"


def test_what_a_fluid_found_is_read_as_rows():
    fluid = channel(speed_limit=f32(0.5), lead=0)
    fluid.bake(2)
    found = fluid.findings()
    assert found.dtype == np.uint32
    assert not found.flags.writeable
    assert found[0].tolist() == [0, arachne_sim.FLOW_SPEED, 0, 0]
    values = fluid.finding_values()
    assert values.dtype == np.float32
    assert not values.flags.writeable
    assert values[0] > 0.5
    assert channel().findings().shape == (0, 4)


def test_other_threads_run_while_a_fluid_bakes():
    """As a world's: the main thread runs between the worker entering ``bake`` and the
    worker's next line only if ``bake`` released the interpreter's lock, which holds while the
    bake (a few tenths of a second) is still running when the main thread wakes.
    """
    fluid = channel(cells=(128, 64), cell=f32(1.0 / 32.0), origin=vec(-2.0, -1.0))
    entering = threading.Event()
    returned = threading.Event()
    failed: list[BaseException] = []

    def bake() -> None:
        entering.set()
        try:
            fluid.bake(300)
        except BaseException as error:
            failed.append(error)
        returned.set()

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1000.0)
    try:
        worker = threading.Thread(target=bake)
        worker.start()
        assert entering.wait(timeout=60), "the worker never started"
        ran_during = not returned.is_set()
        assert returned.wait(timeout=120), "bake did not return within two minutes"
        worker.join(timeout=60)
    finally:
        sys.setswitchinterval(interval)
    if failed:
        raise failed[0]
    assert ran_during, "the main thread ran only after bake returned"
    assert fluid.ticks == fluid.lead + 299


def test_a_thread_that_waits_on_a_baking_fluid_lets_the_others_run():
    """A getter and a second ``bake`` on a fluid that is baking wait for it with the
    interpreter's lock released: the main thread runs while both, and the bake, are still
    waiting; then the getter reads the ticks the bake ended on and the second bake is refused.
    """
    fluid = channel(cells=(128, 64), cell=f32(1.0 / 32.0), origin=vec(-2.0, -1.0))
    entering = threading.Event()
    returned = threading.Event()
    seen: dict[str, object] = {}

    def bake() -> None:
        entering.set()
        try:
            fluid.bake(300)
        except BaseException as error:
            seen["bake"] = error
        returned.set()

    def ticks() -> None:
        seen["ticks"] = fluid.ticks

    def again() -> None:
        try:
            fluid.bake(10)
        except BaseException as error:
            seen["again"] = error

    interval = sys.getswitchinterval()
    sys.setswitchinterval(1000.0)
    try:
        worker = threading.Thread(target=bake)
        worker.start()
        assert entering.wait(timeout=60), "the worker never started"
        # Long enough for the worker to be inside the bake, short against the bake itself.
        time.sleep(0.05)
        waiters = [threading.Thread(target=ticks), threading.Thread(target=again)]
        for waiter in waiters:
            waiter.start()
        ran_during = (
            not returned.is_set() and "ticks" not in seen and "again" not in seen
        )
        assert returned.wait(timeout=120), "bake did not return within two minutes"
        for thread in [worker, *waiters]:
            thread.join(timeout=60)
    finally:
        sys.setswitchinterval(interval)
    if "bake" in seen:
        raise seen["bake"]
    assert ran_during, (
        "the main thread ran only after the bake and its waiters returned"
    )
    assert seen["ticks"] == fluid.lead + 299
    assert isinstance(seen["again"], ValueError)
    assert "bakes once" in str(seen["again"])


# The record's own container, where the engine is installed (its test run, not the crate's
# binding gate): a content assembled in Python from a bake's bytes is the crate's content.
if importlib.util.find_spec("arachne") is not None:

    def test_a_content_made_from_the_bytes_is_the_crate_s_content():
        from arachne.timeline.bake import BakeContent, BakeIdentity, Channel

        rows = 12
        fluid = channel()
        nx, ny = fluid.cells
        velocity, dye = fluid.bake(rows)
        *strings, features = fluid.identity()
        velocity_unit, dye_unit = fluid.units()
        content = BakeContent(
            BakeIdentity(*strings, features=tuple(features)),
            rows,
            {
                "dye": Channel(
                    "f32", dye_unit, np.frombuffer(dye, "<f4").reshape(rows, nx, ny)
                ),
                "velocity": Channel(
                    "f32",
                    velocity_unit,
                    np.frombuffer(velocity, "<f4").reshape(rows, nx, ny, 2),
                ),
            },
        )
        assert content.canonical_bytes() == channel().content_bytes(rows)
