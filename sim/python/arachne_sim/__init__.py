"""Arachne's simulation crate: rigid-body worlds in 2D and 3D, stepped on a fixed clock of 60
ticks per second, whose results are the same bytes on every machine of one architecture.

A :class:`World` is given bodies, shapes, joints and force laws, every number already a float32
(``numpy.float32`` or a float32 array: the stored type, converted once by the caller), and
computes its rows in order: row ``i`` is its state ``i`` steps of exactly 1/60 s after its first.
:meth:`World.advance_to` computes the rows up to one, the first time it is asked, and is a lookup
afterwards; an open world advances one row at a time with :meth:`World.step`, given the forces of
its callbacks. Rows are handed out as read-only arrays: :meth:`World.pose` (``x, y, angle`` in 2D;
``x, y, z`` and a unit quaternion ``qx, qy, qz, qw`` in 3D), :meth:`World.velocity` (``vx, vy, w``;
``vx, vy, vz, wx, wy, wz``) and :meth:`World.contacts` (``row, a, b, kind``, kind 1 when bodies
``a < b`` began to touch and 0 when they parted).

:meth:`World.findings` is what a world found as it computed its rows (``row, kind, a, b``):
a body whose state went non-finite (:data:`NON_FINITE`); whose speed or angular speed rose above
the world's limit as its row shows (:data:`SPEED`, :data:`ANGULAR_SPEED`; ``speed_limit`` and
``angular_speed_limit``, below the solver's caps :data:`SPEED_CAP` and
:data:`ANGULAR_SPEED_CAP`), or reached at least the cap, which scaled it down in the step
(:data:`SPEED_CAPPED`, :data:`ANGULAR_SPEED_CAPPED`); and two bodies that may have passed
through each other: a crossing, or a pass within the allowed linear error that could not be
told from one (:data:`TUNNELLED`).

:meth:`World.declaration_bytes` is everything the world was given, in order;
:meth:`World.trace_bytes` is the canonical bytes of the bake content its rows make (channels
``pose`` and ``velocity``, event table ``contact``, and :meth:`World.identity`).

A :class:`Fluid` is a small incompressible flow in the plane on the same clock: a region of
``nx`` by ``ny`` square cells (at most :data:`CELL_LIMIT`), its four sides, its obstacles, its
dye and its viscosity, every number a float32. :meth:`Fluid.bake` runs its lead and returns its
rows as two ``bytes`` objects filled in place, ``velocity`` (``[rows, nx, ny, 2]``, u/s) and
``dye`` (``[rows, nx, ny]``), each cell's value at its centre; the fluid keeps none.
:meth:`Fluid.findings` is what it found (``row, kind, lead, 0``): a state that is not finite
(:data:`FLOW_NON_FINITE`; its rows are then NaN), a speed above its speed limit
(:data:`FLOW_SPEED`) and a divergence above :data:`DIV_TOL` (:data:`FLOW_DIVERGENCE`); one found
in the lead is at row 0, with the ticks before row 0 it happened as ``lead``. A flow that starts
at rest brings its sides' motions up from rest over the lead's first :data:`START_RAMP` ticks
(all of a shorter lead).
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from arachne_sim._sim import (
    ANGULAR_SPEED,
    ANGULAR_SPEED_CAP,
    ANGULAR_SPEED_CAPPED,
    ANGULAR_SPEED_LIMIT,
    CELL_LIMIT,
    CONTENT_LAYOUT,
    DECLARATION_LAYOUT,
    DIV_TOL,
    FLOW_DIVERGENCE,
    FLOW_NON_FINITE,
    FLOW_SPEED,
    NON_FINITE,
    SPEED,
    SPEED_CAP,
    SPEED_CAPPED,
    SPEED_LIMIT,
    START_RAMP,
    TUNNELLED,
)
from arachne_sim._sim import Fluid as _Fluid
from arachne_sim._sim import World as _World

__all__ = [
    "ANGULAR_SPEED",
    "ANGULAR_SPEED_CAP",
    "ANGULAR_SPEED_CAPPED",
    "ANGULAR_SPEED_LIMIT",
    "CELL_LIMIT",
    "CONTENT_LAYOUT",
    "DECLARATION_LAYOUT",
    "DIV_TOL",
    "FLOW_DIVERGENCE",
    "FLOW_NON_FINITE",
    "FLOW_SPEED",
    "NON_FINITE",
    "SPEED",
    "SPEED_CAP",
    "SPEED_CAPPED",
    "SPEED_LIMIT",
    "START_RAMP",
    "TUNNELLED",
    "Fluid",
    "World",
]


class World(_World):
    def pose(self, start: int = 0, stop: int | None = None) -> npt.NDArray[np.float32]:
        """Rows ``start`` to ``stop`` (by default every computed row) of every body's pose,
        ``[rows, bodies, 3]`` in 2D and ``[rows, bodies, 7]`` in 3D, read-only.
        """
        data, shape = self._pose(start, stop)
        return np.frombuffer(data, dtype="<f4").reshape(shape)

    def velocity(
        self, start: int = 0, stop: int | None = None
    ) -> npt.NDArray[np.float32]:
        """Rows ``start`` to ``stop`` of every body's velocity, ``[rows, bodies, 3]`` in 2D and
        ``[rows, bodies, 6]`` in 3D, read-only.
        """
        data, shape = self._velocity(start, stop)
        return np.frombuffer(data, dtype="<f4").reshape(shape)

    def contacts(self) -> npt.NDArray[np.uint32]:
        """Every contact event so far, ``[events, 4]`` (row, a, b, kind), sorted, read-only."""
        data, count = self._contacts()
        return np.frombuffer(data, dtype="<u4").reshape((count, 4))

    def findings(self) -> npt.NDArray[np.uint32]:
        """What was found so far, ``[findings, 4]`` (row, kind, a, b), sorted, read-only: a
        body's finding names it as ``a`` and ``b``, a pair's its two bodies, ``a < b``.
        """
        data, count = self._findings()
        return np.frombuffer(data, dtype="<u4").reshape((count, 4))

    def finding_values(self) -> npt.NDArray[np.float32]:
        """The value of each of :meth:`findings`, in order, read-only: for :data:`SPEED` and
        :data:`ANGULAR_SPEED` the row's speed (u/s) or angular speed (rad/s); for
        :data:`SPEED_CAPPED` and :data:`ANGULAR_SPEED_CAPPED` a lower bound, the larger of the
        row's and the cap (the finite cap, even where the speed overflowed); for
        :data:`TUNNELLED` minus the depth the sweep saw the two bodies penetrating, else the
        closest distance it measured within the allowed linear error, or NaN when it could not
        show them apart; NaN for :data:`NON_FINITE`.
        """
        return np.frombuffer(self._finding_values(), dtype="<f4")


class Fluid(_Fluid):
    def findings(self) -> npt.NDArray[np.uint32]:
        """What was found so far, ``[findings, 4]`` (row, kind, lead, 0), sorted, read-only:
        ``lead`` is the ticks before row 0 a finding of the lead happened (0 in the stay).
        """
        data, count = self._findings()
        return np.frombuffer(data, dtype="<u4").reshape((count, 4))

    def finding_values(self) -> npt.NDArray[np.float32]:
        """The value of each of :meth:`findings`, in order, read-only: the speed (u/s) for
        :data:`FLOW_SPEED`, the divergence's measure (``max |div| * cell / speed``) for
        :data:`FLOW_DIVERGENCE`, NaN for :data:`FLOW_NON_FINITE`.
        """
        return np.frombuffer(self._finding_values(), dtype="<f4")
