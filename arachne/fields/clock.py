"""Source time, and the one driver per scene that keeps field drawings on it.

**Source time moves on the 60 Hz tick.** A drawing's source time at scene
time ``t`` is ``rate * (tick_time(t) - start)``, ``tick_time(t)`` being the
last 60 Hz tick at or before ``t``: a drawing shows its source at the source
time of the instant its driver last ran, and records that time, and a point
query reads the source at the source time of the request's tick. Both floor
to the tick, so a frame a running drawing is drawn at and a query at its
instant agree at every frame rate. A drawing held still, and one its driver
has not yet run on, read as held: the query reads the time its capture shows.

A scene's **field driver** (:class:`FieldDriver`, found with
:func:`field_driver`) is made with the first field drawing that enters the
scene. It is a scene driver (:mod:`arachne.assets.timing`, "Scene
drivers"), its updater a plain function that never reads ``dt``, so it runs
at the full ticks, at each instant a frame reads; at each run it tells every
drawing it holds the scene's tick (``_field_follow``). A drawing joins it
through :func:`hold_field` when the scene's membership notice says it
entered, and is let go when it leaves. The driver is the scene's engine
state, kept beside the scene, and refers to the scene and its drawings
weakly. Nothing here is exported to scenes.
"""

from __future__ import annotations

__all__ = ["FieldDriver", "field_driver", "hold_field", "tick_time"]

import math
import weakref
from collections.abc import Callable
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from ..assets.timing import drive, register_driver
from ..timeline.clock import TICK_RATE, exact

if TYPE_CHECKING:
    from ..scene.scene import Scene


def tick_time(t: Fraction) -> Fraction:
    """The last 60 Hz tick at or before the scene time ``t``."""
    return Fraction(math.floor(exact(t) * TICK_RATE), TICK_RATE)


class FieldDriver:
    """What keeps a scene's field drawings on its clock (see the module's
    docs). Calling it tells every drawing it holds the scene's present tick.
    """

    def __init__(self, scene: Scene) -> None:
        self._scene = weakref.ref(scene)
        #: The drawings held, by id, in the order they joined.
        self._held: dict[int, weakref.ref[Any]] = {}

        def drive_fields(dt: float) -> None:
            self()

        #: The scene updater the driver runs as.
        self.updater: Callable[[float], None] = drive_fields

    @property
    def drawings(self) -> tuple[Any, ...]:
        """The drawings held that still exist, in the order they joined."""
        return tuple(d for ref in self._held.values() if (d := ref()) is not None)

    def holds(self, drawing: Any) -> bool:
        """Whether the driver tells ``drawing`` the time."""
        ref = self._held.get(id(drawing))
        return ref is not None and ref() is drawing

    def hold(self, drawing: Any) -> None:
        """Tell ``drawing`` the time from now on."""
        if not self.holds(drawing):
            self._held[id(drawing)] = weakref.ref(drawing, self._gone(id(drawing)))

    def let_go(self, drawing: Any) -> None:
        """Tell ``drawing`` the time no more."""
        if self.holds(drawing):
            del self._held[id(drawing)]

    def _gone(self, key: int) -> Callable[[weakref.ref[Any]], None]:
        def gone(ref: weakref.ref[Any]) -> None:
            if self._held.get(key) is ref:
                del self._held[key]

        return gone

    def __call__(self) -> None:
        """Tell every drawing held the scene's present tick."""
        scene = self._scene()
        if scene is None:
            return
        tick = tick_time(scene.time)
        for drawing in self.drawings:
            drawing._field_follow(tick)


#: Each scene's field driver, by the scene's id, with the scene and the
#: execution it was made in, both held weakly (as a diagram's flow driver):
#: an entry answers only for its very scene in that execution.
_DRIVERS: dict[int, tuple[weakref.ref[Any], weakref.ref[Any], FieldDriver]] = {}


def field_driver(scene: Scene) -> FieldDriver | None:
    """``scene``'s field driver in its current execution, or ``None`` before
    its first field drawing there.
    """
    held = _DRIVERS.get(id(scene))
    if held is None or held[0]() is not scene:
        return None
    if held[1]() is not scene.__dict__.get("_arachne_timeline"):
        return None
    return held[2]


def _keep(scene: Scene, driver: FieldDriver) -> None:
    key = id(scene)
    held = _DRIVERS.get(key)
    if held is None or held[0]() is not scene:
        weakref.finalize(scene, _forget, key)
    _DRIVERS[key] = (weakref.ref(scene), weakref.ref(scene._arachne_timeline), driver)


def _forget(key: int) -> None:
    held = _DRIVERS.get(key)
    if held is not None and held[0]() is None:
        del _DRIVERS[key]


def hold_field(scene: Scene, drawing: Any) -> FieldDriver:
    """Have ``drawing`` told ``scene``'s tick by the scene's field driver,
    made with its first drawing and put to work as one of the scene's
    updaters, or handed to the scene's timing clock when it has one.
    """
    driver = field_driver(scene)
    if driver is None:
        driver = FieldDriver(scene)
        _keep(scene, driver)
        drive(scene, driver)
    driver.hold(drawing)
    return driver


# A scene that declares stepped timing runs its field driver from its clock.
register_driver(field_driver)
