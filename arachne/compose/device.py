"""The GPU device a process draws on.

:func:`pin` names it without opening it; :func:`compositor` opens it, at
the first GPU-drawn frame and never at import, one at a time per process (a
forked process opens its own). The GPU build is imported only when asked,
and only for a scene on the ``gpu`` route.

A process that has used Vulkan through the GPU build owns it, and a process
forked from it after may open no device (the build refuses it): so that a
render's workers, forked to draw its frames, each open their own, a process
names its device in a child forked for that alone (:func:`pin`) and uses
Vulkan only once it draws. :func:`in_use` tells whether it has: a render's
frames are then drawn in its own process.

A test replaces the way a device is found (:data:`door`) with one onto a
software adapter, which only the GPU build's ``testing`` module opens; no
setting, variable or flag reaches it, and nothing under ``arachne/``
imports that module.
"""

from __future__ import annotations

__all__ = [
    "PIN_DEADLINE_S",
    "DeviceUnanswered",
    "Door",
    "PinMoved",
    "compositor",
    "door",
    "in_use",
    "pin",
]

import os
from collections.abc import Mapping
from typing import Any, Protocol

from arachne import routing


class Door(Protocol):
    """How a process finds its device: the pin of the device it would draw
    on (``None`` when it has none) and, given a frame size, a compositor
    drawing on that device (``None`` when there is none to open).
    """

    def pin(self) -> dict[str, str] | None: ...

    def open(self, width: int, height: int) -> Any: ...


class PinMoved(RuntimeError):
    """The device opened to draw a render is not the one its pin names: the
    host's adapters changed between naming the device and opening it.
    Raised before anything is drawn on it, so that nothing is kept under
    keys whose pin did not draw it. ``pinned`` and ``opened`` are the two
    pins.
    """

    def __init__(self, pinned: Mapping[str, str], opened: Mapping[str, str]) -> None:
        self.pinned = dict(pinned)
        self.opened = dict(opened)
        super().__init__(
            f"the device opened to draw is not the one the render was pinned to"
            f" (pinned {self.pinned}, opened {self.opened}): this host's GPU"
            " changed while it rendered; render again"
        )

    def __reduce__(self) -> tuple[Any, ...]:
        # Made again from its two pins (a worker's failure crosses to the
        # render's process pickled).
        return (type(self), (self.pinned, self.opened))


class DeviceUnanswered(RuntimeError):
    """The child forked to name the device (:func:`pin`) did not answer
    within ``seconds``: the GPU's driver hung as it listed or opened its
    adapters. The child was killed; nothing was drawn, and the render's
    process names no device itself, since a driver that hung in the child
    says nothing of its own.
    """

    def __init__(self, seconds: float) -> None:
        self.seconds = seconds
        super().__init__(
            f"the GPU's driver did not name its device within {seconds:g} s, in"
            " a process forked to ask it, which was ended; nothing was drawn"
        )

    def __reduce__(self) -> tuple[Any, ...]:
        return (type(self), (self.seconds,))


#: How long the child naming the device (:func:`pin`) may take, in seconds.
#: Listing adapters takes a fraction of a second on a GPU and on a software
#: adapter alike, and a few seconds cold (the Vulkan loader reading every
#: driver it has, and the driver starting); a minute is far past any of
#: that, and bounds what a driver that hangs can cost a render.
PIN_DEADLINE_S = 60.0


class _Ordinary:
    """The GPU this process has, through the GPU build's ordinary
    constructor, which opens no software adapter.
    """

    def pin(self) -> dict[str, str] | None:
        return routing.gpu()

    def open(self, width: int, height: int) -> Any:
        try:
            import arachne_gpu
        except ModuleNotFoundError as error:
            if error.name != "arachne_gpu":
                raise
            return None
        try:
            return arachne_gpu.Compositor(width, height)
        except arachne_gpu.NoGpu:
            # The adapter a pin was read from can still fail to open.
            return None


#: The door every device is found through. Only a test replaces it.
door: Door = _Ordinary()

#: Whether this process has used Vulkan through its door, or found it used
#: (:func:`in_use`). A process forked from it inherits the answer.
_used = False

#: The GPU build's error for a process forked from one that used Vulkan.
_FORKED = "arachne_gpu._errors.ForkedProcessError"


def in_use() -> bool:
    """Whether this process has used Vulkan: it opened a compositor, named
    its device itself, or found the device in use as it named it (by code
    of its own, or anything else that reached the GPU build first). A
    process forked from it opens no device.
    """
    return _used


def pin() -> dict[str, str] | None:
    """The pin of the device this process would draw on, or ``None`` when
    it has none (no GPU build, or a build offering no GPU).

    Named in a child forked for it, so that this process does not use
    Vulkan, unless it has already (:func:`in_use`) or has a thread alive
    besides the one asking, beside which no child is forked: it is then
    named here. A child that does not answer within
    :data:`PIN_DEADLINE_S` is ended, and :class:`DeviceUnanswered` raised.
    """
    global _used
    if not _used and hasattr(os, "fork"):
        from arachne.renderer import workers

        if not workers.threads_alive():
            try:
                (found,) = workers.run([_pin_apart], deadline_s=PIN_DEADLINE_S)
            except workers.Overdue as overdue:
                raise DeviceUnanswered(overdue.seconds) from overdue
            except workers.WorkerFailed as failed:
                if failed.kind != _FORKED:
                    # Raised as the door raised it, where it crossed whole.
                    raise (failed.error or failed) from failed
            else:
                pinned: dict[str, str] | None = found["pin"]
                return pinned
    # This process uses Vulkan from here on, if it had not.
    _used = True
    return door.pin()


def _pin_apart() -> dict[str, Any]:
    """In a child forked for it: the door's pin."""
    return {"pin": door.pin()}


#: The compositor this process draws with, once one is open, and the door
#: it came through.
_held: tuple[Door, Any] | None = None


def compositor(width: int, height: int) -> Any:
    """The compositor this process draws ``width`` x ``height`` frames
    with, opened now if need be (a frame of another size lets the one held
    go first), or ``None`` when this host has no GPU to open.
    """
    global _held, _used
    if _held is not None:
        through, held = _held
        if through is door and (held.width, held.height) == (width, height):
            return held
    _held = None
    _used = True
    opened = door.open(width, height)
    if opened is not None:
        _held = (door, opened)
    return opened


def _forget() -> None:
    """A forked process opens a device of its own."""
    global _held
    _held = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget)
