"""How a process names its GPU device (:func:`arachne.compose.device.pin`):
in a child forked for it, so that the process itself uses no Vulkan and a
render's workers forked from it each open a device of their own; here,
once the process has used its device, or the child finds it used, or a
thread is alive beside the one asking.
"""

from __future__ import annotations

import os
import threading

import pytest

from arachne.compose import device

from .conftest import PIN


class _Named:
    """A host whose device's pin names the process that read it."""

    def pin(self) -> dict[str, str]:
        return {**PIN, "driver": str(os.getpid())}

    def open(self, width: int, height: int) -> None:
        return None


class ForkedProcessError(RuntimeError):
    """The GPU build's refusal of a process forked from one that used
    Vulkan, by its qualified name.
    """


ForkedProcessError.__module__ = "arachne_gpu._errors"


class _UsedBefore(_Named):
    """A host whose device this process used before it was asked for its
    pin, as code of its own may: a child forked from it is refused.
    """

    def __init__(self) -> None:
        self.parent = os.getpid()

    def pin(self) -> dict[str, str]:
        if os.getpid() != self.parent:
            raise ForkedProcessError("forked after its parent used the GPU build")
        return super().pin()


class _Broken(_Named):
    def pin(self) -> dict[str, str]:
        raise LookupError("no adapter list")


def test_the_pin_is_read_in_a_child_and_the_process_uses_no_device(
    monkeypatch, unused_device
):
    monkeypatch.setattr(device, "door", _Named())
    pinned = device.pin()
    assert pinned is not None
    assert pinned["driver"] != str(os.getpid())
    assert not device.in_use()


def test_a_process_whose_device_was_used_before_names_it_itself(
    monkeypatch, unused_device
):
    monkeypatch.setattr(device, "door", _UsedBefore())
    assert device.pin() == {**PIN, "driver": str(os.getpid())}
    assert device.in_use()


def test_a_process_that_used_its_device_names_it_itself(monkeypatch, unused_device):
    monkeypatch.setattr(device, "door", _Named())
    device.compositor(8, 8)
    assert device.in_use()
    assert device.pin() == {**PIN, "driver": str(os.getpid())}


def test_a_process_with_a_thread_alive_names_its_device_itself(
    monkeypatch, unused_device
):
    monkeypatch.setattr(device, "door", _Named())
    held = threading.Event()
    thread = threading.Thread(target=held.wait, name="held", daemon=True)
    thread.start()
    try:
        assert device.pin() == {**PIN, "driver": str(os.getpid())}
    finally:
        held.set()
        thread.join()
    assert device.in_use()


def test_what_the_door_raises_in_the_child_is_raised_as_itself(
    monkeypatch, unused_device
):
    monkeypatch.setattr(device, "door", _Broken())
    with pytest.raises(LookupError, match="no adapter list"):
        device.pin()
    assert not device.in_use()
