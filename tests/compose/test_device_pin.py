"""How a process names its GPU device (:func:`arachne.compose.device.pin`):
in a child forked for it, so that the process itself uses no Vulkan and a
render's workers forked from it each open a device of their own; here,
once the process has used its device, or the child finds it used, or a
thread is alive beside the one asking.

A test runner's process may keep a thread of its own, so the pins read in
a child are read in a fresh interpreter, whose one thread is the one
asking.
"""

from __future__ import annotations

import json
import os
import threading

from arachne.compose import device

from .conftest import PIN, run_child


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


def pinned_alone(door: str) -> dict:
    """``door``'s pin, through :func:`~arachne.compose.device.pin`, in a
    fresh interpreter: what it gave or raised, the interpreter's process,
    and whether that process used its device.
    """
    code = f"""
import json, os
from arachne.compose import device
from tests.compose.test_device_pin import {door}

device.door = {door}()
try:
    found = {{"pin": device.pin()}}
except Exception as error:
    found = {{"raised": type(error).__name__, "message": str(error)}}
found.update(pid=str(os.getpid()), in_use=device.in_use())
print(json.dumps(found))
"""
    return json.loads(run_child(code))


def test_the_pin_is_read_in_a_child_and_the_process_uses_no_device():
    found = pinned_alone("_Named")
    assert found["pin"]["driver"] != found["pid"]
    assert found["in_use"] is False


def test_a_process_whose_device_was_used_before_names_it_itself():
    found = pinned_alone("_UsedBefore")
    assert found["pin"] == {**PIN, "driver": found["pid"]}
    assert found["in_use"] is True


def test_what_the_door_raises_in_the_child_is_raised_as_itself():
    found = pinned_alone("_Broken")
    assert (found["raised"], found["message"]) == ("LookupError", "no adapter list")
    assert found["in_use"] is False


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
