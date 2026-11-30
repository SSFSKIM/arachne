"""A render on the ``gpu`` route asking for workers, made in a process of its
own on the run's device (lavapipe in CI): its process names the device
without using it, so that each worker forked from it opens a device of its
own and draws what one process draws; a process that has used its device
draws the render's frames itself. Either way the render draws, never fails
for the device its workers inherited, and says which it did in the line it
logs (``frames drawn: ...``).
"""

from __future__ import annotations

from pathlib import Path

from ..renderer.test_workers import at, renders
from .conftest import SCENES

SCENE = "BlurredInTwoPlays"

#: Why a process that has used its device draws a worker render itself.
USED = "this process has used its GPU device, and a worker forked from it can open none"


def on_the_device(workers: int, **run) -> dict:
    """A run of ``workers`` workers on the run's device."""
    return {**at(workers), "door": True, **run}


def rendered(tmp_path: Path, name: str, runs: list[dict]) -> list[dict]:
    """``runs`` made one after another in one process of their own."""
    where = tmp_path / name
    where.mkdir()
    return renders(where, SCENE, runs, file=SCENES)


def drew(found: dict, line: str) -> None:
    """``found`` drew its movie and said how, in ``line``, logged once at
    INFO.
    """
    assert found["error"] is None, (found["error_type"], found["error"])
    assert found["movie_exists"]
    assert found["movie"]["off_grid"] == 0
    assert found["frames_drawn"] == line
    assert found["logged"] == [["INFO", line]]


def drawn_here(reason: str) -> str:
    """The line of a render that asked for two workers and drew its frames
    in its own process for ``reason``.
    """
    return f'frames drawn: route=gpu workers=0 asked=2 fallback="{reason}"'


def test_workers_forked_from_a_render_on_the_device_each_open_their_own(tmp_path):
    """Two workers draw the render: what they write is what the render's
    own process draws alone, and that process drew nothing.
    """
    (alone,) = rendered(tmp_path, "alone", [on_the_device(1)])
    (split,) = rendered(tmp_path, "split", [on_the_device(2)])
    drew(alone, "frames drawn: route=gpu workers=0 asked=1")
    drew(split, "frames drawn: route=gpu workers=2 asked=2")
    assert alone["workers"] == []
    assert split["fallback"] is None
    assert len(split["workers"]) == 2
    assert split["drawn"] == []
    assert split["movie"]["frames"] == alone["movie"]["frames"] == alone["drawn"]


def test_a_process_that_drew_on_its_device_draws_a_worker_render_itself(tmp_path):
    """A render with workers after one drawn in the same process: its
    frames are drawn there, as the first render's were, and no worker is
    forked to draw them.
    """
    first, again = rendered(tmp_path, "again", [on_the_device(1), on_the_device(2)])
    drew(first, "frames drawn: route=gpu workers=0 asked=1")
    drew(again, drawn_here(USED))
    assert again["fallback"] == USED
    assert again["workers"] == []
    assert again["movie"]["frames"] == first["movie"]["frames"] == again["drawn"]


def test_a_process_whose_own_code_opened_a_device_draws_a_worker_render_itself(
    tmp_path,
):
    """A compositor opened through the GPU build before the render, not
    through the engine: the render finds the device in use and draws its
    frames in its own process.
    """
    (alone,) = rendered(tmp_path, "alone", [on_the_device(1)])
    (used,) = rendered(tmp_path, "used", [on_the_device(2, gpu_used=True)])
    drew(used, drawn_here(USED))
    assert used["fallback"] == USED
    assert used["workers"] == []
    assert used["movie"]["frames"] == alone["movie"]["frames"] == used["drawn"]


def test_a_process_with_a_thread_alive_draws_a_worker_render_itself(tmp_path):
    """A thread alive beside the render's: no child is forked to name the
    device, nor any worker to draw, and the render's own process draws
    what one process draws.
    """
    (alone,) = rendered(tmp_path, "alone", [on_the_device(1)])
    (held,) = rendered(tmp_path, "held", [on_the_device(2, thread=True)])
    reason = held["fallback"]
    assert reason is not None
    assert "thread" in reason
    assert "held" in reason
    drew(held, drawn_here(reason))
    assert held["workers"] == []
    assert held["forks"] == 0
    assert held["movie"]["frames"] == alone["movie"]["frames"] == held["drawn"]
