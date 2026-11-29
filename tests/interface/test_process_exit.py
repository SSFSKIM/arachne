"""How the command line's process ends after a render: through the real
process entries (the console script and ``python -m arachne``), in a
subprocess each. A render that succeeds ends with the exit functions run and
the final collection skipped; a render that leaves another thread alive, one
run with the switch set and one that fails end the normal way.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import av
import pytest

#: The variable that turns the fast exit off, named in ``arachne render
#: --help``.
SWITCH = "ARACHNE_NO_FAST_EXIT"
FAST = "Exiting fast"
NORMAL = "Exiting the normal way"

SCENES = textwrap.dedent(
    """\
    import atexit
    import os
    import threading
    import time
    from pathlib import Path

    from arachne import FadeIn, Scene, Square

    MARKERS = Path(os.environ["EXIT_TEST_MARKERS"])


    class Tiny(Scene):
        def construct(self):
            self.play(FadeIn(Square()), run_time=0.2)


    class RegistersExitFunction(Scene):
        def construct(self):
            atexit.register((MARKERS / "atexit").write_text, "ran")
            self.play(FadeIn(Square()), run_time=0.2)


    class LeavesThread(Scene):
        def construct(self):
            def finish():
                time.sleep(1)
                (MARKERS / "thread").write_text("finished")

            threading.Thread(target=finish, name="left-behind").start()
            self.play(FadeIn(Square()), run_time=0.2)


    class Fails(Scene):
        def construct(self):
            self.play(FadeIn(Square()), run_time=0.2)
            raise RuntimeError("construct failed on purpose")
    """
)


def _console_script() -> list[str]:
    found = shutil.which("arachne", path=os.fspath(Path(sys.executable).parent))
    assert found, "the console script is installed beside the interpreter"
    return [found]


ENTRIES = {
    "module": lambda: [sys.executable, "-m", "arachne"],
    "console-script": _console_script,
}


def _render(
    tmp_path: Path,
    scene: str,
    *,
    entry: str = "module",
    switch: str | None = None,
) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Render ``scene`` through ``entry`` at low quality, logging at DEBUG;
    return the finished process and the media directory.
    """
    scenes = tmp_path / "exit_scenes.py"
    scenes.write_text(SCENES)
    markers = tmp_path / "markers"
    markers.mkdir(exist_ok=True)
    media = tmp_path / "media"
    env = {**os.environ, "EXIT_TEST_MARKERS": os.fspath(markers), "COLUMNS": "200"}
    env.pop(SWITCH, None)
    if switch is not None:
        env[SWITCH] = switch
    command = [
        *ENTRIES[entry](),
        "-ql",
        "-v",
        "DEBUG",
        "--media_dir",
        os.fspath(media),
        os.fspath(scenes),
        scene,
    ]
    finished = subprocess.run(
        command,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        timeout=120,
    )
    return finished, media


def _movie(media: Path, scene: str) -> Path:
    return media / "videos" / "exit_scenes" / "480p15" / f"{scene}.mp4"


def _frames(movie: Path) -> int:
    with av.open(os.fspath(movie)) as container:
        return sum(1 for _ in container.decode(video=0))


@pytest.mark.parametrize("entry", list(ENTRIES))
def test_a_render_that_succeeds_exits_fast(tmp_path, entry):
    finished, media = _render(tmp_path, "Tiny", entry=entry)
    assert finished.returncode == 0, finished.stdout + finished.stderr
    # The movie is whole: it opens, and holds the play's frames (0.2 s at 15
    # frames per second).
    assert _frames(_movie(media, "Tiny")) == 3
    # The log reached its last line, the exit's own, written after the
    # render's.
    lines = [line.strip() for line in finished.stdout.splitlines() if line.strip()]
    assert any("Played 1 animations" in line for line in lines), finished.stdout
    assert FAST in lines[-1], finished.stdout
    assert NORMAL not in finished.stdout


def test_the_exit_functions_run_before_a_fast_exit(tmp_path):
    finished, media = _render(tmp_path, "RegistersExitFunction")
    assert finished.returncode == 0, finished.stdout + finished.stderr
    assert FAST in finished.stdout
    assert (tmp_path / "markers" / "atexit").read_text() == "ran"


def test_another_thread_alive_takes_the_normal_way(tmp_path):
    finished, media = _render(tmp_path, "LeavesThread")
    assert finished.returncode == 0, finished.stdout + finished.stderr
    assert NORMAL in finished.stdout
    assert "left-behind" in finished.stdout
    assert FAST not in finished.stdout
    # The interpreter waited for the thread, as a normal exit does.
    assert (tmp_path / "markers" / "thread").read_text() == "finished"
    assert _frames(_movie(media, "LeavesThread")) == 3


def test_the_switch_takes_the_normal_way(tmp_path):
    finished, media = _render(tmp_path, "RegistersExitFunction", switch="1")
    assert finished.returncode == 0, finished.stdout + finished.stderr
    assert NORMAL in finished.stdout
    assert SWITCH in finished.stdout
    assert FAST not in finished.stdout
    assert (tmp_path / "markers" / "atexit").read_text() == "ran"


def test_a_failing_render_exits_nonzero_the_normal_way(tmp_path):
    finished, media = _render(tmp_path, "Fails")
    assert finished.returncode == 1
    output = finished.stdout + finished.stderr
    assert "construct failed on purpose" in output
    assert FAST not in output
