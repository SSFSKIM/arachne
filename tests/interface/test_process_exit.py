"""How the command line's process ends after a render: through the real
process entries (the console script and ``python -m arachne``), in a
subprocess each. A render that succeeds ends as the interpreter's own exit
would, down to its status, without the final collection and module teardown;
a render that leaves another thread alive, one run with the switch set, one
that fails and one that renders less than it was asked for end the normal
way.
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
    import io
    import logging
    import os
    import sys
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    from arachne import FadeIn, Scene, Square

    MARKERS = Path(os.environ["EXIT_TEST_MARKERS"])

    #: Outlives the threads whose values it holds, so that a value is let go
    #: of in its own thread's cleanup.
    HELD = threading.local()


    def play(scene):
        scene.play(FadeIn(Square()), run_time=0.2)


    class Tiny(Scene):
        def construct(self):
            def tails():
                # Buffered, unflushed and after the last log line: only a
                # flush on the way out delivers them.
                sys.stdout.write("stdout-tail")
                sys.stderr.write("stderr-tail")

            atexit.register(tails)
            play(self)


    class RegistersExitFunction(Scene):
        def construct(self):
            atexit.register((MARKERS / "atexit").write_text, "ran")
            play(self)


    class LeavesThread(Scene):
        def construct(self):
            def finish():
                # Until the interpreter begins to shut down.
                threading.main_thread().join()
                (MARKERS / "thread").write_text("finished")

            threading.Thread(target=finish, name="left-behind").start()
            play(self)


    class ThreadInCleanup(Scene):
        def construct(self):
            cleaning = threading.Event()

            class Farewell:
                def __del__(self):
                    cleaning.set()
                    threading.main_thread().join()
                    (MARKERS / "cleanup").write_text("finished")

            def run():
                HELD.farewell = Farewell()

            # Its run returns at once; its thread state is cleared, and the
            # value let go of, after it has left threading.enumerate().
            threading.Thread(target=run, name="cleaning-up").start()
            assert cleaning.wait(60)
            play(self)


    class ExitFunctionSubmits(Scene):
        def construct(self):
            executor = ThreadPoolExecutor(max_workers=1)

            def submit():
                try:
                    executor.submit((MARKERS / "submitted").write_text, "ran")
                except RuntimeError:
                    (MARKERS / "rejected").write_text("rejected")

            atexit.register(submit)
            play(self)


    class ClosesOnce(logging.Handler):
        def __init__(self):
            super().__init__()
            self.closes = 0

        def emit(self, record):
            pass

        def close(self):
            self.closes += 1
            if self.closes > 1:
                raise RuntimeError("handler closed twice")
            super().close()


    class HandlerClosedOnce(Scene):
        def construct(self):
            logging.getLogger("exit-test").addHandler(ClosesOnce())
            play(self)


    class FlushFailsOnce:
        failure = BrokenPipeError("the first flush on the way out fails")

        def __init__(self, inner):
            self.inner = inner
            self.armed = False

        def __getattr__(self, name):
            return getattr(self.inner, name)

        def write(self, text):
            return self.inner.write(text)

        def flush(self):
            if self.armed:
                self.armed = False
                raise self.failure
            return self.inner.flush()


    class FlushInterruptedOnce(FlushFailsOnce):
        failure = KeyboardInterrupt()


    class FlushReplacesStderr(FlushFailsOnce):
        def flush(self):
            if self.armed:
                self.armed = False
                # A standard error installed during the output's flush, its
                # tail still in its buffer; the one it replaces holds nothing
                # more.
                sys.stderr.flush()
                replacement = io.TextIOWrapper(
                    io.BufferedWriter(io.FileIO(os.dup(2), "w"))
                )
                replacement.write("replacement-stderr-tail")
                sys.stderr = replacement
            return self.inner.flush()


    def wrap_stdout(kind):
        sys.stdout = wrapper = kind(sys.stdout)
        # Armed for the flush on the way out only.
        atexit.register(setattr, wrapper, "armed", True)


    class StdoutFlushFails(Scene):
        def construct(self):
            wrap_stdout(FlushFailsOnce)
            play(self)


    class StdoutFlushInterrupted(Scene):
        def construct(self):
            wrap_stdout(FlushInterruptedOnce)
            play(self)


    class StdoutFlushReplacesStderr(Scene):
        def construct(self):
            wrap_stdout(FlushReplacesStderr)
            play(self)


    class ThreadingHookExits(Scene):
        def construct(self):
            threading._register_atexit(sys.exit, 7)
            atexit.register((MARKERS / "atexit").write_text, "ran")
            play(self)


    class Fails(Scene):
        def construct(self):
            play(self)
            raise RuntimeError("construct failed on purpose")
    """
)

NO_SCENES = "from arachne import Scene\n"

TWO_SCENES = textwrap.dedent(
    """\
    from arachne import FadeIn, Scene, Square


    class One(Scene):
        def construct(self):
            self.play(FadeIn(Square()), run_time=0.2)


    class Two(Scene):
        def construct(self):
            self.play(FadeIn(Square()), run_time=0.2)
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
    *scenes: str,
    entry: str = "module",
    switch: str | None = None,
    source: str = SCENES,
    flags: tuple[str, ...] = (),
) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Render ``scenes`` of ``source`` through ``entry`` at low quality,
    logging at DEBUG, with ``flags`` besides; return the finished process
    and the media directory.
    """
    path = tmp_path / "exit_scenes.py"
    path.write_text(source)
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
        *flags,
        "--media_dir",
        os.fspath(media),
        os.fspath(path),
        *scenes,
    ]
    finished = subprocess.run(
        command,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        stdin=subprocess.DEVNULL,
        timeout=120,
    )
    return finished, media


def _marker(tmp_path: Path, name: str) -> str | None:
    path = tmp_path / "markers" / name
    return path.read_text() if path.exists() else None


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
    # The exit's own line is the log's last; after it, what an exit function
    # left unflushed on either stream still arrives.
    assert finished.stdout.endswith("stdout-tail"), finished.stdout
    assert finished.stderr.endswith("stderr-tail"), finished.stderr
    lines = [line.strip() for line in finished.stdout.splitlines() if line.strip()]
    assert any("Played 1 animations" in line for line in lines), finished.stdout
    assert FAST in lines[-2], finished.stdout
    assert NORMAL not in finished.stdout


def test_the_exit_functions_run_before_a_fast_exit(tmp_path):
    finished, media = _render(tmp_path, "RegistersExitFunction")
    assert finished.returncode == 0, finished.stdout + finished.stderr
    assert FAST in finished.stdout
    assert _marker(tmp_path, "atexit") == "ran"


def test_another_thread_alive_takes_the_normal_way(tmp_path):
    finished, media = _render(tmp_path, "LeavesThread")
    assert finished.returncode == 0, finished.stdout + finished.stderr
    assert NORMAL in finished.stdout
    assert "left-behind" in finished.stdout
    assert FAST not in finished.stdout
    # The thread saw the interpreter begin to shut down, and was waited for.
    assert _marker(tmp_path, "thread") == "finished"
    assert _frames(_movie(media, "LeavesThread")) == 3


def test_a_thread_still_in_its_cleanup_is_waited_for(tmp_path):
    finished, media = _render(tmp_path, "ThreadInCleanup")
    assert finished.returncode == 0, finished.stdout + finished.stderr
    assert _marker(tmp_path, "cleanup") == "finished"


def test_an_exit_function_cannot_start_work_after_shutdown(tmp_path):
    # As in a normal exit, the pools are shut before the exit functions run.
    finished, media = _render(tmp_path, "ExitFunctionSubmits")
    assert finished.returncode == 0, finished.stdout + finished.stderr
    assert _marker(tmp_path, "rejected") == "rejected"
    assert _marker(tmp_path, "submitted") is None


def test_logging_is_shut_down_once(tmp_path):
    finished, media = _render(tmp_path, "HandlerClosedOnce")
    assert finished.returncode == 0, finished.stdout + finished.stderr
    assert "handler closed twice" not in finished.stderr


def test_a_failed_flush_on_the_way_out_gives_the_normal_status(tmp_path):
    # The interpreter's own exit reports the failure and ends with status
    # 120, however a later flush fares; the fast exit ends the same way.
    normal, _ = _render(tmp_path, "StdoutFlushFails", switch="1")
    assert normal.returncode == 120, normal.stdout + normal.stderr
    assert "BrokenPipeError" in normal.stderr
    fast, _ = _render(tmp_path, "StdoutFlushFails")
    assert FAST in fast.stdout
    assert fast.returncode == 120, fast.stdout + fast.stderr
    assert "BrokenPipeError" in fast.stderr


def test_an_interrupted_flush_on_the_way_out_gives_the_normal_status(tmp_path):
    # Like any failure to flush a standard stream on the way out: reported,
    # and status 120, not the interrupt's.
    normal, _ = _render(tmp_path, "StdoutFlushInterrupted", switch="1")
    assert normal.returncode == 120, normal.stdout + normal.stderr
    assert "KeyboardInterrupt" in normal.stderr
    fast, _ = _render(tmp_path, "StdoutFlushInterrupted")
    assert FAST in fast.stdout
    assert fast.returncode == 120, fast.stdout + fast.stderr
    assert "KeyboardInterrupt" in fast.stderr


def test_a_threading_exit_hook_that_exits_does_not_set_the_status(tmp_path):
    # The interpreter reports what the threading module's shutdown raised,
    # and goes on to the exit functions with the status it had.
    normal, _ = _render(tmp_path, "ThreadingHookExits", switch="1")
    assert normal.returncode == 0, normal.stdout + normal.stderr
    assert _marker(tmp_path, "atexit") == "ran"
    (tmp_path / "markers" / "atexit").unlink()
    fast, _ = _render(tmp_path, "ThreadingHookExits")
    assert FAST in fast.stdout
    assert fast.returncode == 0, fast.stdout + fast.stderr
    assert "SystemExit" in fast.stderr
    assert _marker(tmp_path, "atexit") == "ran"


def test_a_standard_error_installed_while_flushing_is_flushed(tmp_path):
    # The interpreter reads each stream when it comes to flush it.
    normal, _ = _render(tmp_path, "StdoutFlushReplacesStderr", switch="1")
    assert normal.returncode == 0, normal.stdout + normal.stderr
    assert normal.stderr.endswith("replacement-stderr-tail"), normal.stderr
    fast, _ = _render(tmp_path, "StdoutFlushReplacesStderr")
    assert FAST in fast.stdout
    assert fast.returncode == 0, fast.stdout + fast.stderr
    assert fast.stderr.endswith("replacement-stderr-tail"), fast.stderr


def test_the_switch_takes_the_normal_way(tmp_path):
    finished, media = _render(tmp_path, "RegistersExitFunction", switch="1")
    assert finished.returncode == 0, finished.stdout + finished.stderr
    assert NORMAL in finished.stdout
    assert SWITCH in finished.stdout
    assert FAST not in finished.stdout
    assert _marker(tmp_path, "atexit") == "ran"


def test_a_failing_render_exits_nonzero_the_normal_way(tmp_path):
    finished, media = _render(tmp_path, "Fails")
    assert finished.returncode == 1
    output = finished.stdout + finished.stderr
    assert "construct failed on purpose" in output
    assert FAST not in output


def test_a_file_without_scenes_exits_the_normal_way(tmp_path):
    finished, media = _render(tmp_path, source=NO_SCENES)
    assert finished.returncode == 0, finished.stdout + finished.stderr
    assert "no scenes" in finished.stdout
    assert FAST not in finished.stdout


def test_a_scene_not_found_exits_the_normal_way(tmp_path):
    finished, media = _render(tmp_path, "Tiny", "Typo")
    assert finished.returncode == 0, finished.stdout + finished.stderr
    assert _frames(_movie(media, "Tiny")) == 3
    assert "Typo is not in the script" in finished.stdout
    assert FAST not in finished.stdout


def test_writing_all_scenes_ignores_the_names_given(tmp_path):
    # With --write_all every scene is rendered whatever names follow, so
    # none of them was asked for and missed.
    finished, media = _render(tmp_path, "Typo", source=TWO_SCENES, flags=("-a",))
    assert finished.returncode == 0, finished.stdout + finished.stderr
    assert _frames(_movie(media, "One")) == 3
    assert _frames(_movie(media, "Two")) == 3
    assert FAST in finished.stdout
