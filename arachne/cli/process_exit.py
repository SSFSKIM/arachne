"""How the command line's process ends after a render that succeeded.

A render leaves a large heap behind it, and the interpreter's own way out,
its final collection and the teardown of every module, takes time that
grows with that heap: seconds per scene. Nothing a render writes waits on
it. So the process entry (:func:`arachne.__main__.entry`, the console
script's and ``python -m arachne``'s) ends a process whose render succeeded
with :func:`fast` instead. It takes the interpreter's own steps up to that
collection, in its order: it waits for the threads (``threading._shutdown``,
which also shuts the thread pools), runs the registered exit functions
(among them logging's shutdown, and what saves coverage data, removes
temporary directories and runs the cleanups of the libraries the engine
uses) and flushes the standard streams; then it ends the process with
:func:`os._exit`, with the status the interpreter would have given.

The rest ends the normal way: a command other than ``render``, a render that
failed (any status but 0, any exception) or rendered less than it was asked
for, a process with a non-daemon thread alive besides the main one, and any
process run with :data:`SWITCH` set, for profilers and for diagnosis. Only
the entry calls :func:`fast`; :func:`~arachne.cli.render.commands.render`,
the command group and everything else importable return or exit as before.
"""

from __future__ import annotations

__all__ = ["SWITCH", "fast", "note_rendered"]

import atexit
import os
import sys
import threading
import traceback
from typing import Any

from arachne._config import logger

#: The environment variable that, set to anything but ``""`` or ``"0"``,
#: makes a render's process end the normal way.
SWITCH = "ARACHNE_NO_FAST_EXIT"

#: The status the interpreter ends with when it cannot flush a standard
#: stream on its way out.
FLUSH_FAILED = 120

_rendered = False


def note_rendered() -> None:
    """Note that the ``render`` command rendered every scene it was asked
    for, at least one, written and closed: the last thing it does then.
    """
    global _rendered
    _rendered = True


def _threads_alive() -> list[str]:
    """The names of the non-daemon threads alive, other than the main one."""
    main = threading.main_thread()
    return [
        thread.name
        for thread in threading.enumerate()
        if thread is not main and not thread.daemon and thread.is_alive()
    ]


def _report(source: Any, error: BaseException) -> None:
    """Write ``error`` to the standard error as an exception the
    interpreter ignores in ``source``.
    """
    try:
        print(f"Exception ignored in: {source!r}", file=sys.stderr)
        traceback.print_exception(error, file=sys.stderr)
    except BaseException:  # noqa: BLE001 (nowhere left to report it)
        pass


def _closed(stream: Any) -> bool:
    try:
        return bool(stream.closed)
    except BaseException:  # noqa: BLE001 (a stream that cannot say is open)
        return False


def _flush_standard_streams() -> int:
    """Flush the standard output, then the standard error, as the
    interpreter does once its exit functions have run: each read from
    :mod:`sys` when its turn comes (a flush may replace the other); a
    failure on either, an interrupt included, gives :data:`FLUSH_FAILED`,
    one on the output reported; 0 otherwise.
    """
    status = 0
    for name in ("stdout", "stderr"):
        stream = getattr(sys, name, None)
        if stream is None or _closed(stream):
            continue
        try:
            stream.flush()
        except BaseException as error:  # noqa: BLE001
            status = FLUSH_FAILED
            if name == "stdout":
                _report(stream, error)
    return status


def fast() -> None:
    """End this process now, without the final collection and teardown,
    when the ``render`` command succeeded and nothing calls for the normal
    way; otherwise return, and the caller exits normally. Called by the
    process entry only, once the command line has exited with status 0.
    """
    if not _rendered:
        return
    if os.environ.get(SWITCH, "") not in ("", "0"):
        logger.debug("Exiting the normal way: %s is set.", SWITCH)
        return
    alive = _threads_alive()
    if alive:
        logger.debug("Exiting the normal way: threads alive: %s.", ", ".join(alive))
        return
    logger.debug(
        "Exiting fast, without the final collection (%s=1 exits the normal way).",
        SWITCH,
    )
    # The interpreter's own first step: the threading module's exit
    # functions (the pools' shutdown), then a wait for every non-daemon
    # thread, a thread still clearing its state included. Whatever it
    # raises, a SystemExit or an interrupt included, is reported and leaves
    # the status as it was.
    try:
        threading._shutdown()  # type: ignore[attr-defined]
    except BaseException as error:  # noqa: BLE001
        _report(threading, error)
    atexit._run_exitfuncs()
    os._exit(_flush_standard_streams())
