"""How the command line's process ends after a render that succeeded.

A render leaves a large heap behind it, and the interpreter's own way out,
its final collection and the teardown of every module, takes time that
grows with that heap: seconds per scene. Nothing a render writes waits on
it. So the process entry (:func:`arachne.__main__.entry`, the console
script's and ``python -m arachne``'s) ends a process whose render succeeded
with :func:`fast` instead: it runs the registered exit functions (what saves
coverage data, removes temporary directories and runs the cleanups of the
libraries the engine uses), shuts logging down, flushes the standard
streams, and ends the process with :func:`os._exit`, skipping only the
collection and the teardown.

The rest ends the normal way: a command other than ``render``, a render that
failed (any status but 0, any exception), a process with a non-daemon thread
alive besides the main one (the interpreter would wait for it), and any
process run with :data:`SWITCH` set, for profilers and for diagnosis. Only
the entry calls :func:`fast`; :func:`~arachne.cli.render.commands.render`,
the command group and everything else importable return or exit as before.
"""

from __future__ import annotations

__all__ = ["SWITCH", "fast", "note_rendered"]

import atexit
import logging
import os
import sys
import threading

from arachne._config import logger

#: The environment variable that, set to anything but ``""`` or ``"0"``,
#: makes a render's process end the normal way.
SWITCH = "ARACHNE_NO_FAST_EXIT"

_rendered = False


def note_rendered() -> None:
    """Note that the ``render`` command rendered every scene it was asked
    for, written and closed: the last thing it does when it succeeds.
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


def fast() -> None:
    """End this process now, with status 0, without the final collection
    and teardown, when the ``render`` command succeeded and nothing calls
    for the normal way; otherwise return, and the caller exits normally.
    Called by the process entry only, once the command line has exited
    with status 0.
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
    atexit._run_exitfuncs()
    logging.shutdown()
    try:
        for stream in (sys.stdout, sys.stderr):
            if stream is not None and not stream.closed:
                stream.flush()
    except Exception:  # noqa: BLE001
        # A stream the interpreter could not flush either: its normal exit
        # reports it and sets the status. The exit functions have run and
        # are cleared, so they do not run twice.
        return
    os._exit(0)
