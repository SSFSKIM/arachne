"""A frame's objects are named by their stable ids (``path:line#n``), which
the oracle and the parity kit read: each record names its objects by the
origins its own execution gave them, however many executions the process
ran since.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from . import reuse_scenes

SCENES = Path(reuse_scenes.__file__)
SETTINGS = {"frame_rate": 15, "draw_path": "ir_cairo"}


def _square_line() -> int:
    """The line ``StillWait`` makes its square on."""
    lines = SCENES.read_text().splitlines()
    return lines.index("        square = Square(color=BLUE, fill_opacity=0.5)") + 1


def _first_frame(session) -> tuple[list[str], bytes]:
    """The stable ids the session's first frame names, and its delta's bytes."""
    from arachne.frame_ir.painter import painter_for

    session.frame(0)
    sent = [
        painter.last
        for role in ("frames", "static")
        if (painter := painter_for(session.record, "ir_cairo", role)).last is not None
    ]
    assert len(sent) == 1
    (delta,) = sent
    return sorted(name for _, name, _ in delta.objects), delta.to_core().to_bytes()


def test_each_session_names_its_objects_by_its_own_execution_s_origins(session_of):
    """Two sessions open in one process: the one executed first names its
    objects as it does alone, by its own lines, not by an origin the later
    execution's table lacks; and so does the later one. Each first frame is
    the delta its scene sends opened alone.
    """
    pytest.importorskip("arachne_core")
    scenes = ("StillWait", "JointTurns")
    alone = {}
    for scene in scenes:
        # Each drawn before the next opens.
        alone[scene] = _first_frame(session_of(scene, SCENES, **SETTINGS))
    assert alone["StillWait"][0] == [f"reuse_scenes.py:{_square_line()}#0"]
    together = [session_of(scene, SCENES, **SETTINGS) for scene in scenes]
    for scene, session in zip(scenes, together, strict=True):
        names, sent = _first_frame(session)
        assert not [name for name in names if name.startswith("?")], (scene, names)
        assert names == alone[scene][0], scene
        assert sent == alone[scene][1], scene
