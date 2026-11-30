"""A frame's objects are named by their stable ids (``path:line#n``), which
the oracle and the parity kit read: each record names its objects by the
origins its own execution gave them, however many executions the process
ran since.
"""

from __future__ import annotations

import gc
import weakref
from pathlib import Path

import pytest

from ..frame_ir import camera_scenes
from . import reuse_scenes
from .test_restore import RESTORE_SCENES, _state_plays, _unsampled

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
        assert names == alone[scene][0], (scene, names)
        assert sent == alone[scene][1], scene


def test_a_restored_frame_names_its_objects_by_its_own_execution_s_origins(
    session_of, monkeypatch
):
    """A restored frame, drawn by a painter of its own, names the objects
    its record holds as it does with no other execution after its own.
    """
    pytest.importorskip("arachne_core")
    from arachne.frame_ir.painter import IrCairoPainter, painter_for

    sent = []
    draw = IrCairoPainter.draw

    def drawn(painter, delta):
        sent.append((painter, delta))
        return draw(painter, delta)

    monkeypatch.setattr(IrCairoPainter, "draw", drawn)

    def restored_names(session) -> list[str]:
        """The stable ids the restored frame at a play's unsampled instant
        names.
        """
        t = _unsampled(_state_plays(session)[0])[0]
        assert session.state_at(t).answer == "restored"
        sent.clear()
        session.frame(t)
        kept = {
            id(painter_for(session.record, "ir_cairo", role))
            for role in ("frames", "static")
        }
        (delta,) = [delta for painter, delta in sent if id(painter) not in kept]
        return sorted(name for _, name, _ in delta.objects)

    alone = restored_names(session_of("DetachedTracker", RESTORE_SCENES, **SETTINGS))
    assert alone
    first = session_of("DetachedTracker", RESTORE_SCENES, **SETTINGS)
    session_of("StillWait", SCENES, **SETTINGS)
    assert restored_names(first) == alone


def test_a_changed_camera_s_replay_names_its_objects_by_its_own_execution_s_origins(
    session_of, monkeypatch
):
    """A frame replayed through a camera the scene's code changed (described
    from what the camera produced, :mod:`arachne.frame_ir.live`) names the
    objects its record holds as it does with no other execution after its
    own.
    """
    pytest.importorskip("arachne_core")
    from arachne.frame_ir.painter import IrCairoPainter

    sent = []
    draw = IrCairoPainter.draw

    def drawn(painter, delta):
        sent.append(delta)
        return draw(painter, delta)

    monkeypatch.setattr(IrCairoPainter, "draw", drawn)
    scenes = Path(camera_scenes.__file__)

    def first_names(session) -> list[str]:
        sent.clear()
        session.frame(0)
        return sorted({name for delta in sent for _, name, _ in delta.objects})

    alone = first_names(session_of("PatchedSolids", scenes, **SETTINGS))
    assert alone
    first = session_of("PatchedSolids", scenes, **SETTINGS)
    session_of("StillWait", SCENES, **SETTINGS)
    assert first_names(first) == alone


def test_a_closed_stream_lets_go_of_the_origins_it_named_by():
    """A stream closed holds nothing of the record whose origins named its
    objects (a painter is often kept past its drawing).
    """
    from arachne.frame_ir.extract import FrameStream
    from arachne.timeline.origins import origin_of

    class Named:
        def origin(self, mob):
            return origin_of(mob)

    named = Named()
    held = weakref.ref(named)
    stream = FrameStream(origins=named.origin)
    del named
    gc.collect()
    assert held() is not None
    stream.close()
    gc.collect()
    assert held() is None
