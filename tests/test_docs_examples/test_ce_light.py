"""CE's light model stays selectable on the core: under ``core_light = ce`` the
3D examples are handed the stream, byte for byte, and drawn the frames, byte for
byte, that the core was handed and drew before the soft light became its
default.

``ce_light.json`` holds, for each 3D example drawn on the core, how many frames
the core drew and a digest of every delta the core was handed (as XF bytes, in
order) and of every frame it drew, recorded once at the engine revision before
the soft light (07b24b12). It is the oracle, read and never written: no run,
``--set_test`` included, records it again, since what it guards is that nothing
moved since then. The frames are the same bytes on every machine. A few
examples' deltas are not: they carry values the engine computes in floating
point whose last bits depend on the processor, and 07b24b12 hands the core
different bytes for them on different runners. Their deltas are recorded as
``null`` and not compared. Where runs of like leaves reach the core as
instances records (:mod:`~arachne.frame_ir.instancing`, which that revision
did not have), its frames are still compared as drawn, and its deltas as the
stream hands them on unbatched.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from arachne.frame_ir.core_painter import CorePainter

from . import test_docs_examples as docs
from .collect import DocsExample

DIGESTS = Path(__file__).parent / "ce_light.json"
#: The light the examples are drawn in.
LIGHT = {"core_light": "ce"}


@pytest.mark.parametrize(
    "example", docs.CORE_EXAMPLES, ids=lambda example: example.name
)
def test_a_3d_example_lit_by_ce_is_handed_and_draws_what_it_did(
    example: DocsExample, tmp_path: Path, monkeypatch
) -> None:
    pytest.importorskip("arachne_core")
    settings = docs._config_test

    def lit(last_frame: bool):
        made = settings(last_frame)
        for key, value in LIGHT.items():
            made[key] = value
        return made

    monkeypatch.setattr(docs, "_config_test", lit)
    draw = CorePainter.draw

    def run(instancing: bool) -> tuple[dict, bool]:
        sent = hashlib.sha256()
        drawn = hashlib.sha256()
        frames = 0
        batched = False

        def digested(self, delta, **kwargs):
            nonlocal frames, batched
            frame = draw(self, delta, **kwargs)
            made = self.last.to_core().to_bytes()
            sent.update(len(made).to_bytes(8, "little"))
            sent.update(made)
            drawn.update(frame.tobytes())
            frames += 1
            batched |= any(r.kind == "instances" for _, r in self.last.set)
            return frame

        monkeypatch.setattr(CorePainter, "draw", digested)
        monkeypatch.setattr(CorePainter, "instancing", instancing)
        out = tmp_path / ("batched" if instancing else "unbatched")
        out.mkdir()
        docs.render(example, out, draw_path="core")
        return {
            "frames": frames,
            "deltas": sent.hexdigest(),
            "pixels": drawn.hexdigest(),
        }, batched

    entry, batched = run(instancing=True)
    assert entry["frames"], f"{example.name}: the core drew no frame"
    if batched:
        # Runs of like leaves reached the core as instances records, which the
        # revision recorded had not: the frames are still its own, and the
        # stream as made, handed on unbatched, is still the stream it was and
        # draws them too.
        unbatched = run(instancing=False)[0]
        assert unbatched["pixels"] == entry["pixels"]
        entry["deltas"] = unbatched["deltas"]
    recorded = json.loads(DIGESTS.read_text())[example.name]
    if recorded["deltas"] is None:
        entry["deltas"] = None
    assert entry == recorded
