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
``null`` and not compared.

Each object the stream names carries a stable id and a source made of where
the code that made it stands, ``file@line:col``, and an example's code is
compiled under its block's place in its source file. So each recorded example
runs under the place it had at 07b24b12 (``ce_light_origins.json``, one entry
for each recorded example and no other): its stream is compared as compiled
there, and lines added above the block in its file move no byte.

A 3D example the oracle predates (:data:`UNRECORDED`) has no recording to be
held to: it is drawn on the core in CE's light and must draw frames.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from arachne.frame_ir.core_painter import CorePainter

from . import test_docs_examples as docs
from .collect import DocsExample

DIGESTS = Path(__file__).parent / "ce_light.json"
#: Each recorded example's place at 07b24b12, as its block is compiled.
ORIGINS = Path(__file__).parent / "ce_light_origins.json"
#: The light the examples are drawn in.
LIGHT = {"core_light": "ce"}
#: The 3D examples drawn on the core that the oracle predates, with why.
UNRECORDED = {
    "ConvexHull3DExample": (
        "a frame test since hulls are built in an order of their points alone;"
        " at 07b24b12 its faces followed the hash seed"
    ),
}


def test_the_oracle_and_its_origins_cover_the_3d_examples():
    """Every 3D example drawn on the core is recorded, with the place it was
    recorded at, or is one the oracle predates: none runs under a place of
    its own by default.
    """
    recorded = set(json.loads(DIGESTS.read_text()))
    assert set(json.loads(ORIGINS.read_text())) == recorded
    assert not recorded & set(UNRECORDED)
    assert recorded | set(UNRECORDED) == {e.name for e in docs.CORE_EXAMPLES}


@pytest.mark.parametrize(
    "example", docs.CORE_EXAMPLES, ids=lambda example: example.name
)
def test_a_3d_example_lit_by_ce_is_handed_and_draws_what_it_did(
    example: DocsExample, tmp_path: Path, monkeypatch
) -> None:
    pytest.importorskip("arachne_core")
    recorded = json.loads(DIGESTS.read_text()).get(example.name)
    if recorded is None:
        assert example.name in UNRECORDED, f"{example.name} is not recorded"
    else:
        origin = json.loads(ORIGINS.read_text())[example.name]
        example = dataclasses.replace(example, origin=origin)
    settings = docs._config_test

    def lit(last_frame: bool):
        made = settings(last_frame)
        for key, value in LIGHT.items():
            made[key] = value
        return made

    monkeypatch.setattr(docs, "_config_test", lit)
    sent = hashlib.sha256()
    drawn = hashlib.sha256()
    frames = 0
    draw = CorePainter.draw

    def digested(self, delta, **kwargs):
        nonlocal frames
        frame = draw(self, delta, **kwargs)
        made = self.last.to_core().to_bytes()
        sent.update(len(made).to_bytes(8, "little"))
        sent.update(made)
        drawn.update(frame.tobytes())
        frames += 1
        return frame

    monkeypatch.setattr(CorePainter, "draw", digested)
    docs.render(example, tmp_path, draw_path="core")
    assert frames, f"{example.name}: the core drew no frame"
    if recorded is None:
        return
    entry = {"frames": frames, "deltas": sent.hexdigest(), "pixels": drawn.hexdigest()}
    if recorded["deltas"] is None:
        entry["deltas"] = None
    assert entry == recorded
