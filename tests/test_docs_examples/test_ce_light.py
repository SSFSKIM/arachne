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

Each object the stream names carries a stable id and a source made of where
the code that made it stands, ``file@line:col``, and an example's code is
compiled under its block's place in its source file. So each recorded example
runs under the place it had at 07b24b12 (``ce_light_origins.json``, one entry
for each recorded example and no other): its stream is compared as compiled
there, and lines added above the block in its file move no byte.

The examples are drawn at the default lever setting (``speed_levers`` on, as
a user renders), and the stream is compared at it. The levers change no byte
of the stream these examples hand the core: it was checked to be the same
with them off.

A 3D example the oracle predates (:data:`UNRECORDED`) has no recording to be
held to: the frames batching draws of it are held to those its leaves draw
unbatched.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from arachne.frame_ir.core_painter import CorePainter
from arachne.frame_ir.extract import batching
from tests.helpers.parity import assert_within_parity_tolerance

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
    draw = CorePainter.draw

    def run(instancing: bool) -> tuple[dict, bool, int, list[np.ndarray]]:
        sent = hashlib.sha256()
        drawn = hashlib.sha256()
        frames = 0
        batched = False
        # The frames themselves, for an example held to no recording.
        kept: list[np.ndarray] = []

        def digested(self, delta, **kwargs):
            nonlocal frames, batched
            frame = draw(self, delta, **kwargs)
            made = self.last.to_core().to_bytes()
            sent.update(len(made).to_bytes(8, "little"))
            sent.update(made)
            drawn.update(frame.tobytes())
            frames += 1
            if recorded is None:
                kept.append(frame.copy())
            batched |= any(r.kind == "instances" for _, r in self.last.set)
            return frame

        monkeypatch.setattr(CorePainter, "draw", digested)
        monkeypatch.setattr(CorePainter, "instancing", instancing)
        out = tmp_path / ("batched" if instancing else "unbatched")
        out.mkdir()
        with batching() as tally:
            docs.render(example, out, draw_path="core")
        return (
            {
                "frames": frames,
                "deltas": sent.hexdigest(),
                "pixels": drawn.hexdigest(),
            },
            batched,
            tally["factored"],
            kept,
        )

    entry, batched, factored, frames = run(instancing=True)
    assert entry["frames"], f"{example.name}: the core drew no frame"
    if recorded is None:
        # Held to its leaves drawn unbatched: a factored run's frames within
        # the parity tolerance (:mod:`~arachne.frame_ir.instancing`), any
        # other's byte for byte.
        unbatched, _, _, leaves = run(instancing=False)
        assert unbatched["frames"] == entry["frames"]
        if factored:
            for made, theirs in zip(frames, leaves, strict=True):
                assert_within_parity_tolerance(made, theirs)
        else:
            assert unbatched["pixels"] == entry["pixels"]
        return
    if batched:
        # Runs of like leaves reached the core as instances records, which the
        # revision recorded had not: the frames are still its own, and the
        # stream as made, handed on unbatched, is still the stream it was and
        # draws them too. The recorded examples' runs repeat one shape exactly,
        # none factored, and such a run draws its leaves' bytes, so the frames
        # batched and unbatched are one byte for byte.
        assert not factored, f"{example.name}: {factored} leaves factored"
        unbatched = run(instancing=False)[0]
        assert unbatched["pixels"] == entry["pixels"]
        entry["deltas"] = unbatched["deltas"]
    if recorded["deltas"] is None:
        entry["deltas"] = None
    assert entry == recorded
