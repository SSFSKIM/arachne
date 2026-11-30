"""The moved set of a clip drawn on a device, the launch mode's: a clip
whose manifest lists one file at successive frame indices has not moved
while the index advances inside one file, and has moved (a change of
content, infinitely) where the file changes; a clip of distinct frames
has at every change of index. Collected only where the GPU build is
installed.
"""

from __future__ import annotations

import math
import textwrap
from fractions import Fraction
from pathlib import Path

from arachne.timeline.footprint import moved_between
from tests.assets.helpers import admitted

from .conftest import SMALL, copied, edited

#: Successive frame indices of the repeated clip that list one file.
RUN = 4

SCENE = """\
from arachne import *


class TwoClips(Scene):
    def construct(self):
        repeated = VideoMobject({repeated!r}).shift(LEFT * 2)
        distinct = VideoMobject("fixture:numbered-clip").shift(RIGHT * 2)
        self.add(repeated, distinct)
        repeated.run()
        distinct.run()
        self.wait(1)
"""


def _repeated(tmp_path: Path) -> Path:
    """The test clip with every run of :data:`RUN` indices listing the
    first one's file, admitted.
    """

    def repeat(document: dict) -> None:
        listed = document["media"]["frames"]
        document["media"]["frames"] = [
            dict(listed[k - k % RUN]) for k in range(len(listed))
        ]

    return admitted(edited(copied(tmp_path, "numbered-clip"), repeat))


def _frame_index(state, node_id: str) -> int:
    (found,) = [q.value for q in state.quantities[node_id] if q.name == "media.frame"]
    return int(found)


def test_a_clip_moves_where_the_picture_it_shows_changes(tmp_path, session_of, door):
    scene = tmp_path / "two_clips.py"
    scene.write_text(textwrap.dedent(SCENE.format(repeated=str(_repeated(tmp_path)))))
    session = session_of("TwoClips", scene)
    # The session's frames, at 15 a second: the clips' indices, at 24, advance
    # at every frame.
    instants = [Fraction(k, SMALL["frame_rate"]) for k in range(SMALL["frame_rate"])]
    states = [session.state_at(t) for t in instants]
    repeated, distinct = sorted(
        (n for n in states[0].nodes if n.type == "VideoMobject"),
        key=lambda n: n.screen_box[0],
    )
    inside = 0
    for (a, b), (before, after) in zip(
        zip(instants, instants[1:], strict=False),
        zip(states, states[1:], strict=False),
        strict=True,
    ):
        moved = moved_between(session, a, b)
        shown = [_frame_index(state, repeated.id) for state in (before, after)]
        assert shown[0] != shown[1]
        if shown[0] // RUN == shown[1] // RUN:
            assert moved[repeated.id] == 0.0, (a, b, shown)
            inside += 1
        else:
            assert math.isinf(moved[repeated.id]), (a, b, shown)
        assert math.isinf(moved[distinct.id]), (a, b)
    assert inside >= 3
