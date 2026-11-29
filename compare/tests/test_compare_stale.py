"""The stale detector, a decided list of frames, and the cluster rule on a handed-in mask.

Stale: between two consecutive frames, the record moved a drawable and its picture is
painted where it was. Each test asserts the exact set of codes it gives.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
from arachne_compare import (
    ArrayFrames,
    ChangedSet,
    Footprint,
    HandedMaps,
    ObjectMap,
    Thresholds,
    clusters,
    compare,
    sample,
    stale,
    structural,
)
from compare_plants import DOT, Shape, busy, handed, rect, render, renderers, stripes

FPS = Fraction(15)
STALE_FIX = (
    "Find why the object is painted from an earlier state: the record moved it "
    "between these two frames and its picture did not change."
)

PANEL = rect("panel", 200, 40, 240, 70, (250, 120, 40))
DISC = rect("disc", 60, 150, 90, 180, (90, 200, 120))
CLIP = Shape(
    "clip",
    (((300.0, 150.0), (380.0, 150.0), (380.0, 220.0), (300.0, 220.0)),),
    texture=stripes,
)


def whole(found: ObjectMap, *, but: frozenset[str] = frozenset()) -> ObjectMap:
    """The map with every footprint marked whole, except those named in ``but``."""
    return ObjectMap(
        found.size,
        {
            name: replace(footprint, whole=name not in but)
            for name, footprint in found.objects.items()
        },
        found.complete,
    )


def pair(
    first,
    second,
    moved,
    *,
    changed=None,
    camera=False,
    thresholds=Thresholds(),
    sampled=None,
):
    """Two consecutive frames of one sequence, compared with themselves (``same``).

    ``first`` and ``second`` are each a frame and its map. ``moved`` is the record's
    moved set for the pair.
    """
    frames = ArrayFrames([first[0], second[0]], FPS)
    maps = HandedMaps({0: first[1], 1: second[1]}, {0: first[1], 1: second[1]})
    ids = frozenset(changed if changed is not None else moved)
    return compare(
        frames,
        frames,
        mode="same",
        maps=maps,
        changed=lambda a, b: ChangedSet(ids, camera=camera),
        moved=lambda a, b: dict(moved),
        plays=[(0, 2)],
        fps=FPS,
        seed=0,
        key="stale",
        thresholds=thresholds,
        sampled=sampled,
    )


def drawn(shapes, *, but=frozenset()):
    frame, found = render(shapes)
    return frame, whole(found, but=but)


def test_a_held_object_is_stale():
    # The record moved the panel 5 pixels; frame 1 is frame 0 again.
    before = drawn([PANEL, DISC])
    verdict = pair(before, before, {"panel": 5.0})
    assert verdict.codes == {"gate.stale"}
    (finding,) = verdict.findings
    assert finding.object == "panel"
    assert (finding.frame, finding.t) == (1, Fraction(1, 15))
    assert finding.box == (200, 40, 240, 70)
    assert finding.fix == STALE_FIX
    assert finding.detail == {"pixels": 1200, "move": 5.0}
    assert verdict.counts["stale_untested"] == 0


def test_a_held_object_carries_its_source_line():
    frame, found = drawn([PANEL])
    sourced = ObjectMap(
        found.size,
        {"panel": replace(found.objects["panel"], source="scene.py:12")},
        True,
    )
    verdict = pair((frame, sourced), (frame, sourced), {"panel": 5.0})
    assert [f.source_line for f in verdict.findings] == ["scene.py:12"]


def test_the_same_object_repainted_is_nothing():
    verdict = pair(drawn([PANEL, DISC]), drawn([PANEL.moved(5), DISC]), {"panel": 5.0})
    assert verdict.verdict == "pass"
    assert verdict.counts["stale_untested"] == 0


def test_a_move_under_stale_move_is_nothing_and_is_not_counted():
    before = drawn([PANEL, DISC])
    verdict = pair(before, before, {"panel": 0.6})
    assert verdict.verdict == "pass"
    assert verdict.counts["stale_untested"] == 0
    # The same move is stale under a smaller envelope.
    lower = pair(before, before, {"panel": 0.6}, thresholds=Thresholds(stale_move=0.5))
    assert lower.codes == {"gate.stale"}


def test_a_moved_object_hidden_in_part_is_untested_and_in_no_finding():
    cover = rect("cover", 220, 50, 260, 90, (40, 40, 220))
    before = drawn([PANEL, cover], but=frozenset({"panel"}))
    verdict = pair(before, before, {"panel": 5.0})
    assert verdict.verdict == "pass"
    assert verdict.counts["stale_untested"] == 1


@pytest.mark.parametrize(
    "known",
    [
        pytest.param(lambda f: Footprint(f.box), id="box-only"),
        pytest.param(lambda f: replace(f, whole=None), id="whole-unknown"),
        pytest.param(
            lambda f: replace(f, mask=np.zeros_like(f.mask), whole=True),
            id="empty-at-both",
        ),
    ],
)
def test_a_footprint_not_known_whole_at_both_frames_is_untested(known):
    frame, found = drawn([PANEL])
    footprint = known(found.objects["panel"])
    half = ObjectMap(found.size, {"panel": footprint}, True)
    verdict = pair((frame, half), (frame, half), {"panel": 5.0})
    assert verdict.verdict == "pass"
    assert verdict.counts["stale_untested"] == 1


def test_a_moved_object_no_map_lists_is_untested():
    frame, found = drawn([PANEL])
    partial = ObjectMap(found.size, {}, complete=False)
    verdict = pair((frame, partial), (frame, partial), {"panel": 5.0})
    assert verdict.verdict == "pass"
    assert verdict.counts["stale_untested"] == 1


def test_a_media_object_is_moved_by_its_content_identity_not_its_frame_index():
    # The clip's index advanced and the file shown is the same: the record did not
    # move it, so held pixels are nothing.
    before = drawn([CLIP, DISC])
    assert pair(before, before, {}).verdict == "pass"
    assert pair(before, before, {"clip": 0.0}).verdict == "pass"
    # Its content identity changed and its pixels held: stale.
    verdict = pair(before, before, {"clip": math.inf})
    assert verdict.codes == {"gate.stale"}
    (finding,) = verdict.findings
    assert finding.object == "clip"
    assert finding.detail == {"pixels": 5600, "content": 1}
    json.loads(verdict.to_json())  # an infinite move leaves the JSON finite
    # Its content changed and its pixels with it: nothing.
    changed = Shape("clip", CLIP.polygons, texture=lambda x, y: stripes(x + 3, y))
    assert pair(before, drawn([changed, DISC]), {"clip": math.inf}).verdict == "pass"


def test_a_content_change_with_held_pixels_is_stale_where_the_masks_differ():
    # The clip's new picture covers less of its box (transparent corners), so its
    # footprint shrinks, and the frame still shows the old picture. A change of content
    # reads both masks drawn; a change of place would need them equal.
    frame, found = drawn([CLIP])
    mask = found.objects["clip"].mask.copy()
    mask[:5, :5] = False
    shrunk = replace(found.objects["clip"], mask=mask)
    after = (frame, ObjectMap(found.size, {"clip": shrunk}, True))
    assert pair((frame, found), after, {"clip": math.inf}).codes == {"gate.stale"}
    assert pair((frame, found), after, {"clip": 5.0}).verdict == "pass"


def test_a_content_change_painted_in_another_place_is_still_tested_on_its_pixels():
    # Content changed and the clip was repainted 3 pixels on: both masks are drawn,
    # and the pixels inside them changed, so it is nothing.
    verdict = pair(drawn([CLIP]), drawn([CLIP.moved(3)]), {"clip": math.inf})
    assert verdict.verdict == "pass"


def test_under_a_camera_change_every_object_repainted_is_nothing():
    before = drawn([PANEL, DISC])
    after = drawn([PANEL.moved(4, 2), DISC.moved(4, 2)])
    verdict = pair(before, after, {"panel": 4.0, "disc": 4.0}, camera=True)
    assert verdict.verdict == "pass"
    assert verdict.counts["flicker_unjudged"] == 1


def test_under_a_camera_change_one_whole_object_held_is_stale_alone():
    before = drawn([PANEL, DISC])
    after = drawn([PANEL.moved(4, 2), DISC])
    verdict = pair(before, after, {"panel": 4.0, "disc": 4.0}, camera=True)
    assert verdict.codes == {"gate.stale"}
    assert [f.object for f in verdict.findings] == ["disc"]


def test_a_difference_inside_the_mask_is_a_change_above_stale_floor():
    before = drawn([PANEL])
    frame = before[0].copy()
    frame[50, 210] += 3
    after = (frame, before[1])
    assert pair(before, after, {"panel": 5.0}).verdict == "pass"
    floor = pair(before, after, {"panel": 5.0}, thresholds=Thresholds(stale_floor=3))
    assert floor.codes == {"gate.stale"}


def test_stale_reads_only_the_pair_it_is_given():
    frame, found = drawn([PANEL, DISC])
    held, untested = stale(
        frame,
        frame,
        {"panel": 5.0, "disc": 0.5, "gone": 9.0},
        found.objects,
        found.objects,
        thresholds=Thresholds(),
    )
    assert held == {"panel": (200, 40, 240, 70)}
    assert untested == 1


class ListedMaps:
    """A map source that lists boxes and draws only the objects asked for, as a replay does."""

    def __init__(self, maps: dict[int, ObjectMap]):
        self.maps = maps
        self.asked: list[tuple[str, int, tuple[str, ...]]] = []

    def boxes(self, frame):
        listed = {n: f.box for n, f in self.maps[frame].objects.items()}
        return listed, listed

    def map(self, side, frame, ids):
        self.asked.append((side, frame, tuple(ids)))
        full = self.maps[frame].objects
        return ObjectMap(
            self.maps[frame].size, {n: full[n] for n in ids if n in full}, False
        )


def listed_run(count, sampled, *, cap=32, reserve=8):
    """``count`` identical frames of three drawables on a listing source; the record
    moves the panel and the disc 5 pixels at every pair.
    """
    frame, found = drawn([PANEL, DISC, DOT])
    source = ListedMaps(dict.fromkeys(range(count), found))
    frames = ArrayFrames([frame] * count, FPS)
    verdict = compare(
        frames,
        frames,
        mode="same",
        maps=source,
        changed=lambda a, b: ChangedSet(frozenset({"panel", "disc"})),
        moved=lambda a, b: {"panel": 5.0, "disc": 5.0},
        plays=[(0, count)],
        fps=FPS,
        seed=0,
        key="listed",
        thresholds=Thresholds(replay_cap=cap, replay_reserve=reserve),
        sampled=sampled,
    )
    return verdict, source


def test_on_a_listing_source_a_predecessor_not_sampled_leaves_the_mover_untested():
    # Only frame 3 is read: the movers are picked there, frame 2 was never drawn for
    # its own pick, and no replay of frame 2 is asked for the stale test.
    verdict, source = listed_run(6, [3])
    assert {i for _, i, _ in source.asked} == {3}
    assert verdict.verdict == "pass"
    assert verdict.counts["stale_untested"] == 2


def test_on_a_listing_source_a_mover_picked_at_both_sampled_frames_is_tested():
    verdict, source = listed_run(6, [2, 3])
    assert {i for _, i, _ in source.asked} == {2, 3}
    assert verdict.codes == {"gate.stale"}
    assert [(f.object, f.frame) for f in verdict.findings] == [
        ("disc", 3),
        ("panel", 3),
    ]
    assert verdict.counts["stale_untested"] == 2  # frame 2's frame 1 was not read


def test_on_a_listing_source_stale_asks_no_map_beyond_each_frames_own_pick():
    # With room for two of the three, each frame's pick is its own seeded draw: a
    # mover is tested only where both frames picked it, and every map asked of the
    # source is one frame's own pick.
    verdict, source = listed_run(2, None, cap=2, reserve=2)
    picks = {}
    for side, i, ids in source.asked:
        assert picks.setdefault(i, ids) == ids, (side, i, ids)
    both = {"panel", "disc"} & set(picks[0]) & set(picks[1])
    assert len(source.asked) == 4
    assert {f.object for f in verdict.findings} == both
    assert verdict.counts["stale_untested"] == 2 - len(both)


class CountingFrames(ArrayFrames):
    def __init__(self, frames):
        super().__init__(frames, FPS)
        self.reads = 0

    def frame(self, i):
        self.reads += 1
        return super().frame(i)


def test_the_stale_test_reads_no_frame_the_comparison_does_not_already_read():
    before = drawn([PANEL, DISC])
    after = drawn([PANEL.moved(5), DISC])
    maps = HandedMaps({0: before[1], 1: after[1]}, {0: before[1], 1: after[1]})

    def reads(moved):
        frames = CountingFrames([before[0], after[0]])
        compare(
            frames,
            frames,
            mode="same",
            maps=maps,
            changed=lambda a, b: ChangedSet(frozenset({"panel"})),
            moved=moved,
            plays=[(0, 2)],
            fps=FPS,
            seed=0,
            key="reads",
        )
        return frames.reads

    assert reads(lambda a, b: {"panel": 5.0}) == reads(None)


def flashing(count: int, k: int):
    """``count`` frames of a still scene, a white square flashed in frame ``k`` alone."""
    frame, found = render([PANEL, DISC])
    frames = [frame] * count
    flashed = frame.copy()
    flashed[100:112, 400:412] = 255
    frames[k] = flashed
    return ArrayFrames(frames, FPS), HandedMaps(
        dict.fromkeys(range(count), found), dict.fromkeys(range(count), found)
    )


def unsampled_frame(count: int, key: str) -> int:
    ordinary = sample(count, FPS, [(0, count)], [], seed=0, key=key)
    return next(i for i in range(1, count - 1) if i not in ordinary)


def test_a_decided_list_reads_a_flash_no_ordinary_sample_would():
    count, key = 14, "decided"
    k = unsampled_frame(count, key)
    frames, maps = flashing(count, k)

    def run(sampled):
        return compare(
            frames,
            frames,
            mode="same",
            maps=maps,
            changed=lambda a, b: ChangedSet(frozenset()),
            plays=[(0, count)],
            fps=FPS,
            seed=0,
            key=key,
            sampled=sampled,
        )

    ordinary = run(None)
    assert k not in ordinary.sampled
    assert ordinary.verdict == "pass"
    decided = run([k])
    assert decided.sampled == (k,)
    assert decided.codes == {"gate.flicker"}
    assert {f.frame for f in decided.findings} == {k}
    assert run([0, k, count - 1]).sampled == (0, k, count - 1)


@pytest.mark.parametrize(
    ("sampled", "message"),
    [
        ([], "reads nothing"),
        ([3, 3], "increasing"),
        ([5, 2], "increasing"),
        ([-1], "outside"),
        ([14], "outside"),
        ([-0.5], "integers"),
        ([2.5], "integers"),
        (["3"], "integers"),
    ],
)
def test_a_decided_list_that_is_empty_repeated_unordered_or_outside_is_refused(
    sampled, message
):
    frames, maps = flashing(14, 5)
    with pytest.raises(ValueError, match=message):
        compare(
            frames,
            frames,
            mode="same",
            maps=maps,
            changed=lambda a, b: ChangedSet(frozenset()),
            plays=[(0, 14)],
            fps=FPS,
            seed=0,
            key="refused",
            sampled=sampled,
        )


def test_clusters_on_a_mask_are_the_groups_structural_gives():
    reference, ref_map = render(busy())
    candidate, cand_map = render([*busy()[:-3], DOT, PANEL.moved(2)])
    found = structural(reference, candidate, ref_map, cand_map, mode="same")
    peak = np.abs(reference.astype(np.int16) - candidate.astype(np.int16)).max(axis=2)
    groups = clusters(peak > 0, peak.astype(np.uint8), Thresholds())
    assert len(groups) >= 2
    assert groups == found.clusters
    for mine, theirs in zip(groups, found.clusters, strict=True):
        assert np.array_equal(mine.mask, theirs.mask)
    # A strength the caller computes: members by one rule, strength by another.
    members = np.zeros((270, 480), bool)
    members[10:20, 10:20] = True
    weak = np.where(members, 1, 0).astype(np.uint8)
    assert clusters(members, weak, Thresholds()) == ()
    strong = weak.copy()
    strong[15, 15] = 255
    (group,) = clusters(members, strong, Thresholds())
    assert (group.box, group.pixels, group.peak) == ((10, 10, 20, 20), 100, 255)


def test_clusters_refuses_a_strength_of_another_shape():
    with pytest.raises(ValueError, match="shape"):
        clusters(np.zeros((4, 4), bool), np.zeros((4, 5), np.uint8), Thresholds())


def today_case():
    """A cross-mode case with findings of several kinds: a mover, a dropped dot, a
    one-frame flash, and edges counted per object.
    """
    ref_renderer, cand_renderer = renderers("cross")
    background = busy()
    references, candidates, ref_maps, cand_maps = [], [], [], []
    for i in range(6):
        mover = rect("mover", 20 + 3 * i, 200, 44 + 3 * i, 218, (240, 90, 90))
        frame, found = render([*background, mover, DOT], ref_renderer)
        references.append(frame)
        ref_maps.append(found)
        shapes = [*background, mover] + ([] if i == 2 else [DOT])
        frame, found = render(shapes, cand_renderer)
        if i == 3:
            frame = frame.copy()
            frame[20:32, 436:448] = (255, 255, 255)
        candidates.append(frame)
        cand_maps.append(found)
    return {
        "reference": ArrayFrames(references, Fraction(30)),
        "candidate": ArrayFrames(candidates, Fraction(30)),
        "mode": "cross",
        "maps": handed(ref_maps, cand_maps),
        "changed": lambda a, b: ChangedSet(frozenset({"mover"})),
        "plays": [(0, 6)],
        "fps": Fraction(30),
        "seed": 0,
        "key": "today",
    }


# The canonical JSON of ``today_case``'s verdict as the comparator gave it before the
# stale detector and the decided list existed, with nothing taken out.
TODAY = "ca4de662d0a1e7097dac16de790b2d47f056a70d61d4cdd1e82ba6fa71d4f598"


def test_a_verdict_without_moved_or_sampled_is_todays_with_three_keys_more():
    document = json.loads(compare(**today_case()).to_json())
    assert document["counts"].pop("stale_untested") == 0
    assert document["thresholds"].pop("stale_move") == 1.0
    assert document["thresholds"].pop("stale_floor") == 0
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":"))
    assert {f["code"] for f in document["findings"]} == {
        "gate.flicker",
        "gate.presence.missing",
    }
    assert hashlib.sha256(canonical.encode()).hexdigest() == TODAY


def test_the_two_stale_thresholds_are_in_the_thresholds_dictionary():
    found = Thresholds(stale_move=2.5, stale_floor=4).as_dict()
    assert (found["stale_move"], found["stale_floor"]) == (2.5, 4)
