# arachne-compare

Compares two sequences of frames and blocks only on differences a viewer could see. It needs
`numpy` and `scipy`, and nothing of Arachne, so a renderer's own test kit can call it.

- **Presence**: an object drawn on one side and not on the other, at any size.
- **Cluster**: an 8-connected cluster of changed pixels covering more than 0.02% of the frame,
  in which some pixel changed by more than 16 of 255 in any channel.
- **Flicker**: such a cluster between consecutive frames, at pixels of no object that changed.
- **Stale**: an object the record moved between two consecutive frames that is painted where it
  was. Tested only when the caller gives the moved set.

Everything smaller is counted and never blocks. Two modes say what "changed" means. `same`
compares one renderer with itself: any difference counts. `cross` compares two renderers or
two drivers: a pixel counts only above a floor (8 of 255), and the pixels on the boundary of
each object's footprint in the reference's object map are counted per object, against an
optional budget, instead of joining clusters. Below 1080 lines of height an edge pixel is a
footprint pixel with one of its four neighbours outside it; from 1080, every pixel within `height // 1080`
of one too.

The cheap pass (`cheap`, `cheap_self`) reads every frame. The structural pass (`structural`,
`flicker`) reads the frames `sample` picks, with each side's `ObjectMap` and the `ChangedSet`
of objects that changed between two frames. `compare` runs both and returns a `Verdict`
whose `to_json()` is canonical. A backend hands maps in (`HandedMaps`), or a `MapSource`
lists boxes and draws maps for the objects `choose_objects` picks. A footprint's `whole`
says, where its producer knows, whether its mask is the object's whole picture: nothing
hides any of it and the frame clips none of it.

```python
from fractions import Fraction
from arachne_compare import ArrayFrames, ChangedSet, HandedMaps, compare

verdict = compare(
    ArrayFrames(reference_frames, Fraction(30)),
    ArrayFrames(candidate_frames, Fraction(30)),
    mode="cross",
    maps=HandedMaps(reference_maps, candidate_maps),
    changed=lambda a, b: ChangedSet(frozenset()),
    plays=[(0, len(reference_frames))],
    fps=Fraction(30),
    seed=0,
    key="case-1",
)
print(verdict.verdict, verdict.to_json())
```

The stale test (`stale`, or `compare(..., moved=...)`) reads, per pair of frames, how far the
record moved each object, in pixels of the compared frame (infinite when the picture an object
shows changed content rather than place). An object moved by at least `stale_move` (1 pixel) is
stale when its footprint is marked `whole` at both frames, covers the same pixels (or, for a
change of content, is drawn at both), and no pixel inside it changed by more than `stale_floor`
(0). A moved object whose picture is not known whole at both frames is counted in
`stale_untested`, never flagged and never passed. A camera move does not exempt it.

A caller that has decided which frames the structural pass reads passes them as
`compare(..., sampled=[...])`, strictly increasing; the pass reads exactly those, and
`Verdict.sampled` is that list. `clusters(members, strength, thresholds)` applies the cluster
rule to a mask the caller computed, by the same code both passes use.

`python -m arachne_compare.calibration <base 1920x1080 png> <base 480x270 png> <out dir>`
writes pairs of frames just under and just over each threshold, with the verdict in each mode.
