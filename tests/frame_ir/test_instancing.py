"""Runs of like leaves reach a core drawer as instances records.

A run of leaves of one shape batches as it is; arrows, which CE builds one by
one, batch through their canonical shapes, a shaft and a tip a group of two.
Cairo's streams keep the leaves' own records. Drawn by the core, a batch is
its leaves' frame: byte for byte where the shapes repeat exactly, within the
parity tolerance where they were factored.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from arachne import (
    BLUE,
    DOWN,
    LEFT,
    RED,
    RIGHT,
    UP,
    ArrowVectorField,
    Circle,
    Dot,
    RegularPolygon,
    Square,
    Triangle,
    VGroup,
    tempconfig,
)
from arachne.camera.camera import Camera
from arachne.camera.three_d_camera import ThreeDCamera
from arachne.frame_ir import instancing
from arachne.frame_ir.affine import RECONSTRUCTION, placed
from arachne.frame_ir.extract import FrameStream, batching
from arachne.frame_ir.instancing import SLOT_BASE, Instancing
from arachne.frame_ir.xf import Delta, Record, Shape, StreamState

SMALL = {"pixel_width": 192, "pixel_height": 108}


def _deltas(camera, groups, frames=1):
    stream = FrameStream()
    batched = Instancing()
    made, sent = [], []
    for index in range(frames):
        delta = stream.frame(camera, groups, t=Fraction(index, 15))
        made.append(delta)
        sent.append(batched(delta))
    return made, sent


def _instances(delta):
    return [(slot, r) for slot, r in delta.set if r.kind == "instances"]


def _field(n: int = 4):
    return ArrowVectorField(
        lambda p: np.array([np.sin(p[1]) + 0.3, np.cos(p[0]), 0.0]),
        x_range=[-3, 3, 6 / (n - 1)],
        y_range=[-2, 2, 4 / (n - 1)],
    )


def test_an_arrow_field_reaches_the_core_as_one_run_of_shafts_and_tips():
    with tempconfig(SMALL):
        camera = ThreeDCamera()
        field = _field()
        with batching() as tally:
            (made,), (sent,) = _deltas(camera, [("moving", [field])])
    arrows = len(field.submobjects)
    assert arrows == 16
    # Cairo's stream keeps every leaf's own record.
    assert not _instances(made)
    assert len(made.set) == 2 * arrows
    ((slot, run),) = _instances(sent)
    assert slot >= SLOT_BASE
    assert sent.order == [("moving", slot, 0)]
    assert tally == {"instances": 1, "factored": 2 * arrows}
    fields = run.fields
    assert len(fields["parts"]) == 1
    # Shaft and tip, leaf by leaf in CE's order.
    leaves = [s for _, s, _ in made.order]
    assert list(fields["objects"]) == leaves
    shapes = {s.key: s.data for s in sent.upload}
    made_shapes = {s.key: s.data for s in made.upload}
    records = dict(made.set)
    prototypes = [fields["shape"], fields["parts"][0]["shape"]]
    for i, leaf in enumerate(leaves):
        place = fields["placements"][i]
        # The prototype emitted, placed as the core places it: each member
        # within the bound of its leaf's points.
        back = placed(place, shapes[prototypes[i % 2]])
        own = made_shapes[records[leaf].fields["shape"]]
        assert np.abs(back - own).max() <= RECONSTRUCTION
    # CE thins each short arrow's shaft by its length: each member strokes at
    # its own width.
    widths = [records[leaf].fields["stroke_width"] for leaf in leaves]
    assert len(set(widths[::2])) > 1
    assert list(fields["instance_widths"]) == widths


def test_leaves_of_one_shape_batch_as_they_are():
    with tempconfig(SMALL):
        camera = Camera()
        squares = VGroup(*(Square(fill_opacity=0.5, color=c) for c in (RED, BLUE) * 3))
        with batching() as tally:
            (made,), (sent,) = _deltas(camera, [("moving", [squares])])
    ((_, run),) = _instances(sent)
    assert tally == {"instances": 1, "factored": 0}
    own = {r.fields["shape"] for _, r in made.set}
    assert own == {run.fields["shape"]}
    assert "parts" not in run.fields
    assert np.array_equal(run.fields["placements"], np.tile(np.eye(3, 4), (6, 1, 1)))


def test_a_foreign_leaf_splits_a_run_and_another_stroke_width_rides_in_it():
    with tempconfig(SMALL):
        camera = Camera()
        # Dots at different places factor: eight a side, the fewest that batch.
        dots = [Dot(0.4 * i * RIGHT + side) for side in (UP, DOWN) for i in range(8)]
        thick = Dot(2 * UP).set_stroke(width=6)
        group = VGroup(*dots[:8], Triangle(), *dots[8:], thick, Dot(2 * DOWN))
        (made,), (sent,) = _deltas(camera, [("moving", [group])])
    records = dict(sent.set)
    kinds = [records[slot].kind for _, slot, _ in sent.order]
    assert kinds == ["instances", "path", "instances"]
    first, last = (records[slot].fields for _, slot, _ in sent.order[::2])
    # One width throughout: none carried; the thick dot's, member by member.
    assert "instance_widths" not in first
    assert list(last["instance_widths"]) == [
        r.fields["stroke_width"]
        for r in (dict(made.set)[s] for _, s, _ in made.order[9:])
    ]


def test_a_family_too_small_to_batch_factored_keeps_its_records():
    with tempconfig(SMALL):
        camera = Camera()
        # Two squares of different sizes factor to one shape: left as records.
        squares = VGroup(Square(side_length=4), Square(side_length=4 / 3))
        with batching() as tally:
            (made,), (sent,) = _deltas(camera, [("moving", [squares])])
    assert tally == {"instances": 0, "factored": 0}
    assert sent.set == made.set
    assert sent.order == made.order


def test_a_held_frame_sends_nothing_and_a_camera_move_only_the_view():
    with tempconfig(SMALL):
        camera = ThreeDCamera()
        field = _field(3)
        stream, batched = FrameStream(), Instancing()
        groups = [("moving", [field])]
        batched(stream.frame(camera, groups))
        assert batched(stream.frame(camera, groups, t=Fraction(1, 15))).is_empty
        camera.set_theta(camera.get_theta() + 0.2)
        moved = batched(stream.frame(camera, groups, t=Fraction(2, 15)))
    assert moved.view is not None
    assert not moved.set
    assert not moved.remove
    assert not moved.upload
    assert not moved.order


def test_an_instances_record_expands_into_its_members_as_placed():
    with tempconfig(SMALL):
        camera = ThreeDCamera()
        (made,), (sent,) = _deltas(camera, [("moving", [_field(3)])])
    from arachne.frame_ir.xf import StreamState

    state = StreamState()
    state.apply(sent)
    members = instancing.expand(state)
    assert members.order == made.order
    held = StreamState()
    held.apply(made)
    for slot in (s for _, s, _ in made.order):
        a = members.shapes[members.records[slot].fields["shape"]].data
        b = held.shapes[held.records[slot].fields["shape"]].data
        assert np.abs(a - b).max() < 1e-4
        assert (
            members.records[slot].fields["stroke_width"]
            == (held.records[slot].fields["stroke_width"])
        )


# Drawn by the core.


def _lights():
    """The light models the engine selects (``core_light``, where it has the
    option), each drawn the same way by a batch and by its leaves; ``None``,
    the one it draws, where it has not.
    """
    from arachne import config

    return ["ce", "soft"] if "core_light" in config else [None]


def _drawn(camera, groups, *, instancing_on: bool, frames: int = 3):
    """Frames of ``groups`` the core draws with batching on or off, a 3D
    camera turning a little between them.
    """
    from arachne.frame_ir.core_painter import CorePainter

    painter = CorePainter(instancing=instancing_on)
    drawn = []
    for index in range(frames):
        if isinstance(camera, ThreeDCamera):
            camera.set_theta(-np.pi / 2 + 0.15 * index)
        drawn.append(painter.paint(camera, groups, t=Fraction(index, 15)).copy())
    return drawn, painter


def _scene_light(light):
    return {} if light is None else {"core_light": light}


@pytest.mark.parametrize("light", _lights())
def test_a_run_of_one_shape_between_coplanar_translucent_records_draws_its_leaves_bytes(
    light,
):
    pytest.importorskip("arachne_core")
    with tempconfig({**SMALL, **_scene_light(light)}):
        under = Square(side_length=3, fill_opacity=0.5, color=BLUE)
        dots = VGroup(
            *(
                Circle(radius=0.6, fill_opacity=0.6, color=c).set_stroke(width=5)
                for c in (RED, BLUE, RED, BLUE)
            )
        )
        over = Square(side_length=2, color=RED).set_stroke(width=9, opacity=0.6)
        groups = [("moving", [under, dots, over])]
        with batching() as tally:
            on, painter = _drawn(ThreeDCamera(), groups, instancing_on=True)
        off, _ = _drawn(ThreeDCamera(), groups, instancing_on=False)
    assert tally["instances"] >= 1
    assert tally["factored"] == 0
    for a, b in zip(on, off, strict=True):
        assert np.array_equal(a, b)
    assert (on[0] != on[0][0, 0]).any(axis=-1).sum() > 1000


@pytest.mark.parametrize("light", _lights())
def test_a_factored_arrow_field_draws_within_the_parity_tolerance_of_its_leaves(light):
    pytest.importorskip("arachne_core")
    with tempconfig({**SMALL, **_scene_light(light)}):
        field = _field(6)
        groups = [("moving", [field])]
        with batching() as tally:
            on, painter = _drawn(ThreeDCamera(), groups, instancing_on=True)
        off, _ = _drawn(ThreeDCamera(), groups, instancing_on=False)
        outlines = painter.outlines()
    assert tally["factored"] == 2 * len(field.submobjects)
    for a, b in zip(on, off, strict=True):
        off_by = np.abs(a.astype(int) - b.astype(int)).max(axis=-1)
        # The coverage resolve's bound, two levels, at a few edge pixels.
        assert off_by.max() <= 2, off_by.max()
        assert (off_by > 0).mean() < 0.01
    # Cairo reads the members as the core placed them.
    assert len(outlines) == 2 * len(field.submobjects)


# What a batch may not lose of its leaves.


def _spike():
    """:mod:`test_joins`'s sharp join: a closed spike whose tip turns 175
    degrees, which Cairo bevels on its own points.
    """
    from arachne import Polygon

    return Polygon([-3, -0.2, 0], [3, 0, 0], [-3, 0.2, 0], stroke_width=8)


def test_paths_whose_joins_are_decided_as_made_are_drawn_unbatched():
    """Two copies of one sharp-joined path repeat exactly, but each carries
    Cairo's join decisions on its points as made (XF 1.4), which an
    instances record cannot: they stay records, and the frame is the
    leaves' bytes.
    """
    pytest.importorskip("arachne_core")
    with tempconfig(SMALL):
        # One over the other: the same points, so one shape's key.
        spikes = VGroup(_spike(), _spike())
        groups = [("moving", [spikes])]
        with batching() as tally:
            on, painter = _drawn(Camera(), groups, instancing_on=True, frames=1)
        off, _ = _drawn(Camera(), groups, instancing_on=False, frames=1)
    assert tally == {"instances": 0, "factored": 0}
    carried = [r.fields.get("joins") for _, r in painter.last.set]
    assert len(carried) == 2
    assert all(j is not None for j in carried)
    assert np.array_equal(on[0], off[0])


def _labelled_squares():
    """A label kept facing the camera, at the origin, and ten filled squares
    nearer the camera, two of them over the label: each square a sheet of
    its own, which the label goes behind where they overlap it.
    """
    from arachne import OUT

    label = VGroup(Square(0.8, fill_opacity=1.0, color=RED, stroke_width=0))
    squares = VGroup(
        *(
            Square(0.5, fill_opacity=1.0, color=BLUE, stroke_width=0).shift(
                OUT + x * RIGHT + y * UP
            )
            for x, y in [(-0.25, 0.0), (0.25, 0.0)]
            + [(2 + 0.6 * k, 2.0) for k in range(8)]
        )
    )
    return label, squares


def test_a_frame_with_a_camera_facing_label_keeps_its_surfaces_own_sheets():
    """A batch is drawn from its first leaf's source, but a frame that draws a
    label reads each surface's sheet from its own: leaves of other sources
    stay records there, and the frame is the leaves' bytes.
    """
    pytest.importorskip("arachne_core")
    frames = []
    for on in (True, False):
        with tempconfig({"pixel_width": 384, "pixel_height": 216}):
            camera = ThreeDCamera()
            label, squares = _labelled_squares()
            camera.add_fixed_orientation_mobjects(label)
            with batching() as tally:
                drawn, _ = _drawn(
                    camera, [("moving", [squares, label])], instancing_on=on, frames=1
                )
        frames.append(drawn[0])
        if on:
            assert tally["instances"] == 0
    assert np.array_equal(*frames)


def test_without_a_label_leaves_of_other_sources_batch():
    with tempconfig(SMALL):
        _, squares = _labelled_squares()
        with batching() as tally:
            _deltas(ThreeDCamera(), [("moving", [squares])])
    assert tally["instances"] == 1


def _member_shapes(deltas):
    state = StreamState()
    for delta in deltas:
        state.apply(delta)
    members = instancing.expand(state)
    return {
        slot: members.shapes[record.fields["shape"]].data
        for slot, record in members.records.items()
    }


def test_a_stream_regridded_finer_is_batched_as_one_extracted_at_the_finer_grid():
    with tempconfig(SMALL):
        camera = ThreeDCamera()
        # Circles of several sizes: a canonical shape off every grid.
        circles = VGroup(
            *(Circle(radius=0.2 + 0.05 * i).shift(0.6 * i * RIGHT) for i in range(10))
        )
        stream, batched = FrameStream(), Instancing()
        groups = [("moving", [circles])]
        made = stream.frame(camera, groups)
        coarse, fine = 2.0**-10, 2.0**-16
        sent = [batched(made, coarse)]
        sent.append(batched(stream.frame(camera, groups, t=Fraction(1, 15)), fine))
        fresh = Instancing()(made, fine)
    regridded, extracted = _member_shapes(sent), _member_shapes([fresh])
    assert regridded.keys() == extracted.keys()
    for slot, points in extracted.items():
        assert np.array_equal(regridded[slot], points)


def test_batching_tallies_nest_and_each_closes_its_own():
    from arachne.frame_ir.extract import _count_batching

    with batching() as outer:
        with batching() as inner:
            # Both open and equal: closing the inner must not close the outer.
            assert inner == outer
        _count_batching(instances=1, factored=2)
        with batching() as again:
            _count_batching(instances=1)
    assert inner == {"instances": 0, "factored": 0}
    assert again == {"instances": 1, "factored": 0}
    assert outer == {"instances": 2, "factored": 2}
    _count_batching(instances=5)
    assert outer == {"instances": 2, "factored": 2}


_VIEW = {
    "pixel_width": 192,
    "pixel_height": 108,
    "frame_width": 14.222222222222221,
    "frame_height": 8.0,
    "frame_center": (0.0, 0.0, 0.0),
    "mapping_centre": (0.0, 0.0, 0.0),
    "cairo_line_width_multiple": 0.01,
    "use_z_index": True,
    "background": (0.0, 0.0, 0.0, 1.0),
    "camera": "flat",
}


def _placed_leaves() -> Delta:
    """Six path records of one shape, each at a placement of its own, in
    colours of their own.
    """
    shape = Shape("path", Square(0.6).points)
    delta = Delta(view=dict(_VIEW), upload=[shape])
    for i in range(6):
        place = np.hstack(
            [
                np.eye(3) * (1 + 0.2 * i),
                np.array([[-4 + 1.5 * i], [0.4 * i - 1], [0.0]]),
            ]
        )
        fields = {
            "shape": shape.key,
            "place": place,
            "fill": np.array([[0.2 + 0.1 * i, 0.5, 0.9, 0.7]]),
            "stroke": np.array([[1.0, 1.0, 1.0, 1.0]]),
            "stroke_width": 4.0,
            "joint": "auto",
            "cap": "auto",
            "space": "screen",
            "z_index": 0.0,
            "shade_in_3d": False,
        }
        delta.set.append((i + 1, Record("path", fields)))
    delta.order = [("moving", i + 1, 0) for i in range(6)]
    return delta


def test_placed_leaves_of_one_shape_batch_at_their_placements():
    delta = _placed_leaves()
    with batching() as tally:
        sent = Instancing()(delta)
    assert tally == {"instances": 1, "factored": 0}
    ((_, run),) = sent.set
    assert run.fields["shape"] == delta.set[0][1].fields["shape"]
    places = np.stack([r.fields["place"] for _, r in delta.set])
    assert np.array_equal(run.fields["placements"], places)


def test_placed_leaves_batched_draw_their_records_bytes():
    pytest.importorskip("arachne_core")
    from arachne.frame_ir.core_painter import CorePainter

    frames = [
        CorePainter(instancing=on).draw(_placed_leaves()).copy() for on in (True, False)
    ]
    assert np.array_equal(*frames)
    assert (frames[0] != frames[0][0, 0]).any(axis=-1).sum() > 500


def _leaf_fields(shape: Shape, **more) -> dict:
    fields = {
        "shape": shape.key,
        "fill": np.array([[0.2, 0.5, 0.9, 0.7]]),
        "stroke": np.array([[1.0, 1.0, 1.0, 1.0]]),
        "stroke_width": 4.0,
        "joint": "auto",
        "cap": "auto",
        "space": "screen",
        "z_index": 0.0,
        "shade_in_3d": False,
    }
    fields.update(more)
    return fields


def _source(token: int) -> tuple:
    return (((token, "Square"),),)


def _sourced_leaves(shapes, sources) -> Delta:
    """A path record per shape, of the source beside it, and a record kept
    facing the camera after them: a frame whose sources the core reads.
    """
    uploads = {s.key: s for s in shapes}
    label = Shape("path", Triangle().points)
    uploads[label.key] = label
    delta = Delta(view=dict(_VIEW), upload=list(uploads.values()))
    for i, (shape, source) in enumerate(zip(shapes, sources, strict=True)):
        delta.set.append((i + 1, Record("path", _leaf_fields(shape, source=source))))
    facing = _leaf_fields(label, source=_source(99), facing_group=1)
    delta.set.append((len(shapes) + 1, Record("path", facing)))
    delta.order = [("moving", slot, 0) for slot, _ in delta.set]
    return delta


def _batch_sources(made: Delta, sent: Delta):
    records = dict(made.set)
    return [
        (
            run.fields.get("source"),
            [records[s].fields["source"] for s in run.fields["objects"]],
        )
        for _, run in _instances(sent)
    ]


def test_in_a_labelled_frame_a_batch_s_members_share_its_source_across_its_parts():
    """A run's record carries one source: a period whose parts are of other
    sources (``A, B, A, B``) is no run there, though each part repeats its own.
    """
    square = Shape("path", Square(0.6).points)
    delta = _sourced_leaves([square] * 8, [_source(1), _source(2)] * 4)
    sent = Instancing()(delta)
    for source, members in _batch_sources(delta, sent):
        assert all(m == source for m in members)
    # Parts of one source still batch as a period of two.
    circle = Shape("path", Circle(0.4).points)
    delta = _sourced_leaves([square, circle] * 4, [_source(1)] * 8)
    sent = Instancing()(delta)
    ((_, run),) = _instances(sent)
    assert len(run.fields["parts"]) == 1


def test_one_shape_at_identity_and_placed_batches_as_its_own_key():
    """Leaves of one shape batch at their placements, the identity among
    them, before factoring is considered.
    """
    shape = Shape("path", Square(0.6).points)
    shift = np.hstack([np.eye(3), np.array([[1.5], [0.5], [0.0]])])
    delta = Delta(view=dict(_VIEW), upload=[shape])
    delta.set = [
        (1, Record("path", _leaf_fields(shape))),
        (2, Record("path", _leaf_fields(shape, place=shift))),
    ]
    delta.order = [("moving", 1, 0), ("moving", 2, 0)]
    with batching() as tally:
        sent = Instancing()(delta)
    assert tally == {"instances": 1, "factored": 0}
    ((_, run),) = _instances(sent)
    assert run.fields["shape"] == shape.key
    assert np.array_equal(run.fields["placements"], np.stack([np.eye(3, 4), shift]))


def _circles() -> list[Shape]:
    """Ten circles of several sizes, at several places: one canonical shape."""
    return [
        Shape("path", Circle(radius=0.2 + 0.05 * i).shift(0.6 * i * RIGHT).points)
        for i in range(10)
    ]


def _shafts() -> list[Shape]:
    """Ten straight cubic shafts, one shape at ten places: a canonical shape
    on every grid (its points whole numbers).
    """
    shaft = np.array([[0.0, 0, 0], [0.25, 0, 0], [0.75, 0, 0], [1.0, 0, 0]])
    return [
        Shape("path", shaft + np.array([0.55 * i - 3.0, 0.3 * i - 1.4, 0.0]))
        for i in range(10)
    ]


def _family_and_twin(kind: str):
    """Records of a family that factors and an ordinary record whose shape the
    core holds under the family's prototype's key: ``"raw"``, the prototype's
    points as emitted (circles); ``"snapped"``, other points the frame's snap
    takes to them (shafts, the prototype off by an eighth of a grid step).
    """
    from arachne.frame_ir.affine import factor
    from arachne.frame_ir.canonical import input_grid, snap

    if kind == "raw":
        members = _circles()
        twin = Shape("path", factor(members[0].data).shape)
    else:
        members = _shafts()
        prototype = factor(members[0].data).shape
        grid = input_grid([_VIEW])
        assert np.array_equal(snap(prototype, grid), prototype)
        twin = Shape("path", prototype + grid / 8)
        assert twin.key != Shape("path", prototype).key
        assert Shape("path", snap(twin.data, grid)).key == Shape("path", prototype).key
    family = [
        (i + 1, Record("path", _leaf_fields(c, fill=None)))
        for i, c in enumerate(members)
    ]
    # Apart from the family's run: under it, and filled.
    ordinary = (100, Record("path", _leaf_fields(twin, z_index=-1.0)))
    return members, twin, family, ordinary


def _frame(circles, twin, family, ordinary, *, has_family, has_twin, held):
    """The delta from ``held`` (what the stream holds: shapes and slots) to the
    frame holding the family and the twin as asked.
    """
    shapes = {s.key: s for s in circles} if has_family else {}
    records = dict(family) if has_family else {}
    if has_twin:
        shapes[twin.key] = twin
        records[ordinary[0]] = ordinary[1]
    delta = Delta(view=dict(_VIEW) if not held["slots"] else None)
    delta.upload = [s for k, s in shapes.items() if k not in held["shapes"]]
    delta.release = sorted(k for k in held["shapes"] if k not in shapes)
    delta.set = [(slot, r) for slot, r in records.items() if slot not in held["slots"]]
    delta.remove = sorted(s for s in held["slots"] if s not in records)
    delta.order = [("moving", ordinary[0], 0)] * has_twin + [
        ("moving", slot, 0) for slot, _ in family if has_family
    ]
    held["shapes"], held["slots"] = set(shapes), set(records)
    return delta


@pytest.mark.parametrize("kind", ["raw", "snapped"])
@pytest.mark.parametrize(
    "frames",
    [
        # Both in one delta; the family first; the twin first; each, then the
        # family without it.
        [(True, True), (True, False)],
        [(True, False), (True, True), (True, False)],
        [(False, True), (True, True), (True, False)],
    ],
    ids=["together", "family-first", "twin-first"],
)
def test_a_prototype_equal_to_an_ordinary_shape_leaves_the_ordinary_on_the_grid(
    frames, kind
):
    """A factored prototype is its own grid's; an ordinary record of the same
    points, or of points snapped to them, is the frame's, snapped: whichever
    reaches the stream first, the core holds the twin snapped, uploads each
    key once and holds every key a record draws, and nothing else.
    """
    pytest.importorskip("arachne_core")
    from arachne.frame_ir.core_painter import CorePainter

    parts = _family_and_twin(kind)
    painter = CorePainter(instancing=True)
    held = {"shapes": set(), "slots": set()}
    for has_family, has_twin in frames:
        held_keys = set(painter.state.shapes)
        painter.draw(
            _frame(*parts, has_family=has_family, has_twin=has_twin, held=held)
        )
        state = painter.state
        grid = painter.canonical.grid
        # What the snap handed the core: no key uploaded twice.
        uploads = [shape.key for shape in painter.last.upload]
        assert len(uploads) == len(set(uploads)), uploads
        used = {k for r in state.records.values() for k in r.keys}
        assert set(state.shapes) | set(state.paints) == used
        if has_twin:
            points = state.shapes[state.records[parts[3][0]].fields["shape"]].data
            assert np.array_equal(points, np.round(points / grid) * grid)
        if kind == "snapped" and has_family:
            # The family batched, the twin (where held) under its prototype's key.
            (run,) = [r for r in state.records.values() if r.kind == "instances"]
            if has_twin:
                assert state.records[parts[3][0]].fields["shape"] == run.fields["shape"]
                if run.fields["shape"] not in held_keys:
                    # Both reach the core in this frame: the key, uploaded once.
                    assert uploads.count(run.fields["shape"]) == 1


def test_while_nothing_batches_each_delta_is_handed_on_as_made():
    """A stream that batches nothing reaches the core as it was made, delta
    for delta; once a run stops batching, the core is brought back to the
    stream as made, and from there handed it as made again.
    """
    with tempconfig(SMALL):
        camera = Camera()
        lone = VGroup(Square(), Triangle().shift(RIGHT))
        # One shape four times over: an exact run.
        run = VGroup(*(Square(0.5, fill_opacity=0.5, color=c) for c in (RED, BLUE) * 2))
        stream, batched = FrameStream(), Instancing()
        made_state, sent_state = StreamState(), StreamState()
        frames = [[lone], [lone, run], [lone], [lone.copy().shift(UP)]]
        for index, mobjects in enumerate(frames):
            made = stream.frame(camera, [("moving", mobjects)], t=Fraction(index, 15))
            sent = batched(made)
            made_state.apply(made)
            sent_state.apply(sent)
            instances = [
                r for r in sent_state.records.values() if r.kind == "instances"
            ]
            if index == 1:
                assert instances
                continue
            assert not instances
            # The core holds the stream as made.
            assert sent_state.records == made_state.records
            assert sent_state.order == made_state.order
            assert set(sent_state.shapes) == set(made_state.shapes)
            assert set(sent_state.paints) == set(made_state.paints)
            if index != 2:
                assert sent is made


def _counting_joins(monkeypatch):
    """Every :func:`.canonical.path_joins` call from here on, by shape key."""
    from arachne.frame_ir import canonical

    calls: list[bytes] = []
    real = canonical.path_joins

    def counted(fields, points, view):
        calls.append(fields.get("shape"))
        return real(fields, points, view)

    monkeypatch.setattr(canonical, "path_joins", counted)
    return calls


def _no_run_scenes():
    """Leaves that stand in no run whatever their joins."""
    return {
        # No two of one shape up to an affine map (any two triangles are one,
        # factored), so none recurs.
        "lone": lambda: VGroup(
            Circle(),
            Square().shift(RIGHT),
            RegularPolygon(5).shift(UP),
            _spike().shift(DOWN),
        ),
        # One canonical shape, but a family too small to batch factored, and
        # no two of one shape to batch as they are.
        "short family": lambda: VGroup(Square(), Square(0.5).shift(2 * RIGHT)),
        "short family of sharp joins": lambda: VGroup(
            *(_spike().shift(0.4 * k * UP).scale(1 + 0.1 * k) for k in range(7))
        ),
        # One shape twice, a period apart, but no second group to repeat.
        "incomplete period": lambda: VGroup(Square(), Circle().shift(RIGHT), Square()),
    }


@pytest.mark.parametrize("scene", sorted(_no_run_scenes()))
def test_a_turning_camera_projects_no_leaf_that_stands_in_no_run_for_its_joins(
    scene, monkeypatch
):
    """Under a turning camera every frame is a new view, through which a
    stroked leaf's joins would be decided again. A leaf that can stand in no
    run (no signature of its recurring, or recurring in a family too short
    for a factored run and with no exact repeat) is sent as it is whatever
    its joins: no frame projects it to decide.
    """
    calls = _counting_joins(monkeypatch)
    with tempconfig(SMALL):
        camera = ThreeDCamera()
        lone = _no_run_scenes()[scene]()
        stream, batched = FrameStream(), Instancing()
        groups = [("moving", [lone])]
        for index in range(4):
            camera.set_theta(-np.pi / 2 + 0.1 * index)
            sent = batched(stream.frame(camera, groups, t=Fraction(index, 15)))
            assert not _instances(sent)
    assert calls == []


def test_the_gating_tally_counts_batchings_view_only_frames_and_projections():
    """Under a turning camera an arrow field reads the gate open and decides
    every leaf's joins every frame, all together: its shafts are of one
    cubic, their ends apart, and its tips are filled alone. Leaves that
    repeat nowhere read it closed and decide none.
    """
    with tempconfig(SMALL):
        counts = {}
        for name, mobject in [
            ("field", _field(3)),
            ("lone", _no_run_scenes()["lone"]()),
        ]:
            camera = ThreeDCamera()
            stream, batched = FrameStream(), Instancing()
            with instancing.gating() as counts[name]:
                for index in range(4):
                    camera.set_theta(-np.pi / 2 + 0.1 * index)
                    batched(stream.frame(camera, [("moving", [mobject])]))
    shafts = 9
    leaves = 2 * shafts
    assert counts["field"] == {
        "open": 1,
        "closed": 0,
        "view_only": 3,
        "view_only_open": 3,
        "view_only_rebuilt": 0,
        "open_frames": 4,
        "open_leaves": 4 * leaves,
        "open_leaves_most": leaves,
        "path_joins_calls": 0,
        "projections": 0,
        "decided_together": 4 * leaves,
    }
    assert counts["lone"] == {
        "open": 0,
        "closed": 1,
        "view_only": 3,
        "view_only_open": 0,
        "view_only_rebuilt": 0,
        "open_frames": 0,
        "open_leaves": 0,
        "open_leaves_most": 0,
        "path_joins_calls": 0,
        "projections": 0,
        "decided_together": 0,
    }


def _turned(mobjects, frames, **scope):
    """The tally of ``frames`` frames of ``mobjects`` under a turning camera,
    the first a batching, the rest moving the view alone.
    """
    with tempconfig(SMALL):
        camera = ThreeDCamera()
        stream, batched = FrameStream(), Instancing()
        with instancing.gating() as counts:
            for index in range(frames):
                camera.set_theta(-np.pi / 2 + 0.1 * index)
                batched(stream.frame(camera, [("moving", mobjects)]))
    return counts


def test_a_view_only_frame_that_moves_a_join_counts_its_leaves_once_and_its_rebuild_apart(
    monkeypatch,
):
    """A frame that moves the view alone, read open, whose view moves a
    leaf's joins is batched again: its leaves are counted once, as the input
    frame's, and the batching done again counts as a batching and as a
    rebuild.
    """
    from arachne.frame_ir import canonical

    real = canonical.path_joins
    views: list = []

    def moving(fields, points, view):
        # Every leaf's joins as made in the first view, none in any other.
        if not views or views[0] is view:
            views.append(view)
            return real(fields, points, view) or (0,)
        return None

    monkeypatch.setattr(canonical, "path_joins", moving)
    # One shape three times: a run of it as it is opens the gate.
    counts = _turned([Square(), Square(), Square()], 2)
    assert counts["open"] == 2
    assert counts["view_only"] == counts["view_only_open"] == 1
    assert counts["view_only_rebuilt"] == 1
    assert counts["open_frames"] == 2
    assert counts["open_leaves"] == 6
    assert counts["open_leaves_most"] == 3


@pytest.mark.parametrize("stroked", [False, True], ids=["fill only", "stroked"])
def test_a_call_that_decides_no_joins_is_counted_apart_from_a_projection(stroked):
    """Two squares of one shape read the gate open over two frames: each
    frame decides both squares' joins. Filled alone, a square has no joins
    to decide, and its fields say so: none is asked alone. Stroked, a square
    of several cubics is asked alone, and each ask projects it.
    """
    width = 4 if stroked else 0
    squares = [Square(fill_opacity=1, stroke_width=width) for _ in range(2)]
    counts = _turned(squares, 2)
    assert counts["open_frames"] == 2
    assert counts["path_joins_calls"] == (4 if stroked else 0)
    assert counts["projections"] == (4 if stroked else 0)
    assert counts["decided_together"] == (0 if stroked else 4)


def _panned_squares():
    """Three stroked squares of one shape (a run as they are) under a flat
    view, then two frames that pan the view alone.
    """
    shape = Shape("path", Square(0.6).points)
    first = Delta(view=dict(_VIEW), upload=[shape])
    first.set = [(i + 1, Record("path", _leaf_fields(shape))) for i in range(3)]
    first.order = [("moving", i + 1, 0) for i in range(3)]
    pans = [
        Delta(view=dict(_VIEW, frame_center=at, mapping_centre=at))
        for at in [(0.25, 0.0, 0.0), (0.5, 0.1, 0.0)]
    ]
    return [first, *pans]


def test_a_flat_camera_s_calls_project_nothing():
    """On a flat camera Cairo decides a path's joins on its points as made:
    every frame asks each square for its joins, and none is projected.
    """
    batched = Instancing()
    with instancing.gating() as counts:
        for delta in _panned_squares():
            batched(delta)
    assert counts["view_only_open"] == 2
    assert counts["path_joins_calls"] == 9
    assert counts["projections"] == 0


def test_without_a_gating_scope_the_tally_asks_nothing_of_its_own(monkeypatch):
    """Whether a call projects is asked by :func:`.canonical.path_joins`
    itself, and by the tally only within :func:`.instancing.gating`: the
    same frames ask once more for each call the tally counts there, and no
    more outside it.
    """
    from arachne.frame_ir import canonical

    calls = _counting_joins(monkeypatch)
    asked: list = []
    real = canonical.projects_joins

    def counted(fields, view):
        asked.append(fields.get("shape"))
        return real(fields, view)

    monkeypatch.setattr(canonical, "projects_joins", counted)
    squares = [Square(), Square(), Square()]
    with tempconfig(SMALL):
        camera = ThreeDCamera()
        stream, batched = FrameStream(), Instancing()
        for index in range(2):
            camera.set_theta(-np.pi / 2 + 0.1 * index)
            batched(stream.frame(camera, [("moving", squares)]))
    assert calls
    outside = len(asked)
    calls.clear()
    asked.clear()
    counts = _turned(squares, 2)
    assert counts["path_joins_calls"] == len(calls) > 0
    assert len(asked) == outside + counts["path_joins_calls"]


def test_a_batching_that_decides_no_joins_keeps_no_join_state():
    """Once the gate closes, the batching decides no leaf's joins and keeps
    nothing it decided them with; and outside a gating scope, it keeps no
    list of the leaves it read the gate on.
    """
    with tempconfig(SMALL):
        camera = ThreeDCamera()
        field = _field(3)
        lone = _no_run_scenes()["lone"]()
        stream, batched = FrameStream(), Instancing()
        camera.set_theta(-np.pi / 2)
        batched(stream.frame(camera, [("moving", [field, lone])]))
        entries = len(batched._in.order)
        assert batched._gate
        kept = [
            name
            for name, value in vars(batched).items()
            if isinstance(value, list) and len(value) == entries
        ]
        assert kept == []
        camera.set_theta(-np.pi / 2 + 0.1)
        batched(stream.frame(camera, [("moving", [lone])], t=Fraction(1, 15)))
        assert not batched._gate
    assert batched._joins == {}
    assert batched._joined == set()
    assert batched._plan is None


class _EveryLeafDecided(Instancing):
    """The batching that decides every leaf's joins each time its view
    moves, whatever may repeat: what :class:`Instancing` decided before it
    read whether a run may form.
    """

    def _may_batch(self):
        return True


def _digest(value):
    """``value`` (a delta, or anything one holds) as plain values that
    compare equal exactly where it does, arrays to the byte.
    """
    if isinstance(value, Delta):
        return tuple(
            (name, _digest(getattr(value, name)))
            for name in (
                "t",
                "seq",
                "view",
                "objects",
                "upload",
                "upload_paints",
                "release",
                "set",
                "remove",
                "order",
                "source",
            )
        )
    if isinstance(value, Record):
        return ("record", value.kind, _digest(value.fields))
    if isinstance(value, Shape):
        return ("shape", value.kind, value.key, value.emitted, _digest(value.data))
    if isinstance(value, instancing.PaintTable):
        return ("paint", value.key, _digest(value.rows))
    if isinstance(value, np.ndarray):
        return ("array", value.dtype.str, value.shape, value.tobytes())
    if isinstance(value, dict):
        return tuple(sorted((k, _digest(v)) for k, v in value.items()))
    if isinstance(value, list | tuple):
        return tuple(_digest(v) for v in value)
    return value


def _decision_scenes():
    """The instancing tests' scenes, and runs with sharp-joined leaves inside
    and beside them, as frames of mobjects (one list a frame).
    """
    field = _field(4)
    squares = VGroup(*(Square(fill_opacity=0.5, color=c) for c in (RED, BLUE) * 3))
    dots = VGroup(*(Dot(0.4 * k * RIGHT + 0.1 * (k % 3) * UP) for k in range(10)))
    lone = VGroup(Circle(), Square().shift(RIGHT), Triangle().shift(UP))
    # Sharp joins in the middle of a run of one shape, and a run of them.
    split = VGroup(
        *(Square(0.5).shift(0.6 * k * RIGHT) for k in range(3)),
        _spike(),
        _spike(),
        *(Square(0.5).shift(0.6 * k * LEFT) for k in range(3)),
    )
    spikes = VGroup(*(_spike().shift(0.3 * k * UP) for k in range(4)))
    # One broad triangle twice over (an exact pair), then a sharp spike, a
    # triangle too up to an affine map: a factored run of three, too short,
    # where the spike is not left out for its joins.
    triangles = VGroup(Triangle(stroke_width=12), Triangle(stroke_width=12), _spike())
    return {
        "triangles and a spike": [[triangles]] * 4,
        "arrows": [[field]] * 3 + [[field, lone]],
        "squares": [[squares]] * 3 + [[lone, squares]],
        "dots": [[dots]] * 4,
        "lone": [[lone]] * 3 + [[lone, squares]],
        "split": [[split]] * 4,
        "spikes": [[spikes]] * 3 + [[spikes, dots]],
    }


def _named_spike():
    """A sharp-joined path a display's sub-frame names (slot 300), and the
    display (slot 200), both in the order.
    """
    from arachne import Polygon

    shape = Shape("path", Polygon([-3, -0.2, 0], [3, 0, 0], [-3, 0.2, 0]).points)
    spike = Record("path", _leaf_fields(shape, fill=None))
    display = Record(
        "image",
        {"corners": (0.0,) * 12, "sub_frame": (0, dict(_VIEW), [("moving", 300, 0)])},
    )
    return (
        shape,
        [(300, spike), (200, display)],
        [("moving", 300, 0), ("moving", 200, 0)],
    )


@pytest.mark.parametrize("named", [False, True], ids=["plain", "named"])
@pytest.mark.parametrize("kind", ["raw", "snapped"])
def test_a_view_only_frame_after_a_twin_leaves_batches_as_deciding_every_leaf_s_joins(
    kind, named
):
    """A factored family whose prototype's key an ordinary record's shape
    holds stays records; once the twin goes, the family's shapes may batch,
    but a frame that only moves the view, and moves no leaf's joins, is held
    as deciding every leaf's joins holds it, a sharp-joined path a display
    names beside it or not: what the core is handed is the same, frame for
    frame.
    """
    parts = _family_and_twin(kind)
    batched, every = Instancing(), _EveryLeafDecided()
    held = {"shapes": set(), "slots": set()}
    extra = _named_spike() if named else None
    for index, (has_family, has_twin) in enumerate([(True, True), (True, False)]):
        made = _frame(*parts, has_family=has_family, has_twin=has_twin, held=held)
        if extra is not None:
            shape, records, entries = extra
            if index == 0:
                made.upload.append(shape)
                made.set.extend(records)
            made.order = [*made.order, *entries]
        assert _digest(batched(made)) == _digest(every(made))
    for _ in range(2):
        # The same view, as a new value: a view the batching reads again.
        made = Delta(view=dict(_VIEW))
        assert _digest(batched(made)) == _digest(every(made))


@pytest.mark.parametrize("turning", [True, False])
@pytest.mark.parametrize("scene", sorted(_decision_scenes()))
def test_each_leaf_is_batched_as_deciding_every_leaf_s_joins_batches_it(scene, turning):
    """Deciding joins only for the leaves that may stand in a run hands the
    core the deltas deciding every leaf's makes, frame for frame and byte
    for byte, under a turning 3D camera and a still 2D one.
    """
    with tempconfig(SMALL):
        camera = ThreeDCamera() if turning else Camera()
        stream = FrameStream()
        batched, every = Instancing(), _EveryLeafDecided()
        for index, mobjects in enumerate(_decision_scenes()[scene]):
            if turning:
                camera.set_theta(-np.pi / 2 + 0.15 * index)
            made = stream.frame(camera, [("moving", mobjects)], t=Fraction(index, 15))
            assert _digest(batched(made)) == _digest(every(made))
