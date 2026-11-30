"""The snap without the point-equality measure: production does not measure
(``canonical.MEASURE`` is off unless set), the test session does, and a snap
that does not measure hands the core the same deltas, byte for byte, as one
that does. The session's guard (``tests/conftest.py``) fails a test that
snaps a shape unmeasured, so it cannot pass on nothing.
"""

from __future__ import annotations

import dataclasses
import functools
import os
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

from arachne import (
    BLUE,
    DEGREES,
    RED,
    TAU,
    ArrowVectorField,
    Circle,
    ParametricFunction,
    Surface,
    ThreeDScene,
    VGroup,
)
from arachne.frame_ir import canonical, joins
from arachne.frame_ir.canonical import Canonical
from arachne.frame_ir.xf import Delta, PaintTable, Record, Shape

from ..conftest import expected_disagreements, point_equality_guard
from ..timeline.conftest import render

#: A flat view of the configured frame at 854x480.
_FLAT = {
    "pixel_width": 854,
    "pixel_height": 480,
    "frame_width": 14.222222222222221,
    "frame_height": 7.993754879000781,
    "frame_center": (0.0, 0.0, 0.0),
    "mapping_centre": (0.0, 0.0, 0.0),
    "cairo_line_width_multiple": 0.01,
    "use_z_index": True,
    "background": (0.0, 0.0, 0.0, 1.0),
    "camera": "flat",
}
#: 1/256 px in frame units at 854 px.
_UNIT = 1 / (60.046875 * 256)
#: The flat view with a frame twice as wide: a pixel spans twice the units,
#: so the input grid changes.
_WIDE = dict(
    _FLAT,
    frame_width=2 * _FLAT["frame_width"],
    frame_height=2 * _FLAT["frame_height"],
)


def _stroked(shape: Shape, **fields) -> Record:
    return Record(
        "path",
        {
            "shape": shape.key,
            "fill": None,
            "stroke": np.array([[1.0, 1.0, 1.0, 1.0]]),
            "stroke_width": 4.0,
            "joint": "auto",
            "cap": "auto",
            "space": "screen",
            "z_index": 0.0,
            "shade_in_3d": False,
            **fields,
        },
    )


def _square_closing(gap: float) -> np.ndarray:
    corners = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [gap, 0, 0]], float)
    return np.concatenate(
        [np.linspace(a, b, 4) for a, b in zip(corners[:-1], corners[1:], strict=True)]
    )


def _sharp() -> np.ndarray:
    """A path whose reversal turns on arms of a few 1/256 px: a pan by a
    fraction of a pixel moves Cairo's decision of its join.
    """
    j = np.array([1.0, 0.5, 0.0])
    start, end = j - [1.0, 0, 0], j + [-1.0, 0.05, 0]
    return np.array(
        [
            start,
            start + [0.3, 0, 0],
            j - [6.3 * _UNIT, -1.4 * _UNIT, 0],
            j,
            j,
            j + [-2.4 * _UNIT, 0.7 * _UNIT, 0],
            end + [0.3, 0, 0],
            end,
        ]
    )


def _panned_until_moved(points: np.ndarray) -> list[dict]:
    """Views panned step by step until one moves ``points``' joins, then
    a pan back: views that move them and views that do not.
    """
    views = [dict(_FLAT)]
    seen = {joins.joins(points, _FLAT)}
    for k in range(1, 64):
        shift = (k * _UNIT / 7, 0.0, 0.0)
        moved = dict(_FLAT, frame_center=shift, mapping_centre=shift)
        views.append(moved)
        if joins.joins(points, moved) not in seen:
            break
    else:
        pytest.fail("no pan moved the decision")
    return [*views, dict(_FLAT)]


def _two_faces(shape: Shape) -> tuple[Record, list[PaintTable]]:
    fills = PaintTable(np.array([[1.0, 0, 0, 1], [0, 0, 1, 1]]))
    strokes = PaintTable(np.array([[1.0, 1, 1, 1], [1, 1, 1, 1]]))
    record = Record(
        "face_group",
        {
            "shape": shape.key,
            "fill": None,
            "stroke": None,
            "background_stroke": None,
            "stroke_width": 1.0,
            "background_stroke_width": 0.0,
            "joint": "auto",
            "cap": "auto",
            "face_fill": fills.key,
            "face_stroke": strokes.key,
            "uv": np.array([[0, 0], [1, 0]], dtype=np.uint32),
            "grid": (2, 1),
            "space": "screen",
            "z_index": 0.0,
            "shade_in_3d": False,
        },
    )
    return record, [fills, strokes]


def _stream() -> list[Delta]:
    """A stream through every branch the measure sits on: uploads, a path
    whose joins a pan moves (set again by the view pass), one revealed, a
    face group whose faces a path also draws (measured two ways), a shape a
    record begins to draw another way in a later delta, a release, and a
    wider frame that changes the grid (everything snapped again).
    """
    sharp = Shape("path", _sharp())
    first = _square_closing(0.0)
    pair = Shape("path", np.concatenate([first, first + [2e-6, 0, 0]]))
    group, tables = _two_faces(pair)
    plain = Shape("path", _square_closing(3e-5))
    deltas = [
        Delta(
            seq=0,
            view=dict(_FLAT),
            upload=[sharp, pair, plain],
            upload_paints=tables,
            set=[
                (1, _stroked(sharp)),
                (2, group),
                (3, _stroked(plain, reveal=(0.0, 0.5))),
            ],
        )
    ]
    views = _panned_until_moved(_sharp())
    for seq, view in enumerate(views[1:], start=1):
        deltas.append(Delta(seq=seq, view=view))
    seq = len(deltas)
    deltas.append(Delta(seq=seq, set=[(4, _stroked(pair))]))
    deltas.append(Delta(seq=seq + 1, view=_WIDE))
    deltas.append(Delta(seq=seq + 2, remove=[3], release=[plain.key]))
    deltas.append(Delta(seq=seq + 3, view=dict(_WIDE, frame_center=(0.1, 0, 0))))
    return deltas


def _same(a, b) -> bool:
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a, b = np.asarray(a), np.asarray(b)
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, Shape) and isinstance(b, Shape):
        return (
            a.kind == b.kind
            and a.key == b.key
            and a.emitted == b.emitted
            and _same(a.data, b.data)
        )
    if isinstance(a, Record) and isinstance(b, Record):
        return a.kind == b.kind and _same(a.fields, b.fields)
    if isinstance(a, PaintTable) and isinstance(b, PaintTable):
        return a.key == b.key and _same(a.rows, b.rows)
    return type(a) is type(b) and a == b


def _snapped(measure: bool, stream: list[Delta] | None = None, **kw) -> list[Delta]:
    snapper = Canonical(planes=kw.get("planes", False), measure=measure)
    return [snapper(delta) for delta in (_stream() if stream is None else stream)]


def _handed(measure: bool, stream: list[Delta] | None = None, **kw) -> list[Delta]:
    # The stream's pair of squares is decided otherwise by design (counted
    # when measured): not this comparison's subject.
    with expected_disagreements():
        return _snapped(measure, stream, **kw)


#: Every part of a delta.
_PARTS = tuple(part.name for part in dataclasses.fields(Delta))


def test_production_does_not_measure():
    """Imported as production imports it, with no test session around it,
    the snap does not measure.
    """
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST")}
    probe = (
        "from arachne.frame_ir import canonical\n"
        "print(canonical.MEASURE, canonical.Canonical(planes=False)._measuring)"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.split() == ["False", "False"]


def test_the_test_session_measures():
    assert canonical.MEASURE is True
    assert Canonical(planes=False)._measuring is True
    assert Canonical(planes=False, measure=False)._measuring is False


def test_the_stream_regrids():
    snapper = Canonical(planes=False)
    grids = []
    with expected_disagreements():
        for delta in _stream():
            snapper(delta)
            grids.append(snapper.grid)
    assert len(set(grids)) > 1, grids


def test_the_stream_sets_a_path_again_for_its_joins():
    """The stream exercises the view pass: some delta that only moves the
    view sets the sharp path again, with other joins.
    """
    handed = _handed(True)
    first = handed[0].set[0][1].fields["joins"]
    again = [
        d.set
        for d in handed[1:]
        if d.view is not None and any(s == 1 for s, _ in d.set)
    ]
    assert again
    assert any(dict(s)[1].fields["joins"] != first for s in again)


@pytest.mark.snaps_unmeasured
def test_unmeasured_hands_on_the_same_deltas():
    measured, unmeasured = _handed(True), _handed(False)
    assert len(measured) == len(unmeasured)
    for k, (a, b) in enumerate(zip(measured, unmeasured, strict=True)):
        for name in _PARTS:
            assert _same(getattr(a, name), getattr(b, name)), (k, name)


class _ShadedSolids(ThreeDScene):
    """A shaded curve and a shaded surface: records the core decides planes
    and normals for.
    """

    def construct(self):
        spring = ParametricFunction(
            lambda u: (1.2 * np.cos(u), 1.2 * np.sin(u), u * 0.05),
            color=RED,
            t_range=(-TAU, TAU, 0.05),
        ).set_shade_in_3d(True)
        surface = Surface(
            lambda u, v: (u, v, 0.3 * np.sin(u) * np.cos(v)),
            u_range=(-1, 1),
            v_range=(-1, 1),
            resolution=(4, 4),
        )
        self.add(spring, surface)
        self.set_camera_orientation(phi=70 * DEGREES, theta=-50 * DEGREES)
        self.wait(1 / 15)
        self.move_camera(theta=-30 * DEGREES, run_time=2 / 15)


class _InstancedBatch(ThreeDScene):
    """A field of arrows, which reaches the core as one instanced batch of
    canonical prototypes (factored, each arrow at its own placement), and a
    run of circles of one shape, batched as it is, under a camera turning
    from CE's default orientation.
    """

    def construct(self):
        field = ArrowVectorField(
            lambda p: np.array([np.sin(p[1]) + 0.3, np.cos(p[0]), 0.0]),
            x_range=[-3, 3, 1],
            y_range=[-2, 2, 1],
        )
        circles = VGroup(
            *(
                Circle(radius=0.6, fill_opacity=0.6, color=c).set_stroke(width=5)
                for c in (RED, BLUE, RED, BLUE)
            )
        )
        self.add(field, circles)
        self.wait(1 / 15)
        self.move_camera(theta=-80 * DEGREES, run_time=2 / 15)


@dataclasses.dataclass
class _Made:
    """One Canonical's stream in a render: its light, and each delta it was
    handed with the frame's grid it was handed it under.
    """

    light: Any
    deltas: list[tuple[float | None, Delta]]


#: Each scene the wire comparison renders: what the snap's paths since the
#: lean snap was first built exercise, and the render's settings.
_SCENES = {
    # Planes and normals, decided by the core on the values as made.
    "shaded": (_ShadedSolids, {}),
    # The soft light: a face group's corner normals.
    "soft light": (_ShadedSolids, {"core_light": "soft"}),
    # Instancing: canonical prototypes held as they are, instances records'
    # parts and placements.
    "instanced": (_InstancedBatch, {}),
}


@functools.cache
def _rendered(name: str) -> tuple[_Made, ...]:
    """The streams a core render of the scene ``name`` handed each Canonical,
    as made: one per Canonical, in the order it was first handed a delta.
    """
    scene_class, settings = _SCENES[name]
    call = Canonical.__call__
    made: dict[int, _Made] = {}
    # Each Canonical kept alive, so that no other takes its id.
    snappers: list[Canonical] = []

    def keeping(self, delta):
        stream = made.get(id(self))
        if stream is None:
            snappers.append(self)
            stream = made[id(self)] = _Made(self.light, [])
        stream.deltas.append((self.frame_grid, delta))
        return call(self, delta)

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(Canonical, "__call__", keeping)
        render(
            scene_class,
            15,
            draw_path="core",
            pixel_width=192,
            pixel_height=108,
            **settings,
        )
    return tuple(made.values())


def _replayed(made: tuple[_Made, ...], measure: bool) -> list[Delta]:
    """``made`` snapped again as the core painter snapped it (its decider on,
    in its light, each delta under its frame's grid), measured or not.
    """
    found = []
    for stream in made:
        snapper = Canonical(light=stream.light, measure=measure)
        for grid, delta in stream.deltas:
            snapper.frame_grid = grid
            found.append(snapper(delta))
    return found


def _exercised(name: str, handed: list[Delta]) -> None:
    """``handed`` reaches what the scene ``name`` is rendered for."""
    fields = {part for d in handed for _, r in d.set for part in r.fields}
    kinds = {r.kind for d in handed for _, r in d.set}
    if name == "shaded":
        assert {"planes", "normals"} <= fields, fields
    elif name == "soft light":
        assert "corner_normals" in fields, fields
    else:
        assert "instances" in kinds, kinds
        assert "parts" in fields, fields
        assert any(shape.emitted for d in handed for shape in d.upload)


@pytest.mark.snaps_unmeasured
@pytest.mark.parametrize("name", list(_SCENES))
def test_unmeasured_hands_the_core_the_same_bytes(name):
    """With the core's decider on, as the core painter snaps (``planes``), in
    the render's light: what it decides on the values as made (planes,
    normals, a face group's corner normals) and what instancing hands it
    (prototypes held as they are, instances records) are handed on unchanged,
    field by field and on the wire.
    """
    pytest.importorskip("arachne_core")
    made = _rendered(name)
    measured = _replayed(made, True)
    unmeasured = _replayed(made, False)
    _exercised(name, measured)
    assert len(measured) == len(unmeasured)
    for k, (a, b) in enumerate(zip(measured, unmeasured, strict=True)):
        for part in _PARTS:
            assert _same(getattr(a, part), getattr(b, part)), (k, part)
    sent = [
        (a.to_core().to_bytes(), b.to_core().to_bytes())
        for a, b in zip(measured, unmeasured, strict=True)
    ]
    assert all(a for a, _ in sent)
    for k, (a, b) in enumerate(sent):
        assert a == b, k


@pytest.mark.snaps_unmeasured
@pytest.mark.parametrize("name", list(_SCENES))
def test_the_guard_fails_each_scene_snapped_unmeasured(name):
    """The shapes each scene's stream snaps are counted: measured, the guard
    passes; unmeasured, it fails, so it never passes such a stream on
    nothing.
    """
    pytest.importorskip("arachne_core")
    made = _rendered(name)
    before = dict(canonical.point_equality_counts)
    with point_equality_guard():
        _replayed(made, True)
    assert canonical.point_equality_counts["measured"] > before["measured"]
    with (
        pytest.raises(AssertionError, match="without the point-equality measure"),
        point_equality_guard(),
    ):
        _replayed(made, False)


@pytest.mark.snaps_unmeasured
def test_measuring_measures_and_unmeasured_does_not(monkeypatch):
    """Measured, the face group's pair of squares is measured (a path draws
    them as one, which joins where the faces do not) and the disagreement
    counted; unmeasured, nothing is measured and nothing kept for it.
    """
    calls = {True: 0, False: 0}
    real = canonical._measure
    measuring_now = [True]

    def counting(points, snapped, uses):
        calls[measuring_now[0]] += 1
        return real(points, snapped, uses)

    monkeypatch.setattr(canonical, "_measure", counting)
    found, counts = {}, {}
    for measure in (True, False):
        measuring_now[0] = measure
        before = dict(canonical.point_equality_counts)
        snapper = Canonical(planes=False, measure=measure)
        with expected_disagreements() as made:
            for delta in _stream():
                snapper(delta)
        found[measure] = made
        counts[measure] = {
            k: canonical.point_equality_counts[k] - before[k] for k in before
        }
        if not measure:
            assert snapper._measured == {}
    assert calls[True] > 0
    assert found[True]
    assert counts[True]["measured"] > 0
    assert counts[True]["unmeasured"] == 0
    assert calls[False] == 0
    assert found[False] == []
    assert counts[False]["measured"] == 0
    assert counts[False]["unmeasured"] > 0


@pytest.mark.snaps_unmeasured
def test_the_guard_fails_a_test_that_snaps_unmeasured():
    with (
        pytest.raises(AssertionError, match="without the point-equality measure"),
        point_equality_guard(),
    ):
        _handed(False)


def test_the_guard_passes_a_test_that_snaps_measured():
    with point_equality_guard():
        _handed(True)


def test_the_guard_fails_a_session_that_does_not_measure(monkeypatch):
    monkeypatch.setattr(canonical, "MEASURE", False)
    with (
        pytest.raises(AssertionError, match="canonical.MEASURE"),
        point_equality_guard(),
    ):
        pass


def test_the_guard_fails_a_disagreement():
    with (
        expected_disagreements(),
        pytest.raises(AssertionError, match="decided otherwise"),
        point_equality_guard(),
    ):
        canonical.point_equality_disagreements.append((8, 2, 1))


def test_an_empty_inner_guard_leaves_the_outer_its_evidence():
    """A path snapped before an inner guard opens is still the outer's to
    find, the inner guard empty.
    """
    with (
        expected_disagreements() as made,
        pytest.raises(AssertionError, match="decided otherwise"),
        point_equality_guard(),
    ):
        _then_an_empty_guard(_snapped, True)
    assert made


def _then_an_empty_guard(snap, *args, **kw) -> None:
    snap(*args)
    with point_equality_guard(**kw):
        pass


def test_an_inner_guard_that_fails_leaves_the_outer_its_evidence():
    with (
        expected_disagreements(),
        pytest.raises(AssertionError, match="decided otherwise"),
        point_equality_guard(),
        pytest.raises(AssertionError, match="decided otherwise"),
        point_equality_guard(),
    ):
        _snapped(True)


@pytest.mark.snaps_unmeasured
def test_an_inner_guard_that_allows_unmeasured_leaves_the_outer_its_count():
    with (
        pytest.raises(AssertionError, match="without the point-equality measure"),
        point_equality_guard(),
    ):
        _then_an_empty_guard(_snapped, False, unmeasured=True)


def test_expected_disagreements_takes_only_its_own():
    inner: list = []
    with (
        expected_disagreements(),
        pytest.raises(AssertionError, match=r"decided otherwise: \[\(8, 2, 1\)\]"),
        point_equality_guard(),
    ):
        _one_kept_one_taken(inner)
    assert inner == [(4, 3, 1)]


def _one_kept_one_taken(taken: list) -> None:
    canonical.point_equality_disagreements.append((8, 2, 1))
    with expected_disagreements() as inner:
        canonical.point_equality_disagreements.append((4, 3, 1))
    taken.extend(inner)
