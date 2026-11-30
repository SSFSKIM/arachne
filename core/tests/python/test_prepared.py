"""The prepared frame through the binding (``Stream.prepared``): plain arrays of the frame
``draw(overlay=False)`` draws, the same for the same state, refused as drawing refuses; and
``Stream.draw_clocked``, the same frame with its preparation and rasterization timed apart.
"""

from __future__ import annotations

import arachne_core as ac
import numpy as np
import pytest

STAGES = [
    "check",
    "records",
    "meshes",
    "registry",
    "paths",
    "points",
    "labels",
    "entries",
]

TABLES = {
    "entries": [
        "slot",
        "object",
        "part",
        "kind",
        "drawn",
        "overlay",
        "label",
        "members",
    ],
    "triangles": [
        "corners",
        "edges",
        "bbox",
        "depth",
        "colour",
        "channels",
        "identities",
        "record",
    ],
    "layers": [
        "order",
        "sub",
        "bbox",
        "paint",
        "depth",
        "plane",
        "curve",
        "identities",
        "edges",
    ],
    "edges": ["x0", "y0", "x1", "y1", "dir"],
    "gradients": ["transform", "offset", "p1", "p2", "stops"],
    "lit": ["linear", "alpha", "corner", "shares", "side"],
    "centrelines": ["segments", "margin", "tile_starts", "fine_origin", "cubics"],
    "curve_segments": ["p0", "k0", "p1", "k1", "error", "partners", "bounds"],
    "blocks": ["bbox", "at", "colour", "depth", "order"],
    "registry": [
        "own_unrounded_normal",
        "own_tolerance",
        "points",
        "identities",
        "flat",
    ],
    "identities": ["normal", "offset", "unrounded_normal"],
}


def states():
    """Every frame of every class probe, as ``(name, width, height, stream)``."""
    out = []
    for name, width, height, deltas in ac.probe_fixtures():
        for i in range(len(deltas)):
            stream = ac.Stream()
            for delta in deltas[: i + 1]:
                stream.apply(delta)
            out.append((f"{name}-{i}", width, height, stream))
    return out


def same(a, b) -> bool:
    """Equal values, arrays compared by their bytes (NaN equal to NaN)."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    return a == b


def test_the_prepared_frame_is_the_frame_drawn_under_the_overlay():
    for name, width, height, stream in states():
        p = stream.prepared(width, height)
        assert p["version"] == 1, name
        assert p["size"] == (width, height), name
        assert p["needs"] == [], name
        assert p["background"].shape == (height, width, 4), name
        assert p["background"].dtype == np.uint8, name
        frame = stream.draw(width, height, overlay=False)
        for threads in (1, 4):
            clocked, clock = stream.draw_clocked(width, height, threads=threads)
            np.testing.assert_array_equal(clocked, frame, err_msg=name)
            assert clock["prepare"] >= 0, name
            assert clock["rasterize"] >= 0, name
            assert [stage for stage, _ in clock["stages"]] == STAGES, name
            # The stages are a breakdown of the preparation's wall time, which also holds the
            # work between them (a nanosecond's slack for the seconds' rounding).
            assert sum(s for _, s in clock["stages"]) <= clock["prepare"] + 1e-9, name


def test_two_preparations_of_one_state_are_equal_and_leave_it_drawing_the_same():
    for name, width, height, stream in states():
        before = stream.draw(width, height, overlay=False)
        assert same(stream.prepared(width, height), stream.prepared(width, height)), (
            name
        )
        np.testing.assert_array_equal(stream.draw(width, height, overlay=False), before)


def test_the_tables_are_structured_arrays_whose_indices_land_in_their_own_tables():
    seen = set()
    for name, width, height, stream in states():
        p = stream.prepared(width, height)
        for table, fields in TABLES.items():
            names = p[table].dtype.names
            assert names is not None, (name, table)
            assert set(fields) <= set(names), (name, table, names)
            if len(p[table]):
                seen.add(table)
        t = p["triangles"]
        assert t["corners"].shape[1:] == (3, 2)
        assert t["corners"].dtype == np.int64
        assert t["edges"].shape[1:] == (3, 4)
        if len(t):
            a, b = t["corners"], np.roll(t["corners"], -1, axis=1)
            d = b - a
            np.testing.assert_array_equal(t["edges"][:, :, 0], d[:, :, 0], err_msg=name)
            np.testing.assert_array_equal(
                t["edges"][:, :, 1], -d[:, :, 1], err_msg=name
            )
        layers = p["layers"]
        if len(layers):
            assert layers["edges"].max() <= len(p["edges"]), name
            assert layers["bands"].max() <= len(p["bands"]), name
        starts = p["triangle_bins_starts"]
        assert starts[0] == 0, name
        assert starts[-1] == len(p["triangle_bins_items"]), name
    assert {
        "triangles",
        "layers",
        "edges",
        "centrelines",
        "blocks",
        "registry",
    } <= seen, seen


def test_a_frame_drawing_refuses_is_refused_by_its_preparation_with_the_same_error():
    with pytest.raises(ac.XfError) as drawn:
        ac.Stream().draw(4, 4, overlay=False)
    with pytest.raises(ac.XfError) as prepared:
        ac.Stream().prepared(4, 4)
    assert str(prepared.value) == str(drawn.value)
    delta = ac.FrameDelta(t=(0, 1), seq=0)
    delta.set_view(
        pixel_width=4,
        pixel_height=4,
        background=(0, 0, 0, 1),
        frame_width=14.222222222222221,
        frame_height=8.0,
    )
    delta.set_record("volume", 5, 55, payload=b"\x01\x02")
    delta.set_order([("static", 5, 0)])
    stream = ac.Stream()
    stream.apply(delta)
    with pytest.raises(ac.Unsupported) as drawn:
        stream.draw(4, 4, overlay=False)
    with pytest.raises(ac.Unsupported) as prepared:
        stream.prepared(4, 4)
    assert str(prepared.value) == str(drawn.value)
    with pytest.raises(ac.Unsupported):
        stream.draw_clocked(4, 4)
    # No thread is refused before the frame is prepared, as drawing refuses it, and so is a size
    # out of range before no thread.
    for width, threads in ((4, 0), (0, 0)):
        with pytest.raises(ac.XfError) as drawn:
            stream.draw(width, 4, threads=threads, overlay=False)
        with pytest.raises(ac.XfError) as clocked:
            stream.draw_clocked(width, 4, threads=threads)
        assert str(clocked.value) == str(drawn.value)
