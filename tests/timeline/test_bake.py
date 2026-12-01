"""The bake: immutable contents keyed by their canonical bytes, and the
occurrences that place them in a record, read by tick.
"""

from __future__ import annotations

import dataclasses
import hashlib
import struct
from fractions import Fraction

import numpy as np
import pytest

from arachne.timeline.bake import (
    BakeContent,
    BakeFinding,
    BakeIdentity,
    Bakes,
    Binding,
    Channel,
    EventTable,
)

IDENTITY = BakeIdentity(
    producer="a producer",
    producer_version="1.0",
    solver="a solver",
    solver_version="2.0",
    integrator="symplectic Euler",
    build="toolchain 1; x86_64; sse2",
    features=("b", "a"),
)
DECLARATION = hashlib.blake2b(b"a declaration", digest_size=16).digest()


def _content(ticks: int = 4, *, scale: float = 1.0, events=None) -> BakeContent:
    pose = np.arange(ticks * 2 * 3, dtype=float).reshape(ticks, 2, 3) * scale
    return BakeContent(
        IDENTITY,
        ticks,
        {
            "pose": Channel("f32", "u", pose),
            "energy": Channel("f64", "1", np.linspace(0, 1, ticks)),
        },
        {"contact": EventTable(events)} if events is not None else None,
    )


def _sealed(bakes: Bakes, content: BakeContent, first_tick: int, **given):
    ordinal = bakes.begin()
    return bakes.seal(
        ordinal,
        content,
        first_tick=first_tick,
        closed=True,
        declaration=DECLARATION,
        **given,
    )


def test_two_occurrences_of_one_content_with_their_own_bindings():
    bakes = Bakes()
    first = _sealed(bakes, _content(), 0, bindings=(Binding("s.py:3#0", "pose", 0),))
    second = _sealed(bakes, _content(), 0, bindings=(Binding("s.py:9#0", "pose", 0),))
    assert len(bakes.contents) == 1
    assert first.content == second.content
    assert (first.ordinal, second.ordinal) == (0, 1)
    assert first.bindings != second.bindings
    assert bakes.occurrences == (first, second)
    assert np.array_equal(bakes.row(0, 2)["pose"], bakes.row(1, 2)["pose"])


def test_two_stays_of_equal_content_answer_on_both_sides_of_their_ends():
    bakes = Bakes()
    early = _sealed(bakes, _content(), 0)
    late = _sealed(bakes, _content(), 30)
    assert (early.first_tick, early.last_tick) == (0, 3)
    assert (late.first_tick, late.last_tick) == (30, 33)
    content = bakes.content_of(1)
    for ordinal, first, last in ((0, 0, 3), (1, 30, 33)):
        assert bakes.row(ordinal, first - 1) is None
        assert bakes.row(ordinal, last + 1) is None
        start, end = bakes.row(ordinal, first), bakes.row(ordinal, last)
        assert (start.index, start.tick, end.index, end.tick) == (0, first, 3, last)
        assert np.array_equal(end["pose"], content.channels["pose"].values[3])
    # An instant reads the last tick at or before it.
    assert bakes.at(1, Fraction(31, 60)).index == 1
    assert bakes.at(1, Fraction(31, 60) + Fraction(1, 121)).index == 1
    assert bakes.at(1, Fraction(30, 60) - Fraction(1, 1000)) is None
    # A row is read-only.
    with pytest.raises(ValueError, match="read-only"):
        bakes.row(0, 0)["pose"][0, 0] = 1.0


def test_a_channel_need_not_be_about_any_mobject():
    bakes = Bakes()
    grid = BakeContent(
        IDENTITY, 2, {"density": Channel("f32", "1", np.ones((2, 8, 8)))}
    )
    occurrence = _sealed(bakes, grid, 5)
    assert occurrence.bindings == ()
    assert bakes.row(0, 6)["density"].shape == (8, 8)


def test_contacts_that_begin_at_one_tick_are_in_the_canonical_order():
    events = [[2, 3, 4, 1], [2, 0, 1, 1], [1, 0, 2, 0], [2, 0, 1, 0]]
    content = _content(events=events)
    assert content.events["contact"].rows.tolist() == [
        [1, 0, 2, 0],
        [2, 0, 1, 0],
        [2, 0, 1, 1],
        [2, 3, 4, 1],
    ]
    shuffled = _content(events=list(reversed(events)))
    assert shuffled.canonical_bytes() == content.canonical_bytes()
    assert shuffled.key == content.key


def test_two_encodings_of_one_content_are_byte_equal_and_one_value_moves_the_key():
    one = _content()
    other = BakeContent(
        _fields(features=("a", "b")),
        4,
        {"energy": one.channels["energy"], "pose": one.channels["pose"]},
    )
    assert other.canonical_bytes() == one.canonical_bytes()
    assert (
        other.key
        == one.key
        == hashlib.blake2b(one.canonical_bytes(), digest_size=16).digest()
    )
    pose = one.channels["pose"].values.copy()
    pose[2, 1, 0] = np.nextafter(pose[2, 1, 0], np.float32(np.inf))
    changed = BakeContent(
        IDENTITY,
        4,
        {"pose": Channel("f32", "u", pose), "energy": one.channels["energy"]},
    )
    assert changed.key != one.key
    assert _content(scale=-0.0).key != _content(scale=0.0).key


def _fields(**changed) -> BakeIdentity:
    values = {
        name: getattr(IDENTITY, name)
        for name in (
            "producer",
            "producer_version",
            "solver",
            "solver_version",
            "integrator",
            "build",
            "features",
        )
    }
    return BakeIdentity(**{**values, **changed})


def test_the_identity_is_in_the_key():
    assert (
        _content().key
        != BakeContent(_fields(solver_version="2.1"), 4, dict(_content().channels)).key
    )


def test_the_canonical_layout():
    content = BakeContent(
        _fields(features=("z", "y")),
        2,
        {"x": Channel("f32", "u", [1.0, 2.0])},
        {"e": EventTable([[1, 7]])},
    )
    data = content.canonical_bytes()

    def text(value: str) -> bytes:
        return struct.pack("<I", len(value.encode())) + value.encode()

    head = b"ARBK" + struct.pack("<I", 1)
    strings = b"".join(
        text(s)
        for s in (
            "a producer",
            "1.0",
            "a solver",
            "2.0",
            "symplectic Euler",
            "toolchain 1; x86_64; sse2",
            "y,z",
        )
    )
    channel = (
        text("x") + struct.pack("<BB", 1, 0) + text("u") + struct.pack("<2f", 1, 2)
    )
    events = text("e") + struct.pack("<BI", 2, 1) + struct.pack("<2I", 1, 7)
    assert data == (
        head
        + strings
        + struct.pack("<II", 2, 1)
        + channel
        + struct.pack("<I", 1)
        + events
    )


def test_a_non_finite_value_is_stored_as_the_one_quiet_nan():
    payload = np.array([np.nan, -np.nan, np.inf, -np.inf], dtype=np.float32)
    payload.view(np.uint32)[1] = 0xFFC00123
    stored = Channel("f32", "1", payload).values
    assert stored.view(np.uint32).tolist() == [0x7FC00000] * 4
    wide = Channel("f64", "1", payload.astype(np.float64)).values
    assert wide.view(np.uint64).tolist() == [0x7FF8000000000000] * 4


def test_a_seal_names_what_its_content_holds():
    bakes = Bakes()
    with pytest.raises(KeyError, match="No stay"):
        bakes.seal(0, _content(), first_tick=0, closed=True, declaration=DECLARATION)
    ordinal = bakes.begin(live="what computes it")
    assert bakes.live(ordinal) == "what computes it"
    assert bakes.row(ordinal, 0) is None
    with pytest.raises(ValueError, match="no channel"):
        bakes.seal(
            ordinal,
            _content(),
            first_tick=0,
            closed=True,
            declaration=DECLARATION,
            bindings=(Binding("s.py:3#0", "velocity", 0),),
        )
    with pytest.raises(ValueError, match="past"):
        bakes.seal(
            ordinal,
            _content(),
            first_tick=0,
            closed=True,
            declaration=DECLARATION,
            bindings=(Binding("s.py:3#0", "pose", 2),),
        )
    with pytest.raises(ValueError, match="outside the stay"):
        bakes.seal(
            ordinal,
            _content(),
            first_tick=0,
            closed=True,
            declaration=DECLARATION,
            findings=(BakeFinding("sim.unstable", 4, ("s.py:3#0",)),),
        )
    sealed = bakes.seal(
        ordinal,
        _content(),
        first_tick=0,
        closed=False,
        declaration=DECLARATION,
        findings=(BakeFinding("sim.unstable", 3, ["s.py:3#0"], {"speed": 9.0}),),
    )
    assert sealed.findings[0].ids == ("s.py:3#0",)
    with pytest.raises(KeyError):
        bakes.live(ordinal)


def test_a_content_holds_its_rows():
    with pytest.raises(ValueError, match="one row or more"):
        BakeContent(IDENTITY, 0, {})
    with pytest.raises(ValueError, match="holds 3 rows, not 4"):
        BakeContent(IDENTITY, 4, {"x": Channel("f32", "1", np.zeros(3))})
    with pytest.raises(ValueError, match="past the last"):
        BakeContent(IDENTITY, 4, {}, {"contact": EventTable([[4, 0, 1, 1]])})
    with pytest.raises(ValueError, match="one of"):
        Channel("f16", "1", np.zeros(3))


def test_a_record_s_bakes_pickle():
    """What a record holds can be handed to another process."""
    import pickle

    bakes = Bakes()
    content = _content(events=[[1, 0, 1, 1]])
    _sealed(
        bakes,
        content,
        3,
        findings=(BakeFinding("sim.unstable", 1, ("s.py:3#0",), {"speed": 9.0}),),
    )
    again = pickle.loads(pickle.dumps(bakes))
    assert again.content_of(0).canonical_bytes() == content.canonical_bytes()
    assert again.occurrences == bakes.occurrences
    assert np.array_equal(again.row(0, 4)["pose"], bakes.row(0, 4)["pose"])


def _assert_immutable(content: BakeContent) -> None:
    key = content.key
    for name, value in (("key", b"0" * 16), ("ticks", 9), ("identity", IDENTITY)):
        with pytest.raises(AttributeError, match="immutable"):
            setattr(content, name, value)
    channel = content.channels["pose"]
    with pytest.raises(AttributeError, match="immutable"):
        channel.unit = "m"
    values = channel.values
    assert not values.flags.owndata
    with pytest.raises(ValueError, match="read-only"):
        values[0, 0, 0] = 1.0
    with pytest.raises(ValueError, match="WRITEABLE"):
        values.flags.writeable = True
    # A read's shape is its own.
    values.shape = (-1,)
    assert channel.values.shape == (4, 2, 3)
    rows = content.events["contact"].rows
    with pytest.raises(ValueError, match="WRITEABLE"):
        rows.flags.writeable = True
    with pytest.raises(AttributeError, match="immutable"):
        content.events["contact"]._data = b""
    with pytest.raises(TypeError):
        content.channels["other"] = channel
    assert (
        content.key
        == key
        == hashlib.blake2b(content.canonical_bytes(), digest_size=16).digest()
    )


def test_a_content_cannot_change_after_it_is_keyed_before_or_after_pickling():
    import pickle

    content = _content(events=[[1, 0, 1, 1]])
    _assert_immutable(content)
    again = pickle.loads(pickle.dumps(content))
    assert again.key == content.key
    assert again.canonical_bytes() == content.canonical_bytes()
    _assert_immutable(again)
    finding = BakeFinding("sim.unstable", 1, ("s.py:3#0",), {"speed": 9.0})
    with pytest.raises(TypeError):
        finding.detail["speed"] = 1.0
    assert pickle.loads(pickle.dumps(finding)) == finding


@pytest.mark.parametrize(
    "rows",
    [
        [[1.5, 0]],
        [[np.nan, 0]],
        [[np.inf, 0]],
        [[True, False]],
        [["1", "0"]],
        [[-1, 0]],
    ],
    ids=["fraction", "nan", "inf", "bool", "text", "negative"],
)
def test_an_event_table_holds_unsigned_integers_only(rows):
    with pytest.raises(ValueError, match="unsigned 32-bit integers"):
        EventTable(rows)


def test_an_event_table_takes_whole_floats():
    assert EventTable([[2.0, 1.0]]).rows.tolist() == [[2, 1]]


@pytest.mark.parametrize(
    "rows",
    [
        # 0xFFFFFFFF as a float32 is 2**32, so the bound is not compared there.
        np.array([[2**32, 0]], dtype=np.float32),
        np.array([[2**32, 0]], dtype=np.float64),
        np.array([[2**32, 0]], dtype=np.int64),
        np.array([[2**64 - 1, 0]], dtype=np.uint64),
    ],
    ids=["float32", "float64", "int64", "uint64"],
)
def test_an_event_table_refuses_2_to_the_32(rows):
    with pytest.raises(ValueError, match="unsigned 32-bit integers"):
        EventTable(rows)


def test_an_event_table_takes_the_largest_values_exactly():
    below = float(np.float32(2**32 - 256))  # the largest float32 below 2**32
    assert EventTable(np.array([[below, 0]], dtype=np.float32)).rows.tolist() == [
        [2**32 - 256, 0]
    ]
    largest = np.array([[2**32 - 1, 0]], dtype=np.int64)
    assert EventTable(largest).rows.tolist() == [[2**32 - 1, 0]]


def test_an_identitys_features_are_a_tuple_of_its_own():
    features = ["b", "a"]
    identity = dataclasses.replace(IDENTITY, features=features)
    features.append("c")
    assert identity.features == ("b", "a")
    assert identity.strings() == IDENTITY.strings()
    with pytest.raises(dataclasses.FrozenInstanceError):
        identity.features = ("c",)  # type: ignore[misc]
    with pytest.raises(TypeError, match="tuple of strings"):
        dataclasses.replace(IDENTITY, features="ab")


@pytest.mark.parametrize(
    "features", [("a,b",), ("",), (1,)], ids=["comma", "empty", "int"]
)
def test_a_feature_is_one_unambiguous_name(features):
    """Features are joined with commas, so ``('a,b',)`` would read as
    ``('a', 'b')``.
    """
    with pytest.raises(ValueError, match="non-empty string without a comma"):
        dataclasses.replace(IDENTITY, features=features)


def test_an_identitys_fields_are_strings():
    with pytest.raises(TypeError, match="are strings"):
        dataclasses.replace(IDENTITY, solver_version=2.0)


def _f32_bytes(values) -> bytes:
    return np.asarray(values, dtype="<f4").tobytes()


def test_an_adopted_channel_keeps_the_bytes_it_is_handed():
    data = _f32_bytes(np.arange(24).reshape(4, 2, 3))
    channel = Channel.adopt("f32", "u", data, (4, 2, 3))
    assert channel._data is data
    row = channel.values[2]
    owner = row
    while isinstance(owner, np.ndarray):
        owner = owner.base
    assert owner is data
    assert not row.flags.writeable
    assert row.tolist() == [[12.0, 13.0, 14.0], [15.0, 16.0, 17.0]]


def test_an_adopted_channel_is_a_channel_made_the_landed_way():
    import pickle

    values = np.arange(4 * 2 * 3, dtype=np.float32).reshape(4, 2, 3) - 7.5
    values[1, 0, 2] = np.nan
    landed = Channel("f32", "u", values)
    adopted = Channel.adopt("f32", "u", _f32_bytes(landed.values), (4, 2, 3))
    assert (adopted.dtype, adopted.unit) == (landed.dtype, landed.unit)
    assert (adopted.shape, adopted.rows) == (landed.shape, landed.rows) == ((2, 3), 4)
    assert adopted.values.dtype == landed.values.dtype
    assert adopted.values.tobytes() == landed.values.tobytes()
    assert repr(adopted) == repr(landed)
    assert pickle.dumps(adopted) == pickle.dumps(landed)
    again = pickle.loads(pickle.dumps(adopted))
    assert again.values.tobytes() == landed.values.tobytes()

    def content(pose: Channel) -> BakeContent:
        energy = Channel("f64", "1", np.linspace(0, 1, 4))
        return BakeContent(IDENTITY, 4, {"pose": pose, "energy": energy})

    assert content(adopted).canonical_bytes() == content(landed).canonical_bytes()
    assert content(adopted).key == content(landed).key
    with pytest.raises(AttributeError, match="immutable"):
        adopted.unit = "m"


@pytest.mark.parametrize(
    ("dtype", "unit", "data", "shape", "error", "words"),
    [
        ("f32", "1", _f32_bytes(np.zeros(6)), (2, 4), ValueError, "24 bytes"),
        ("f32", "1", _f32_bytes(np.zeros(6)), (7,), ValueError, "28 bytes"),
        ("f64", "1", np.zeros(3).tobytes(), (3,), ValueError, "f32"),
        ("f16", "1", _f32_bytes(np.zeros(3)), (3,), ValueError, "f32"),
        ("f32", 1, _f32_bytes(np.zeros(3)), (3,), TypeError, "unit"),
        ("f32", "1", bytearray(12), (3,), TypeError, "bytes"),
        ("f32", "1", memoryview(bytes(12)), (3,), TypeError, "bytes"),
        ("f32", "1", np.zeros(3, dtype=np.float32), (3,), TypeError, "bytes"),
        ("f32", "1", bytes(12), (), ValueError, "row axis"),
        ("f32", "1", bytes(12), (3, -1), ValueError, "shape"),
        ("f32", "1", bytes(12), (3.0,), TypeError, "shape"),
        ("f32", "1", bytes(4), (1,) * 65, ValueError, "not an array's"),
        ("f32", "1", b"", (0, 2**63), ValueError, "not an array's"),
    ],
    ids=[
        "too short",
        "too long",
        "f64",
        "an unknown type",
        "a unit that is no string",
        "a bytearray",
        "a memoryview",
        "an array",
        "no row axis",
        "a negative length",
        "a float length",
        "more axes than an array has",
        "an empty shape too large for an array",
    ],
)
def test_an_adoption_refuses_what_is_not_a_channel_s_bytes(
    dtype, unit, data, shape, error, words
):
    with pytest.raises(error, match=words):
        Channel.adopt(dtype, unit, data, shape)


def test_an_adopted_channel_may_hold_no_rows():
    channel = Channel.adopt("f32", "u", b"", (0, 2))
    assert (channel.rows, channel.shape) == (0, (2,))
    assert channel.values.shape == (0, 2)


@pytest.mark.parametrize(
    "bits",
    [0xFFC00000, 0x7FC00001, 0x7F800001, 0x7F800000, 0xFF800000],
    ids=["negative nan", "nan with a payload", "signalling nan", "inf", "-inf"],
)
def test_an_adoption_refuses_a_non_finite_value_that_is_not_the_one_quiet_nan(bits):
    values = np.zeros(10, dtype="<f4")
    values.view("<u4")[3] = 0x7FC00000
    assert Channel.adopt("f32", "1", values.tobytes(), (5, 2)).rows == 5
    values.view("<u4")[7] = bits
    with pytest.raises(ValueError, match="quiet NaN"):
        Channel.adopt("f32", "1", values.tobytes(), (5, 2))


def test_an_adoption_finds_a_non_canonical_value_in_the_last_piece():
    # Past several of the pieces the check reads, in a short last one.
    values = np.zeros(2**22 + 5, dtype="<f4")
    values.view("<u4")[-1] = 0xFFC00000
    with pytest.raises(ValueError, match="quiet NaN"):
        Channel.adopt("f32", "1", values.tobytes(), (values.size,))


def test_adopting_32_mib_copies_none_of_it():
    import tracemalloc

    values = np.ones((8, 1024, 1024), dtype="<f4")
    values.view("<u4")[::3, ::5, ::7] = 0x7FC00000
    data = values.tobytes()
    del values
    tracemalloc.start()
    try:
        channel = Channel.adopt("f32", "u/s", data, (8, 1024, 1024))
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 12 * 2**20
    assert channel._data is data
