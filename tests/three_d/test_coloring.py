"""The colourings: frozen values that colour arrays of values."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from arachne import DomainColoring, ScaleColoring, SheetColoring
from arachne.mobject.three_d.coloring import to_bytes


def test_a_scale_of_colours_spreads_them_over_the_values():
    scale = ScaleColoring(("#000000", "#FFFFFF"))
    found = to_bytes(scale.evaluate([0.0, 0.5, 1.0, np.nan]))
    assert found.tolist() == [
        [0, 0, 0, 255],
        [128, 128, 128, 255],
        [255, 255, 255, 255],
        [0, 0, 0, 0],
    ]


def test_a_scale_s_range_fixes_where_its_colours_lie():
    scale = ScaleColoring(("#000000", "#FFFFFF"), range=(0.0, 2.0))
    assert to_bytes(scale.evaluate([1.0, -5.0, 9.0]))[:, 0].tolist() == [128, 0, 255]


def test_stops_at_one_value_make_a_step_there():
    scale = ScaleColoring(
        (("#0000FF", 0.0), ("#0000FF", 0.5), ("#FF0000", 0.5), ("#FF0000", 1.0)),
        jumps=(0.5,),
    )
    found = to_bytes(scale.evaluate([0.0, 0.4999, 0.5, 1.0]))
    assert found[:, :3].tolist() == [[0, 0, 255], [0, 0, 255], [255, 0, 0], [255, 0, 0]]
    assert scale.jumps == (0.5,)


def test_a_scale_is_kept_as_plain_values_and_compares_by_them():
    scale = ScaleColoring(["#FF0000", "#0000FF"])
    assert scale.scale == (((1.0, 0.0, 0.0, 1.0), None), ((0.0, 0.0, 1.0, 1.0), None))
    assert scale == ScaleColoring(("#FF0000", "#0000FF"))
    assert scale != ScaleColoring(("#FF0000", "#0000FF"), range=(0, 1))
    with pytest.raises(dataclasses.FrozenInstanceError):
        scale.range = (0, 1)


@pytest.mark.parametrize(
    ("scale", "kwargs", "message"),
    [
        ((), {}, "at least one colour"),
        (("#000000", ("#FFFFFF", 1.0)), {}, "not a mix"),
        ((("#000000", 1.0), ("#FFFFFF", 0.0)), {}, "must not decrease"),
        ((("#000000", 0.0), ("#FFFFFF", 1.0)), {"range": (0, 1)}, "takes no range"),
        (("#000000", "#FFFFFF"), {"range": (1, 0)}, "must be"),
    ],
)
def test_a_scale_that_cannot_colour_is_refused(scale, kwargs, message):
    with pytest.raises(ValueError, match=message):
        ScaleColoring(scale, **kwargs)


def test_domain_colouring_turns_the_hue_with_the_argument():
    angles = np.arange(16) * 2 * math.pi / 16
    found = DomainColoring().evaluate(np.exp(1j * angles))
    r, g, b = found[:, 0], found[:, 1], found[:, 2]
    top, bottom = found[:, :3].max(axis=1), found[:, :3].min(axis=1)
    span = top - bottom
    hue = (
        np.where(
            top == r,
            ((g - b) / span) % 6,
            np.where(top == g, (b - r) / span + 2, (r - g) / span + 4),
        )
        / 6
    )
    np.testing.assert_allclose(hue, angles / (2 * math.pi), atol=1e-12)
    assert (found[:, 3] == 1).all()


def test_domain_colouring_bands_the_modulus_between_powers():
    coloring = DomainColoring(bands=2.0)
    value = coloring.evaluate([1.0, 1.5, 1.999, 2.0, 0.0, np.inf])[:, :3].max(axis=1)
    assert value[0] == pytest.approx(0.6)
    assert value[1] == pytest.approx(0.6 + 0.4 * math.log2(1.5))
    assert value[2] > 0.99
    assert value[3] == pytest.approx(0.6)
    assert value[4] == 0
    assert coloring.evaluate([np.inf])[0, 3] == 0
    with pytest.raises(ValueError, match="must exceed 1"):
        DomainColoring(bands=1)


def test_a_sheet_takes_its_colour_by_index():
    coloring = SheetColoring(("#FF0000", "#00FF00"))
    found = to_bytes(coloring.evaluate(np.array([[0, 1], [2, -1]])))
    assert found[..., 0].tolist() == [[255, 0], [255, 0]]
    with pytest.raises(TypeError, match="integers"):
        coloring.evaluate([0.5])


def test_below_and_at_a_step_on_the_first_stop():
    scale = ScaleColoring((("#0000FF", 0.0), ("#FF0000", 0.0), ("#00FF00", 1.0)))
    found = to_bytes(scale.evaluate([-0.5, 0.0, 0.5]))[:, :3]
    assert found.tolist() == [[0, 0, 255], [255, 0, 0], [128, 128, 0]]


def test_at_and_above_a_step_on_the_last_stop():
    scale = ScaleColoring((("#0000FF", 0.0), ("#FF0000", 1.0), ("#00FF00", 1.0)))
    found = to_bytes(scale.evaluate([0.5, 1.0, 2.0]))[:, :3]
    assert found.tolist() == [[128, 0, 128], [0, 255, 0], [0, 255, 0]]
