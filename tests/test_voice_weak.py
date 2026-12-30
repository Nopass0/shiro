"""Keep the rejected hidden-context experiments auditable."""

import numpy as np
import pytest

from bench.voice_weak import _RIVAL, clocks, encode, located
from shira.mel import letters


@pytest.mark.parametrize(
    ("text", "kinds"),
    (
        ("без советов", ["twin"]),
        ("без советов. насчёт совета?", ["twin", "lamp", "lip"]),
        ("подскажи насчёт", ["lamp"]),
        ("о совете и проверке", ["lip", "lip"]),
        ("общее совещание", []),
        ("что насчёт?", ["lamp"]),
        ("проверю это позже", ["lip"]),
        ("одна минута", []),
    ),
)
def test_weak_sites_are_bounded_by_the_original_clock(text, kinds):
    events = list(located(text))
    assert [row.kind for row in events] == kinds
    clock = np.full(len(text), 5)
    after = clocks(text, events, clock, 1.09)
    np.testing.assert_array_equal(clock, 5)
    assert np.all(after >= 0)
    assert after.shape == clock.shape
    assert [r for r in _RIVAL if r == "other"] == []


def test_beats_and_nested_contexts_preserve_shape_and_input():
    t = "без сов+етов, всё насчёт сов+ета."
    plain = t.replace("+", "")
    events = list(located(plain))
    n = len(plain)
    x = np.zeros((1, n, 256), "f")
    assert encode(t, events, None, None, x, "beat") is x

    class Encoder:
        def run(self, _, payload):
            ids = payload["ids"]
            assert ids.shape[1] == n + 2
            assert payload["hints"][0, :, 2].sum() == letters(t)[1][:, 2].sum()
            return np.repeat(ids[:, :, None].astype("f"), 256, axis=-1), None

    for tag in ("veil", "friction"):
        y = encode(t, events, None, Encoder(), x, tag)
        assert y.shape == x.shape
        assert np.isfinite(y).all() and y.any()
        np.testing.assert_array_equal(x, 0)
        np.testing.assert_array_equal(y[:, :4], 0)
        np.testing.assert_array_equal(y[:, -3:], 0)
