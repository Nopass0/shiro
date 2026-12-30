import numpy as np
import pytest

from bench.voice_decay import aggregate, category, crossings


def test_end_categories_and_zeroed_stress():
    for word, label in [
        ("м+узыку", "vowel"),
        ("ид+ея", "pair"),
        ("весн+а", "accent_near_end"),
        ("р+исунок", "other"),
        ("рисунок", None),
        ("ч+ай", None),
    ]:
        text = "напомни " + word + "?"
        found = category(text, [int(c != "+") for c in text])
        if label is None:
            assert found is None
        else:
            assert found[0] == label
            assert len(found[1]) == len(text.replace("+", ""))


def test_offset_measures_spectral_energy_not_nominal_symbol_times():
    x = np.full((18, 100), -11.0, np.float32)
    x[:10, :4] = 0
    x[10:14, 40:80] = -1
    row = crossings(x, np.array([11, 2, 5]))
    assert row[:4] == [2, 5, -3, 1]
    assert row[-1] < -50
    report = aggregate([row, row, [1, 4, -2, -2, -35]])
    assert report["earlier_low_crossing"] == 3
    assert report["earlier_full_crossing"] == 1
    assert report["most_common"][0]["frames"] == [2, 5]
    with pytest.raises(ValueError):
        crossings(x[:-1], np.array([11, 2, 5]))
