"""Guards for the offline terminal-digit audit."""

from pathlib import Path

import numpy as np
import pytest

from bench.voice_fortyfive import LEX, OTHER, SIGNATURE, option, signature, verify
from shira import mel_numbers


def test_fortyfive_frozen_and_unique():
    assert signature(LEX + OTHER) == SIGNATURE
    assert len(LEX) == 20 and len(OTHER) == 12
    assert len({key for key, _, _ in LEX + OTHER}) == 32
    assert all(text.rstrip(".!").endswith(" сорок пять") for _, _, text in LEX)
    assert all("сорок пять" not in text for _, _, text in OTHER)


def test_fortyfive_refuses_stale_graphs(tmp_path):
    # No heavy graph initialization before this check.
    wrong = Path(tmp_path, "mel")
    wrong.mkdir()
    (wrong / "text.onnx").write_bytes(b"stale")
    with pytest.raises(ValueError, match="Wrong voice version"):
        verify(tmp_path)


def test_fortyfive_timing_override_is_local():
    source = "посмотр+ю, с+орок пять."
    original = mel_numbers.timing
    text, group = mel_numbers.prepare(source)
    plain = text.replace("+", "")
    d = np.full(len(plain), 3, dtype=np.int32)
    baseline = original(plain, d, 1.09, group)
    with option("longer"):
        modified = mel_numbers.timing(plain, d, 1.09, group)
        assert modified[group.space + 1 : group.end].tolist() == [5, 8, 4, 3]
        np.testing.assert_array_equal(
            modified[: group.space + 1], baseline[: group.space + 1]
        )
    assert original is mel_numbers.timing
    np.testing.assert_array_equal(d, np.full_like(d, 3))
