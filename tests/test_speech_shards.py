import numpy as np
import pytest

from scripts.flow_dataset import target_size
from scripts.speech_shards import Check, cer, compact, crop, pack, restore, unfold


def test_name_endings_are_not_equivalent():
    assert cer("Я Широ.", "я шира") == 1
    assert cer("Я Широ.", "я широ") == 0
    assert cer("Ты всё ещё тут?", "ты все еще тут") == 0
    assert cer("А я?", "") == 1
    assert target_size("Коротко.", 1) < target_size(
        "Второе предложение точно длиннее первого.", 1
    )


def test_nonverbal_context_kept_around_foreground():
    x = np.zeros((320, 256), np.float32)
    x[100:210, 5:70] = 0.18
    assert crop(x.flatten()) == (95, 219)
    x[:] = 0
    assert crop(x.flatten()) is None


def test_private_shard_round_trip(tmp_path):
    x = np.linspace(-11.5, 5, 10000).reshape(100, 100)
    z = compact(x)
    assert np.max(np.abs(x - restore(z))) < 0.034
    fn = tmp_path / "frame.npz"
    row = {
        "id": "fixture",
        "stress": "кит.",
        "length": 100,
        "dur": np.array([20, 38, 34, 8]),
        "mel": z,
    }
    pack(fn, [row] * 3)
    result = list(unfold(fn))
    assert len(result) == 3
    np.testing.assert_array_equal(result[2]["mel"], z)
    with pytest.raises(ValueError):
        pack(fn, [dict(row, dur=np.array([12, 34, 50, 9]))])


def test_ctc_suppression():
    check = object.__new__(Check)
    check.symbols = {0: "а", 1: "б"}
    codes = np.array([[0, 0, 34, 0, 1, 1, 34, 0], [34, 0, 0, 0, 1, 0, 1, 1]])
    assert check.texts(codes) == ["ааба", "абаб"]
