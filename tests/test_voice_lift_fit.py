"""Independent question readout and reference-free inference geometry."""

import numpy as np

from bench.voice_lift_fit import (
    anchor,
    features,
    fit,
    independent,
    observations,
    registers,
    select,
)
from shira.mel import letters
from shira.mel_questions import segments


def fixture():
    text = "ты сл+ышишь мой г+олос?"
    plain = text.replace("+", "")
    _, h = letters(text)
    d = np.full(len(plain), 6, dtype=int)
    n = int(d.sum()) // 2
    q = np.zeros((n, 4), "f")
    q[:, 1:3] = 1
    q[:3, 1:3] = -1
    q[-8:, 1:3] = -1
    # Deliberate alignment lag, strong vowel before a sibilant gap.
    use = np.arange(n - 3)
    q[-16:-13, 1:3] = -1
    return text, plain, h, d, q, use


def test_anchor_snaps_to_a_single_voiced_neighborhood():
    _, plain, h, d, q, use = fixture()
    out = anchor(plain, h, d, use, q[use])
    assert out is not None
    t, remaining, after = out
    centre = int(np.argmin(abs(t)))
    assert q[centre, 1] > 0
    np.testing.assert_array_equal(np.diff(t), 2)
    assert after == 1
    assert (remaining == 0).sum() == 1
    assert anchor(plain, h, d, use, q[use] * 0 - 1) is None
    assert anchor(plain, h, d, use[:4], q[:4]) is None
    assert registers(q * 0 - 1) is None


def test_all_linear_terms_bounded_and_local():
    _, plain, h, d, q, _ = fixture()
    _, use, k, g = next(segments(plain, h, d, q))
    clock = anchor(plain, h, d, use, q[use])
    src = registers(q[use])
    x = features(q[use], k, g, clock, src)
    assert x.shape == (len(use), 64)
    assert np.max(np.abs(x)) <= 3
    assert x.dtype == np.float32
    assert not select(*src[:2], clock[0])
    y = np.zeros((len(x), 2))
    y[:, 0] = np.where(clock[0] < -4, -3, 2)
    assert select(y, src[1], clock[0])
    assert fit(x, y, np.ones(len(x))).shape == (64, 2)


def test_training_track_preserves_partition():
    t, _, _, d, q, _ = fixture()
    raw = np.zeros(len(t), dtype=int)
    raw[[c != "+" for c in t]] = d
    z = {
        "text": [t, t],
        "q": np.concatenate([q, q]),
        "truth": np.concatenate([q, q]),
        "d": np.r_[raw, raw],
        "cut": [0, len(q), 2 * len(q)],
        "clock": [0, len(t), 2 * len(t)],
        "split": ["valid", "train"],
    }
    rows = list(observations(z))
    assert [row[0] for row in rows] == ["valid", "train"]
    for _, x, target, meta in rows:
        assert x.shape[1] == 64
        assert not target.any()
        assert len(x) == len(meta)


def test_isolation_removes_shared_clauses_including_noninitial_questions():
    keep, detail = independent(
        ["ещё? повтор+ить?", "новый файл?", "ещ+е?", "хорошо. повторить?", "ответ."],
        ["train", "train", "direct", "valid", "train"],
    )
    assert keep.tolist() == [False, True, True, True, True]
    assert detail["training_clauses"] == 3
    assert detail["held_out_clauses"] == detail["overlap"] == 2
    assert detail["train_items_with_overlap"] == 1
