"""Test the isolation of a speculative gain hint from all actions."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from shira.anticipate import SIZE, GainHint, History
from shira.duplex import Front


def path_for(tmp_path, width=8):
    path = tmp_path / "anticipate.npz"
    np.savez(
        path,
        a=np.zeros((SIZE, width)),
        b=np.zeros(width),
        c=np.zeros(width),
        d=np.float32(5.0),
        cut=np.float32(4.0),
    )
    return path


def test_history_is_finite_and_resettable():
    h = History()
    zero = np.zeros(512, "<i2")
    loud = np.full(512, -32768, "<i2")
    a = h.push(loud, 0, False, 0, 0.0, zero).copy()
    assert np.isfinite(a).all() and a.shape == (SIZE,)
    for _ in range(6):
        b = h.push(zero, 1, True, 4, 1, loud)
        assert np.isfinite(b).all()
    h.reset()
    np.testing.assert_array_equal(h.push(loud, 0, False, 0, 0.0, zero), a)
    with pytest.raises(ValueError):
        h.push(zero[1:], 0, False, 0, 0.0, zero)


def test_backoff_and_conditions(tmp_path):
    with pytest.raises(ValueError):
        GainHint(path_for(tmp_path, 65))
    h = GainHint(path_for(tmp_path))
    x = np.ones(512, "<i2")
    assert not h.push(x, 0.84, True, 4, 0.97, x, True)
    assert not h.push(x, 0.84, False, 0, 0, x, False)
    assert h.push(x, 0.84, False, 0, 0, x, True)
    for _ in range(16):
        assert not h.push(x, 0.84, False, 0, 0, x, True)
    assert h.push(x, 0.84, False, 0, 0, x, True)


def test_identical_segment_and_jobs_despite_permanent_false_predictions(
    tmp_path, monkeypatch
):
    def activity(path):
        return SimpleNamespace(
            reset=lambda: None, probability=lambda x: float(x[0] > 900)
        )

    def spot(path):
        return SimpleNamespace(reset=lambda: None, push=lambda x: (0, 0))

    monkeypatch.setattr("shira.duplex.Activity", activity)
    monkeypatch.setattr("shira.duplex.Spotter", spot)

    def play():
        events, jobs = [], []
        front = Front(Path("."), tmp_path, events.append, jobs.append, lambda *_: None)
        for i in range(74):
            x = np.full(512, 1700 if 20 <= i < 48 else 0, "<i2")
            front.packet(x, playing=True)
        return events, jobs

    base, old = play()
    path_for(tmp_path)
    proposed, new = play()
    assert [r for r in proposed if r["event"] != "prevoice"] == base
    assert len(proposed) > len(base) and base[0]["frame"] == 23
    for (kind, serial, a), (kind2, serial2, b) in zip(old, new, strict=True):
        assert (kind, serial) == (kind2, serial2)
        np.testing.assert_array_equal(a, b)


def test_gain_math_and_deployed_weights():
    path = Path("models/anticipate.npz")
    if not path.is_file():
        pytest.skip("optional predictor")
    h = GainHint(path)
    assert h.a.dtype == np.float32
    rng = np.random.default_rng(3321)
    for _ in range(50):
        x = rng.normal(0, 1200, 512).astype("<i2")
        h.reset()
        approved = h.push(x, 0.81, False, 0, 0.1, x, True)
        y = h.history.x.reshape(-1)
        score = np.tanh(y.astype("d") @ h.a + h.b) @ h.c + h.d
        assert approved == (score >= h.cut)


def test_trial_accounting_includes_missed_onsets_and_all_nonwords():
    from bench.anticipate import batch, evaluate

    z = {
        "x": np.zeros((18, SIZE), "f"),
        "group": np.arange(6),
        "split": np.zeros(6),
        "kind": np.array(["word", "word", "word", "ambient", "far", "word"]),
        "env": np.array(["dry"] * 6),
        "start": np.array([0, 600, 600, -1, -1, 0]),
        "first": np.array([2, 2, -1, -1, -1, 2]),
        "offset": np.arange(6) * 3,
        "length": np.full(6, 3),
    }
    b = batch(z, 0)
    scores = np.zeros(18, "f")
    scores[[0, 3, 7, 10]] = 1
    row = evaluate(scores, b, 0.5, True)
    assert row["base"] == 3 and row["misses"] == 1 and row["user"] == 4
    assert row["early"] == 1 and row["nuisance"] == 1
    assert row["advanced"] == 1 and row["wasted"] == 3 and row["saves"] == [2, 0, 1, 0]
