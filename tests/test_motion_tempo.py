"""Regression checks for paired sprint rate models and their non-neural controls."""

from __future__ import annotations

import json

import numpy as np
import pytest

from bench import motion_tempo as tempo
from bench import motion_tempo_eval as trial
from bench import motion_tempo_keys as data


def test_protocol_and_unfavourable_outcome_preserved():
    assert trial.frozen() == json.loads(trial.LOCK.read_bytes())
    r = json.loads(trial.HELD.read_bytes())
    assert r["lock"] == trial.pairs.sha(trial.LOCK)
    assert not r["passed"] and trial.rule(r["held"]) == r["gates"]
    assert not any(r["gates"].values())
    x = r["held"]
    assert (x["recordings"], x["pairs"], x["eligible"], x["scored"]) == (
        54,
        728,
        505,
        479,
    )
    assert x["forward"] == 32016 and x["sprint"] == 10268
    v = x["eligible_scores"]
    assert (
        v["fraction"]["share_mae"]
        < v["network"]["share_mae"]
        < v["last_state"]["share_mae"]
    )
    assert v["tuned"]["brier"] < v["network"]["brier"] < v["fraction"]["brier"]
    for subset, count in (("train", 130), ("dev", 40), ("test", 54)):
        assert len(data.rows(subset)) == count


def test_masks_and_complete_pair_shapes():
    k = np.zeros((2 * data.BLOCK + 27, 7), np.float32)
    k[:160, [0, 5]] = 1
    k[160:180] = 1
    k[180:340, 0] = 1
    k[340:500, 4] = 1
    chunks = data.blocks(data.pack(k))
    assert chunks.shape == (2, 2, 160)
    assert (chunks[0, 0] == 33).all() and (chunks[0, 1] == 1).all()
    assert (chunks[1, 0] == 16).all() and not chunks[1, 1].any()
    k[90, 6] = 0.5
    with pytest.raises(ValueError):
        data.pack(k)
    with pytest.raises(ValueError):
        data.blocks(np.zeros(339, np.uint8))


def test_known_fractions_and_final_state_controls():
    k = np.zeros((4, 160), np.uint8)
    k[1, 40:80] = 1
    k[1, 40:50] = 33
    k[2, :80] = 1
    k[2, 60:80] = 33
    k[3, -1] = 32
    p = tempo.forecast(k, 0.37, tempo.WEIGHTS.read_bytes(), 20, np.zeros(tempo.DIM + 1))
    np.testing.assert_allclose(p["fraction"], [0.37, 0.25, 0.25, 0.37])
    np.testing.assert_allclose(p["last_forward"], [0.37, 0, 1, 0.37])
    np.testing.assert_allclose(p["last_state"], [0, 0, 0, 1])
    np.testing.assert_allclose(p["smoothed"], [0.37, 17.4 / 60, 27.4 / 100, 0.37])
    fields = tempo.features(k)
    assert fields.shape == (4, 24)
    np.testing.assert_allclose(fields[1, :3], [0.25, 10 / 160, 0.25])
    assert np.all(np.isfinite(p["network"]))
    with pytest.raises(ValueError):
        tempo.features(k[:, :159])


def test_blob_is_bounded_and_rejects_bad_dimensions():
    blob = tempo.WEIGHTS.read_bytes()
    assert len(blob) == 1032
    with pytest.raises(ValueError):
        tempo.read(blob[1:])
    with pytest.raises(ValueError):
        tempo.read(blob[:4] + np.full(1, np.nan, dtype="<f4").tobytes() + blob[8:])
    x = np.random.default_rng(7331).integers(0, 128, size=(1000, 160), dtype="u1")
    q = tempo.predict(x, blob)
    assert np.all(np.isfinite(q)) and np.all((q >= 0) & (q <= 1))
    np.testing.assert_allclose(q[:10], tempo.predict(x[:10], blob), atol=2e-6)
