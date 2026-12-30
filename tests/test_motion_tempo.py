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


def test_no_forward_gets_maximum_penalty_even_for_zero_target():
    from bench import motion_tempo_audit as audit

    z = {"run": np.array([0, 0, 0, 1]), "forward": np.array([0, 0, 1, 2])}
    np.testing.assert_allclose(audit.loss(z, [0, 1, 0, 0.3]), [1, 1, 0, 0.2])


def test_closed_loop_keeps_failed_searches_and_checks_new_scenes():
    from bench import motion_tempo_audit as audit

    t = audit.t
    assert t.protocol() == json.loads(t.FROZEN.read_bytes())
    assert audit.protocol() == json.loads(audit.LOCK.read_bytes())
    old, control = audit.SEEDS
    assert max(old) + 479 < min(control)
    for attempt, (file, n_empty) in enumerate(((audit.REPLAY, 3), (audit.CONFIRM, 1))):
        r = json.loads(file.read_bytes())
        assert r["confirmation"] is bool(attempt)
        assert r["lock"] == t.pairs.sha(audit.LOCK)
        assert (r["count"], r["total_runs"], r["forward_recorded"]) == (
            479,
            3150,
            32016,
        )
        assert r["passed"] and all(r["gates"].values())
        assert r["paired_results"]["no_forward_in_every_profile"] == n_empty
        for method in r["methods"].values():
            assert method["n"] == 479
            assert method["failed"] >= method["without_forward"] >= n_empty
            assert method["proposed"] == method["run"] + method["modified"]
            assert method["clean"]
            w = method["without_weight"] / r["forward_recorded"]
            assert method["future_share_mae"] == pytest.approx(
                method["conditional_mae"] * (1 - w) + w, abs=1.1e-7
            )
        assert r["vs_fraction"]["last_state"][0] > 0
        assert r["vs_fraction"]["network"][0] < 0 < r["vs_fraction"]["network"][1]
        assert r["force_low"]["fraction"]["done"] < r["force_low"]["off"]["done"]
        assert not r["guards"]["hidden"]["tags"]
        assert all(r["guards"][k]["proper_stop"] for k in ("freeze", "black"))


def test_windows_lesson_prevents_stale_transfer_and_matches_portable():
    from pathlib import Path

    r = json.loads(Path("reports/motion-tempo-win32.json").read_bytes())
    native, portable = r["native"], r["portable"]
    assert portable["two_builds_match"]
    assert len([k for k in native["files"] if k.endswith(".png")]) == 19
    for key in ("tempo", "standard"):
        assert native[key]["trials"] == portable[key]["trials"]
    for build in native, portable:
        x = build["tempo"]
        assert x["focus_loss_cancelled"] and x["disabled_at_5hz"] and x["forgotten"]
        assert (
            x["target_map"] != x["support_map"]
            and x["sprint"] * 2 == x["walked"] == 160
        )
        personalized, reset = x["trials"]
        assert personalized["personalized"] and not reset["personalized"]
        assert personalized["modified"] > 0 == reset["modified"]
        assert abs(personalized["sprint"] / personalized["walked"] - 0.5) < 0.03
        assert reset["sprint"] / reset["walked"] > 0.9
        for attempt in x["trials"]:
            assert attempt["goals"] == 3 and attempt["joint"] > 0
            assert attempt["wrong"] == attempt["stale"] == 0
