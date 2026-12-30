"""Unit checks for the rank-based pitch transport outside the client."""

import numpy as np

from bench import voice_turn_register as reg
from bench.voice_turn_register_fit import PROBES, samples, solve


def tracks():
    t = "подожди, посмотри! получилось?"
    d = np.full(len(t), 8, np.int32)
    n = int(d.sum()) // 2
    q = np.ones((n, 4), np.float32)
    q[:, 0] = np.linspace(-0.7, 0.8, n)
    z = q.copy()
    z[:, 0] = 1.13 * q[:, 0] - 0.35
    h = np.zeros((len(t), 12), np.float32)
    h[:, 1] = [c in "аоэеиыёуюя" for c in t]
    return 0, t, h, d, q, z, "joy"


def test_group_clock_is_disjoint_and_ordered():
    _, t, _, d, q, _, _ = tracks()
    segments = list(reg.chunks(t, d, q))
    assert [m for i, m, end, p in segments] == [",", "!", "?"]
    assert [end for i, m, end, p in segments] == [False, False, True]
    assert np.all(np.diff(np.concatenate([i for i, *_ in segments])) > 0)
    for *_, phase in segments:
        assert np.all(np.diff(phase) >= 0)
        assert phase.min() >= 0 and phase.max() <= 1


def test_ranking_solver_retains_no_recording_and_predicts_shift():
    a = tracks()
    rows = list(samples(a))
    assert len(rows) == 3
    assert all(r[3].shape == (len(PROBES), reg.DIM) for r in rows)
    model, n = solve([a] * 10)
    assert n == 30 and model.shape == (20,) and np.isfinite(model).all()
    assert all(np.mean(np.abs(x @ model - y)) < np.mean(np.abs(y)) for *_, x, y in rows)


def test_no_tone_or_gain_is_assigned_to_a_pause():
    _, t, h, d, q, _, style = tracks()
    q[10:28, 1] = -1
    model, _ = solve([tracks()] * 6)
    for mode in ("soft", "tone"):
        move, gain = reg.shift(t, h, d, q, style, model, mode)
        assert not move[10:28].any()
        assert not gain[10:28].any()
        assert np.isfinite(move).all() and np.isfinite(gain).all()
        assert np.max(np.abs(move)) < 3
        assert np.any(move)
        with_no_sound = np.zeros_like(q)
        with_no_sound[:, 1] = -1
        silent = reg.shift(t, h, d, with_no_sound, style, model, mode)
        assert not np.any(silent)
