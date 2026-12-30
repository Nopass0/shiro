"""Reduced-rank cl15 distillation. No remote model or converter required."""

import numpy as np
import pytest

from bench import voice_context as context
from bench import voice_context_fit as fit


def test_reduction_features_are_local_and_bounded():
    text = "звук в ок+ошке."
    word = "ок+ошке"
    n = len(text.replace("+", ""))
    start = n - 1 - 6 - 4
    x = np.arange(n * fit.WIDTH, dtype="f").reshape(1, n, fit.WIDTH)
    a = fit.inputs(text, word, x, start)
    assert a.shape == (10, 5 * fit.WIDTH + 24)
    assert a.dtype == np.float32
    np.testing.assert_array_equal(a[:, : fit.WIDTH], x[0, start:-1])
    np.testing.assert_array_equal(
        a[:, fit.WIDTH : 2 * fit.WIDTH], x[0, start + 1 :] * 0.6
    )
    np.testing.assert_array_equal(np.argmax(a[:, -24:-8], axis=1), np.arange(9, -1, -1))
    assert np.all(np.diff(fit.risk(word, x)) >= 0)


def test_reduction_uses_correct_mixture_and_denominator(monkeypatch):
    rng = np.random.default_rng(973)
    a = rng.normal(size=(100, 3))
    models = [rng.normal(size=(3, 4)) for _ in fit.SUFFIX]
    weights = fit.Q[-1]
    y = a @ sum(w * b for w, b in zip(weights, models, strict=True))
    h = np.column_stack([a] + [a @ b for b in models])
    monkeypatch.setattr(fit, "WIDTH", 4)
    m = fit.matrices(h.T @ h, weights)
    for predicted, truth in zip(m, (a.T @ a, a.T @ y, y.T @ y), strict=True):
        np.testing.assert_allclose(predicted, truth)
    assert fit.measure(m, np.zeros_like(models[0])) == 0.0
    assert fit.measure(m, np.linalg.lstsq(a, y, rcond=None)[0]) == 1.0


def test_rank_constraint_matches_full_ridge_at_full_dimension(monkeypatch):
    rng = np.random.default_rng(49)
    monkeypatch.setattr(fit, "WIDTH", 5)
    monkeypatch.setattr(fit, "RANKS", (1, 2, 5))
    pairs = {}
    for name in ("train", "valid", "direct"):
        x = rng.normal(size=(80, 6))
        y = np.column_stack(
            (x[:, 0] * 4, x[:, 1] * 3, x[:, 2] * 2, x[:, 3], x[:, 4] * 0.5)
        )
        h = np.column_stack((x, y, y, y))
        pairs[name] = (len(x), h.T @ h)
    result = fit.fit(pairs)
    for run in result.values():
        all_scores = run["scores"]
        for part in pairs:
            assert all_scores["1"][part] < all_scores["2"][part] < all_scores["5"][part]
            assert all_scores["5"][part] > 0.999


def test_frozen_development_examples_and_invalid_shapes(tmp_path):
    assert len(list(context.examples())) == len(set(context.DEVELOPMENT)) == 20
    with pytest.raises(ValueError, match="unexpected projection"):
        path = tmp_path / "bad.npz"
        np.savez(path, encoder=np.ones((3, 24)), decoder=np.ones((24, fit.WIDTH)))
        context.load(path, 24)


def test_projection_preserves_original_word_shape_and_punctuation():
    word = "за+явками"
    text = "со ст+арыми за+явками."
    n = len(text.replace("+", ""))
    x = np.zeros((1, n, fit.WIDTH), "f")
    left = np.ones((5 * fit.WIDTH + 24, 2), "f")
    right = np.ones((2, fit.WIDTH), "f")
    out = context.apply(text, word, None, None, x, (left, right))
    assert x.shape == out.shape
    assert x.sum() == 0
    assert np.all(out[:, -9:-1] > 0)
    assert not out[:, -1].any()
    assert not out[:, :-13].any()
    assert context.apply(text, word, None, None, x, "clock_only") is x
