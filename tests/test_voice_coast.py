"""Regression and guard tests of paired final-letter prediction."""

import json
from pathlib import Path

import numpy as np
import pytest

from bench import voice_coast as model
from bench import voice_coast_decode as decode
from bench.voice_coast_fit import TAIL, D, endings
from shira.mel import letters


@pytest.mark.parametrize(
    ("text", "word"),
    [
        ("вот мой рис+унок?", "рисунок"),
        ("почт+и гот+ово.", "готово"),
        ("вот +эта м+узыка.", "музыка"),
        ("ты мо+я семь+я.", None),
        ("твой п+ервый зв+он.", None),
        ("никогд+а дом+ой.", None),
        ("гд+е живёт ш+иро?", None),
        ("+эта дорога?", None),
        ("ув+ижу рис+унок,", None),
        ("рис+унок!", None),
    ],
)
def test_scope(text, word):
    hints = letters(text)[1]
    assert decode.tail(text.replace("+", ""), hints) == word


def test_extract_observed_clock_keeps_stress_positions_separate():
    text = "ещё одн+а ид+ея, пот+ом тишин+а у кал+итки."
    d = np.ones(len(text), "i8")
    d[text.index(",")] = 6
    d[text.index(" у ")] = 13
    assert list(endings(text, d)) == [(text.index(","), "ид+ея", ",", 7)]
    d[text.index(",") - 1] = 0
    assert list(endings(text, d)) == []


def sample():
    text = "здесь ост+алась м+узыка."
    ids, h = letters(text)
    x = np.random.default_rng(23).normal(size=(1, len(ids), D)).astype("f")
    prior = np.zeros(len(ids), "f")
    return (
        text,
        {
            "ids": ids[None, -TAIL:],
            "hints": h[None, -TAIL:],
            "student": x[:, -TAIL:],
            "target": x[:, -TAIL:] + 0.5,
            "teacher_d": prior[None, -TAIL:] + 0.15,
            "d": prior[None, -TAIL:],
            "observed": np.full((1, TAIL), 4),
            "active": np.ones((1, TAIL), "f"),
            "mark": np.array([","]),
        },
        x,
        prior,
    )


def params():
    _, rows, *_ = sample()
    features = model.design(rows)
    width = model.WIDTH
    ret = {}
    for k, (n, d) in {
        "input": (width, features.shape[-1]),
        "context": (width, 3 * width),
        "output": (D + 1, width),
    }.items():
        ret[k + ".weight"] = np.zeros((n, d), "f")
        ret[k + ".bias"] = np.zeros(n, "f")
    return ret


def test_same_training_and_application_design(monkeypatch):
    text, rows, x, d = sample()
    ref = model.design(rows)
    assert ref.dtype == np.float32 and ref.shape[:2] == (1, TAIL)
    assert np.isfinite(ref).all()
    goal = model.targets(rows)
    assert goal.shape == (1, TAIL, D + 1)
    np.testing.assert_allclose(goal[0, :, :D], 0.5, atol=3e-6)
    expected = 0.6 * 0.15 + 0.4 * (np.log1p(4 / 1.09) - 2)
    np.testing.assert_allclose(goal[0, :-1, -1], expected, atol=1e-6)
    observed = []

    def spy(params, x):
        observed.append(x.copy())
        return model.predict(params, x)

    monkeypatch.setattr(decode, "predict", spy)
    hidden, clock = decode.residual(params(), text, x, d, 6, 1.0)
    np.testing.assert_array_equal(ref, observed[0])
    np.testing.assert_array_equal(hidden, 0)
    np.testing.assert_allclose(clock, np.expm1(2) * 1.09, atol=3e-6)


def test_transfer_suffix_cannot_change_early_context():
    _text, _, x, d = sample()
    priors = np.full((7, D), 0.12, "f")
    clock = np.full(7, 6, "f")
    base = x.copy()
    config = decode.Blend(compensate=True)
    y, t = decode.plan(x, "музыка", (priors, clock), config)
    assert np.all(np.isfinite(y)) and y.shape == x.shape
    assert np.any(y != x)
    np.testing.assert_array_equal(x, base)
    np.testing.assert_array_equal(y[:, :-7], x[:, :-7])
    frames = np.full(len(d), 4, "i8")
    out = decode.timing(frames, 1.09, t, config)
    assert out[-1] == 11 and np.all(out >= frames)
    np.testing.assert_array_equal(frames, 4)
    np.testing.assert_array_equal(out[:-7], 4)
    with pytest.raises(ValueError):
        decode.timing(frames + 400, 1.09, t, config)


def test_malformed_or_mismatched_models_rejected(tmp_path: Path):
    path = tmp_path / "w.npz"
    report = tmp_path / "w.json"
    w = params()
    report.write_text(json.dumps({"weights": model.digest_params(w)}))
    np.savez(path, **w)
    assert sorted(decode.load(path, report)) == sorted(w)
    w["output.bias"][0] = 0.8
    np.savez(path, **w)
    with pytest.raises(ValueError):
        decode.load(path, report)
    del w["output.bias"]
    np.savez(path, **w)
    with pytest.raises(ValueError):
        decode.load(path, report)
