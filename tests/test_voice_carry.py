"""Counterfactual endings belong to the experiment, never to ordinary playback."""

import numpy as np
import pytest

from bench import voice_carry as experiment
from shira.mel import letters


@pytest.mark.parametrize(
    ("text", "count"),
    [
        ("ты любишь м+узыку?", 6),
        ("б+удет ид+ея.", 4),
        ("б+удет дорог+а.", 0),
        ("откр+ой отр+езок!", 0),
        ("м+узыку?", 0),
        ("зд+есь ш+иро.", 0),
        ("б+удет дорога.", 0),
        ("б+удет дор+ог+а.", 0),
        ("б+удет м+узыка,", 0),
    ],
)
def test_scope(text, count):
    hints = letters(text)[1]
    plain = text.replace("+", "")
    assert experiment.candidate(plain, hints) == count
    assert experiment.candidate(plain, hints[:-1]) == 0


@pytest.mark.parametrize("mode", ["carry", "soft"])
def test_keeps_length_prefix_and_only_uses_current_word(monkeypatch, mode):
    class Profile:
        def timing(self, hints, y, d):
            return d

    text = "б+удет ид+ея."
    ids, _ = letters(text)
    x = np.ones((1, len(ids), 2), "f")

    def context(trial, *rest):
        assert trial.startswith(text[:-1])
        n = len(letters(trial)[0])
        u = np.zeros((1, n, 2), "f")
        u[:, len(ids) :] = np.nan
        return u, np.zeros((1, n), "f")

    monkeypatch.setattr(experiment, "alternative", context)
    h, plan = experiment.plan(mode, text, None, None, x, Profile(), 1.09, 4)
    d = np.full(len(ids), 2)
    spans = experiment.timing(mode, plan, d, 1.09)
    np.testing.assert_array_equal(h[:, :-5], x[:, :-5])
    np.testing.assert_array_equal(x, 1.0)
    np.testing.assert_array_equal(spans[:-5], d[:-5])
    np.testing.assert_array_equal(d, 2)
    assert np.isfinite(h).all() and h.shape == x.shape
    assert spans.shape == d.shape and np.all(spans > 0)
    assert spans[-2] >= 6 and spans[-1] == (12 if mode == "carry" else 10)


def test_alternatives_only_measure_different_endings():
    assert experiment.alternatives("other", "стала жара") == []
    assert experiment.alternatives("liquid", "стала жара") == [
        "стала жар",
        "стала жа",
        "стала жаа",
    ]
    assert experiment.alternatives("liquid", "стало жарко") == [
        "стало жарк",
        "стало жар",
    ]
