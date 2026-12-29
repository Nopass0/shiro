"""Local utterance, split and cancellation tests for Russian questions."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from bench.voice_clock import BASE
from bench.voice_emphasis import active
from bench.voice_questions import CHECK as CASES
from bench.voice_questions import CONFIRM, split
from shira.mel import letters
from shira.mel_clusters import Clusters
from shira.mel_questions import (
    MODES,
    WEIGHTS,
    adjust,
    basis,
    cadence,
    contour,
    segments,
)


def _example(t):
    plain = t.replace("+", "")
    h = letters(t)[1]
    spans = np.full(len(plain), 6, dtype="i8")
    q = np.repeat(
        np.array([[0.0, 1.0, 1.0, 0.0]], dtype="f"), int(spans.sum()) // 2, axis=0
    )
    return plain, h, spans, q


def test_duplicates_removed_by_single_question_not_whole_utterance():
    rows = [
        ("ктоздесь", "train", "neutral"),
        ("ктоздесь", "valid", "curious"),
        ("да", "train", "neutral"),
    ]
    assert split(rows) == rows[1:]
    report = json.loads(
        Path("reports/voice_question_fit.json").read_text(encoding="utf8")
    )
    assert report["max_abs_weight_error"] == 0
    assert report["parameters"] == WEIGHTS.size == 112
    np.testing.assert_array_equal(np.array(report["weights"], dtype="f"), WEIGHTS)
    assert report["clauses_excluded"] > 0
    assert all(h["predicted_mae"][0] < h["constant_mae"][0] for h in report["heads"])
    assert (
        len(
            {
                t
                for groups in (CASES, CONFIRM)
                for lines in groups.values()
                for t in lines
            }
        )
        == 56
    )


def test_landmarks_stay_within_each_question_and_off_unvoiced_regions():
    text = "подожд+и. ты пр+авда в+идел? кт+о т+ам? вот он."
    plain, h, d, q = _example(text)
    parts = list(segments(plain, h, d, q))
    assert [(words, kind) for words, _, kind, _ in parts] == [
        ("ты правда видел", 2),
        ("кто там", 1),
    ]
    a, b = parts[0][1], parts[1][1]
    assert a[-1] < b[0] and a[0] > 0 and b[-1] < len(q) - 1
    assert np.allclose(parts[0][3][:, 1] - parts[0][3][:, 2], -36.0, atol=0.5)
    q[a, 1] = -1.0
    assert len(list(segments(plain, h, d, q))) == 1
    q[:, 1] = -1.0
    assert not list(segments(plain, h, d, q))


@pytest.mark.parametrize(
    "text,kind",
    (
        ("да?", 0),
        ("зач+ем это?", 1),
        ("пр+авда?", 2),
        ("откр+ыть ли дверцу?", 2),
        ("ну что, сыгр+аем?", 0),
    ),
)
def test_anchors_preserve_syllables_and_bounded_f0(text, kind):
    plain, h, d, q = _example(text)
    words, u, k, geo = next(segments(plain, h, d, q))
    assert words == plain[:-1] and k == kind
    assert basis(k, geo).shape == (len(u), 28)
    for m in MODES:
        q[u, 0] = np.linspace(-2.8, 2.8, len(u))
        q[u[:2], 1] = -1.0
        shift, db = contour(q[u], k, geo, m)
        assert np.all(np.abs(shift) <= 0.92)
        assert np.all(np.abs(db) <= 2.8)
        assert not shift[:2].any() and not db[:2].any()
        assert np.array_equal(cadence(plain, d, 1.09, m), d)


def test_inter_sentence_clock_respects_the_flow_limit():
    plain, h, d, q = _example("ты гот+ов? начнём.")
    j = plain.index("?")
    for m in MODES:
        y = cadence(plain, d, 1.09, m)
        assert np.flatnonzero(y != d).tolist() == [j]
        assert y[j] + y[j + 1] >= 16
        full = d.copy()
        full[-1] += 2048 - int(d.sum())
        np.testing.assert_array_equal(cadence(plain, full, 1.09, m), full)
    assert np.all(d == 6)

    class Fake:
        response = np.ones((36, 456), "f")

        def estimate(self, source):
            return q

    cond = np.zeros((1, len(q), 256), "f")
    prior = np.zeros((1, len(q), 200), "f")
    x, p = adjust("curious", plain, h, d, cond, prior, Fake())
    assert x.dtype == p.dtype == np.float32
    assert np.any(x) and np.any(p)
    assert not cond.any() and not prior.any()
    cut = int(d[:j].sum()) // 2
    assert not x[:, cut:].any() and not p[:, cut:].any()
    shifted, _ = adjust("neutral", plain, h, d, cond, prior, Fake())
    assert shifted is cond


@pytest.mark.skipif(
    not (BASE / "mel/flow.onnx").exists(), reason="needs local cl15 runtime"
)
def test_streaming_modes_cancel_and_explicit_stress():
    v = active(BASE, Path("models"))
    v.fast_cpu = False
    v.clusters = Clusters.load(Path("models/voice_clusters.npz"), v.identity)
    assert v.clusters is not None

    def render(t, enabled, mode="auto", **kw):
        v.questions = enabled
        return np.concatenate(
            list(v.stream(t, style="curious", mode=mode, seed=1209, **kw))
        )

    text = "Ты уверен, что это я?"
    different = render(text, True)
    assert not np.array_equal(different, render(text, False))
    for t, opts in (
        (text, {"expression": {"nuance": False}}),
        (text, {"mode": "elated"}),
        ("Ты уве́рен?", {}),
        ("Ты ув+ерен?", {}),
        ("Ты уверен.", {}),
    ):
        np.testing.assert_array_equal(render(t, True, **opts), render(t, False, **opts))
    v.questions = True
    stopped = []
    stream = v.stream(text, mode="playful", cancel=lambda: bool(stopped))
    assert len(next(stream))
    stopped.append(True)
    assert not list(stream)
    np.testing.assert_array_equal(different, render(text, True))
