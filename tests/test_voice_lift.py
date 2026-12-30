"""Check the independent acoustic readout and counterfactual arms."""

import json
from pathlib import Path

import numpy as np

from bench.voice_lift import measurements, move, trial
from shira.mel import letters
from shira.mel_questions import segments


def test_waveform_reports_local_rise_and_fall_on_an_independent_clock():
    rows = [[51, 0, 48, 0]]
    samples = np.arange(100 * 256) / 24000
    for sign in (-1, 1):
        # Continuous chirp and fixed-level silence isolate the analyser.
        contour = 240 * np.power(2, sign * np.clip((samples - 0.42) / 0.08, 0, 1) / 4)
        y = np.sin(2 * np.pi / 24000 * np.cumsum(contour))
        heard = measurements((y * 20000).astype("<i2"), rows)
        assert abs(heard["rise_st"] - 3 * sign) < 0.25
        assert heard["upward"] == float(sign > 0)
        assert not measurements(y * 0, rows)
        assert not measurements(y, [])


def test_projection_and_clock_are_local_to_the_question():
    marked = "пор+а. пров+ерим вопро+с? пот+ом."
    plain = marked.replace("+", "")
    _, h = letters(marked)
    spans = np.full(len(plain), 6)
    n = int(spans.sum() // 2)
    q = np.zeros((n, 4), "f")
    q[:, 1:3] = 1
    _, u, k, g = next(segments(plain, h, spans, q))
    w = np.zeros((64, 2), "f")
    shift, gain = move(q, u, k, g, plain, h, spans, "focus", "playful", w)
    assert abs(shift).max() <= 3.4 and gain.max() <= 2.6
    assert shift.max() > 0 and gain.max() > 0
    assert abs(shift[0]) < 1e-6

    class Fake:
        response = np.random.default_rng(2).normal(0, 0.1, (36, 456)).astype("f")

        def estimate(self, source):
            return q.copy()

    c = np.zeros((1, n, 256), "f")
    p = np.zeros((1, n, 200), "f")
    clocks = []
    baseline = trial("playful", plain, h, spans, c, p, Fake(), "plain", w, clocks)
    for variant in ("readout", "focus", "strong"):
        found = []
        result = trial("playful", plain, h, spans, c, p, Fake(), variant, w, found)
        assert clocks == found and len(found) == 1
        mask = np.ones(n, bool)
        mask[u] = False
        for a, b in zip(baseline, result, strict=True):
            np.testing.assert_array_equal(a[0, mask], b[0, mask])
            assert np.isfinite(b).all()
            assert (a[0, u] != b[0, u]).any() == (variant != "readout")
    assert not np.any(c) and not np.any(p)


def test_lift_report_pairs_and_validation_are_identifiable():
    base = Path("reports")

    def data(name):
        return json.loads((base / f"voice_lift{name}.json").read_text(encoding="utf-8"))

    first = data("_fit")
    clean = data("_strict")
    live = data("")
    assert first["matrices"]["biased"] == live["weights"]
    assert first["source"] == clean["source"] == live["source"]
    assert first["readout_tracks"] == clean["readout_tracks"]
    assert first["clause_overlap"]["overlap"] > 0
    assert clean["clause_overlap"]["excluded"]
    assert (
        first["splits"]["valid"]["all"]["phrases"]
        == clean["splits"]["valid"]["all"]["phrases"]
    )
    assert (
        first["splits"]["train"]["all"]["phrases"]
        > clean["splits"]["train"]["all"]["phrases"]
    )
    assert live["focus"]["all"]["upward"]["paired"] <= 96
    assert live["negative_controls_preserved"]
