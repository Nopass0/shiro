"""Frequency and pause probes using public numerical fixtures."""

from types import SimpleNamespace

import numpy as np
import pytest

from bench.voice_actor_eval import adaptive, revised, steady, vary_rests
from bench.voice_phrase_metrics import average, board, portions
from shira import mel_stream as ms
from shira.mel import letters
from shira.mel_links import F
from shira.mel_turn import Rest


def oscillator(rate=24000, frequency=210.0, seconds=0.75):
    x = 2.0 * np.pi * frequency * np.arange(int(rate * seconds)) / rate
    return (0.19 * np.sin(x) + 0.06 * np.sin(2.0 * x)).astype("f")


def test_pitch_bias_and_voiced_halves_on_independent_tone():
    lower = oscillator(frequency=175.0)
    upper = oscillator(frequency=274.0)
    z = np.zeros(11760, dtype="f")
    stats = portions(np.concatenate((lower, z, upper)))
    assert abs(stats["first"] - 175.0) < 1.2 and abs(stats["last"] - 274.0) < 1.2
    assert abs(stats["start"] - 175.0) < 1.2 and abs(stats["end"] - 274.0) < 1.2
    assert abs(stats["edge"] - 12 * np.log2(274.0 / 175.0)) < 0.13
    assert portions(z) == {}
    assert portions(z[:64]) == {}


def test_count_silence_only_in_real_audio_and_keep_edge_sign():
    a = oscillator(16000, 195.0, 0.52)
    b = oscillator(16000, 229.0, 0.52)
    x = np.concatenate((a, np.zeros(4800, "f"), b))
    clock = np.array([0, 250, 520, 750, 820, 1080, 1340], "f")
    score = board("да! да", clock, x)
    assert score["period_gap"] == [300.0]
    assert score["period_reset"][0] > 2
    assert board("да! да", clock, np.zeros_like(x)) == {}
    with pytest.raises(ValueError):
        board("да! да", clock[:-1], x)
    with pytest.raises(ValueError):
        board("да! да", clock[::-1], x)
    with pytest.raises(ValueError):
        average({"A": [{"key": "quiet"}]}, {"A": [{}]})
    m = average(
        {"A": [{"key": "one", "edge": -4.0}, {"key": "two", "edge": -2.0}]},
        {"A": [score, {}]},
    )["A"]
    assert m["voiced_utterances"] == 2
    assert m["phrase"]["edge"] == -3.0
    assert m["timing_count_mean"]["period_gap"] == [1, 300.0]


def test_adaptive_rest_never_drops_real_speech():
    spans = np.array([7, 8, 9, 3, 7, 9], dtype="i4")
    r = Rest(18, 23)
    assert vary_rests("ах! да", spans, (r,), "joy") == (Rest(18, 10),)
    assert vary_rests("ах, да", spans, (r,), "joy") == (r,)
    assert vary_rests("ах! да", spans, (Rest(18, 3),), "joy") == (Rest(18, 3),)
    assert vary_rests("ах! да", spans, (r,), "calm") == (Rest(18, 10),)
    assert vary_rests("ах. да", spans, (r,), "calm") == (Rest(18, 15),)
    np.testing.assert_array_equal(spans, [7, 8, 9, 3, 7, 9])


def test_speech_correction_has_a_gate_and_bounded_action():
    text = "сегодня, поиграем?"
    h = letters(text)[1]
    spans = np.full(len(text), 8, dtype="i4")
    q = np.zeros((int(spans.sum()) // 2, 4), "f")
    q[:, 0] = np.linspace(6.0, -6.0, len(q)) / F
    q[:, 1:] = -1.0
    a, b = steady(text, h, spans, q, "curious", 1.56)
    assert not a.any() and not b.any()
    q[:, 1:] = 1.0
    before = q.copy()
    move, level = steady(text, h, spans, q, "curious", 1.56)
    np.testing.assert_array_equal(q, before)
    assert move[:10].mean() < -0.3 and move[-10:].mean() > 0.3
    assert abs(move).max() <= 2.55 and abs(level).max() < 3
    assert adaptive(text, "sad") == 0.0 and adaptive("да!", "joy") == 0.0


def test_revised_guard_restores_hooks_on_exception():
    def standin(*a, **kw):
        raise RuntimeError("cancelled during render")

    raw = SimpleNamespace(
        _condition=standin,
        enc=SimpleNamespace(run=standin),
        prior=SimpleNamespace(run=standin),
    )
    v = SimpleNamespace(synth=raw)
    let, clock = ms.letters, ms.stretch
    with (
        pytest.raises(RuntimeError, match="cancelled"),
        revised(v, None, "проверка", "calm", 0.85, 0.0, True),
    ):
        assert ms.letters is not let and ms.stretch is not clock
        v.synth._condition("проверка", "calm", lambda: False)
    assert ms.letters is let and ms.stretch is clock
    assert v.synth.enc.run is standin and v.synth.prior.run is standin
    assert v.synth._condition is standin


def test_aligned_register_uses_actual_wave_not_quiet_padding():
    from bench.voice_register_probe import inspect, signature, track

    padding = np.zeros(9600, dtype="f")
    baseline = np.r_[padding, oscillator(frequency=245.0), padding]
    lifted = np.r_[padding, oscillator(frequency=245.0 * 2 ** (2 / 12)), padding]
    n = int(np.ceil(len(lifted) / 512))
    first, second = [track(x, n) for x in (baseline, lifted)]
    assert first.shape == (n, 3) and second.shape == (n, 3)
    assert first[:6, 1].max() < 0.01
    assert first[n // 2, 1] > 0.99
    q = np.column_stack((np.full(n, 2 / F), np.ones((n, 3)))).astype("f")
    values = inspect(first, second, q)
    assert values["clock_to_reference"]["mae"] == pytest.approx(2.0, abs=0.03)
    assert values["control_to_clock"]["mae"] < 0.04
    assert abs(values["reference"]["slope"]) < 0.02
    assert inspect(first, second, np.full_like(q, -1.0)) == {}
    with pytest.raises(ValueError):
        inspect(first, second[1:], q)
    with pytest.raises(ValueError):
        track(np.zeros(100, dtype="f"), 2)
    signed = signature(np.linspace(3.0, -3.0, 40), np.ones(40))
    assert signed["slope"] < -3.0 and abs(signed["level"]) < 0.01
