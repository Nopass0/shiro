"""Pronunciation and immutability of short compound-number answers."""

from pathlib import Path

import numpy as np
import pytest

from bench.voice_clock import BASE
from bench.voice_emphasis import active
from bench.voice_numbers import PATTERN, audio_stats, prompts
from shira import mel_numbers as mn
from shira.mel_clusters import Clusters

MODELS = Path("models")


@pytest.mark.parametrize(
    "text",
    (
        "получ+ается семь.",
        "получ+ается пятьдес+ят семь.",
        "дв+адцать два!",
        "дв+адцать тр+и.",
        "дв+адцать чет+ыре.",
        "с+орок пять сл+ов.",
        "девян+осто одн+а.",
        "девян+осто одн+у.",
        "пят+идесяти пят+и.",
        "пятьдес+ят пять?",
        "пятьдес+ят пять,",
        "тр+идцать пять. тр+идцать пять.",
        "тр+идцать пять и шестьдес+ят пять.",
        "тр+идцать два и шестьдес+ят пять.",
        "пятьдес+ят пятьдес+ят.",
        "пятьдес+ят, пять.",
        "пятьдес+ят од+иннадцать.",
    ),
)
def test_nonmatching_units_and_punctuation_are_unchanged(text):
    assert mn.prepare(text) == (text, None)


@pytest.mark.parametrize(
    "ten",
    (
        "дв+адцать",
        "тр+идцать",
        "с+орок",
        "пятьдес+ят",
        "шестьдес+ят",
        "с+емьдесят",
        "в+осемьдесят",
        "девян+осто",
    ),
)
@pytest.mark.parametrize("tail", ("од+ин", "пять"))
@pytest.mark.parametrize("rate", (0.91, 1.09, 1.328))
def test_cap_on_closure_respects_text_onsets_and_clock(ten, tail, rate):
    original = f"пров+ерила, отв+ет {ten} {tail}."
    text, group = mn.prepare(original)
    assert text == original
    assert group is not None and not group.onset
    plain = text.replace("+", "")
    initial = np.full(len(plain), 16, dtype=np.int32)
    first, space, end, _ = group
    assert plain[first:space] == ten.replace("+", "")
    assert plain[space + 1 : end] == tail.replace("+", "")
    spans = mn.timing(plain, initial, rate, group)
    np.testing.assert_array_equal(initial, np.full_like(initial, 16))
    assert (
        np.all(spans > 0) and np.all(spans <= initial) and spans.dtype == initial.dtype
    )
    assert spans[space] <= 2.5 * rate / 1.09 + 0.5
    np.testing.assert_array_equal(spans[: first - 1], initial[: first - 1])
    np.testing.assert_array_equal(spans[space + 2 :], initial[space + 2 :])


def test_initial_stop_has_only_an_unspoken_lead_in():
    t, group = mn.prepare("пятьдес+ят пять.")
    assert group.onset and t == ", пятьдес+ят пять."
    plain = t.replace("+", "")
    d = np.full(len(plain), 12, "i4")
    y = mn.timing(plain, d, 1.09, group)
    assert list(y[:7]) == [0, 4, 5, 6, 5, 4, 4]
    assert y[group.space] == 1
    assert y[group.space + 1] == 6
    assert np.all(d == 12)


def test_prosody_uses_only_confident_voicing_and_stays_bounded():
    text, group = mn.prepare("отв+ет пятьдес+ят пять.")
    spans = np.full(len(text.replace("+", "")), 8, "i4")
    q = np.zeros((int(spans.sum()) // 2, 4), "f")
    q[:, 1] = -1
    assert mn.control(q, spans, group) is None
    q[:, 1:3] = 1
    q[:24, 0] = 1.5
    q[24:, 0] = -1.8
    q[24:, 2] = 0.4
    values = q.copy()
    shift, gain = mn.control(q, spans, group)
    assert shift.dtype == gain.dtype == np.float32
    assert np.all((shift >= -0.9) & (shift < 3.0))
    assert np.all((gain >= 0) & (gain <= 3.25))
    # The Gaussian rebound has an untruncated, inaudible tail.
    np.testing.assert_allclose(shift[:12], 0, atol=1e-8)
    assert np.all(gain[:12] == 0)
    assert shift.max() > 2.5 and gain.max() > 3.2
    np.testing.assert_array_equal(values, q)


def test_pause_measurement_counts_internal_closures_only():
    text = "пятьдесят пять."
    spans = [5 for _ in text]
    middle = 256 * sum(spans[: text.index(" ")])
    x = np.zeros(sum(spans) * 256, "f")
    x[1200:middle] = 0.3
    x[middle + 4800 : -750] = 0.3
    detail = audio_stats(x, text, spans)
    assert 190 <= detail["gap"] <= 210
    assert detail["pitch_delta"] is None
    assert len(prompts("transfer")) == len(prompts("isolated")) == 32
    assert len(prompts("grid")) == 72
    assert PATTERN.search(text)[2] == "пять"
    ident = "код девять пять."
    assert audio_stats(x, ident, [2] * len(ident))["gap"] is None


@pytest.mark.skipif(
    not (BASE / "mel/flow.onnx").is_file(), reason="needs local cl15 runtime"
)
def test_desktop_bypasses_explicit_stress_and_restores_stock_stream():
    v = active(BASE, MODELS)
    v.clusters = Clusters.load(MODELS / "voice_clusters.npz", v.identity)
    v.fast_cpu = False

    def audio(t, numbers, **kw):
        v.numbers = numbers
        return np.concatenate(list(v.stream(t, seed=3, **kw)))

    raw = audio("Получается 55.", False)
    changed = audio("Получается 55.", True)
    assert 0 < len(changed) < len(raw)
    np.testing.assert_array_equal(audio("Получается пятьдесят пять.", True), changed)
    np.testing.assert_array_equal(audio("Получается 55.", False), raw)
    for t, kwargs in [
        ("Получается пятьдес+ят пять.", {}),
        ("Получается пятьдеся́т пять.", {}),
        ("Получается 57.", {}),
        ("Сорок пять минут.", {}),
        ("Двадцать пять!", {"mode": "elated"}),
        ("Получается 55?", {}),
        ("Код 55.", {}),
    ]:
        np.testing.assert_array_equal(
            audio(t, True, **kwargs), audio(t, False, **kwargs)
        )
    v.clusters = None
    np.testing.assert_array_equal(
        audio("Получается 55.", True), audio("Получается 55.", False)
    )
