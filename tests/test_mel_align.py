"""Offline tests for VITS -> stressed text -> 24 kHz mel grid.

Set SHIRO_BENCH_MEL=1 to repeat the single-CPU quality controls with the
local teacher example and 38 application clips. No speech is saved.
"""

from __future__ import annotations

import itertools
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from shira.mel_align import (
    Aligner,
    _as_wave,
    _durations,
    _kernel,
    _mas,
    _paths,
    _pause_prior,
    _quality,
    _spectrum,
    _tokens,
)
from shira.pronounce import ALPHABET, Pronouncer

CHECKPOINT = Path("data/raw/tts")
DEMO = Path("runs/f5-c/n12.wav")
DEMO_TEXT = (
    "Я, кажется, поняла, в чём дело. Видишь вот этот кусочек? "
    "Его надо чуть-чуть повернуть."
)


def _invariants(text, durations, total):
    assert durations.dtype == np.int16 and durations.shape == (len(text),)
    assert int(durations.sum()) == total
    assert durations.min() >= 0
    assert all(v >= 1 for k, v in zip(text, durations) if k in ALPHABET)
    assert all(v == 0 for k, v in zip(text, durations) if k == "+")


def test_stress_is_kept_without_expanding_plus_into_a_word():
    pre = Pronouncer(None)
    text = pre.stress("Я Широ!")
    normalized, tokens = _tokens(text)
    assert text == normalized == "я ш+иро!"
    np.testing.assert_array_equal(tokens, pre.encode("Я Широ!"))
    assert np.all(tokens[::2] == 0)
    assert tokens[1 + 2 * text.index("+")] == 40
    assert len(_tokens("чуть-чуть…")[0]) == len("чуть-чуть…")


@pytest.mark.parametrize("text", ["", " .!? ", "hello", "два 5", "ой API", "я🌳"])
def test_unprepared_or_unsupported_text_rejected(text):
    with pytest.raises(ValueError):
        _tokens(text)


@pytest.mark.parametrize("size", [1, 2, 255, 381, 382, 383, 384, 385, 800, 1919, 2400])
def test_resampler_and_short_spectra_are_finite(size):
    x = torch.ones(1, size)
    spec, n = _spectrum(x, np.array([size]), _kernel(), torch.hann_window(1024))
    assert spec.shape == (1, 513, max(1, ((2 * size + 2) // 3) // 256))
    assert n.tolist() == [spec.size(-1)]
    assert torch.isfinite(spec).all()


def test_true_clip_boundaries_and_resampling_match_reference():
    signal = pytest.importorskip("scipy.signal")
    rng = np.random.default_rng(14)
    clips = [rng.standard_normal(n).astype("f4") for n in (2399, 7777, 9600)]
    wave = torch.nn.utils.rnn.pad_sequence(
        [torch.from_numpy(x) for x in clips], batch_first=True
    )
    lengths = np.array([len(x) for x in clips])
    hann = torch.hann_window(1024)
    got, counts = _spectrum(wave, lengths, _kernel(), hann)
    for i, samples in enumerate(clips):
        x = torch.from_numpy(signal.resample_poly(samples, 2, 3))
        y = torch.nn.functional.pad(x[None], (384, 384), mode="reflect")
        expected = (
            torch.stft(y, 1024, 256, window=hann, center=False, return_complex=True)
            .abs()
            .clamp_min(1e-5)
        )
        assert counts[i] == expected.shape[-1]
        torch.testing.assert_close(
            got[i, :, : counts[i]], expected[0], rtol=2e-5, atol=1e-5
        )


def test_mas_batched_paths_are_optimal_with_uneven_and_padded_inputs():
    rng = np.random.default_rng(84)
    sizes = [(n, k) for n in range(1, 9) for k in range(1, n + 1)]
    lengths, tokens = np.asarray(sizes).T
    cost = np.full((8, len(sizes), 8), -1e9, np.float32)
    for i, (n, k) in enumerate(sizes):
        cost[:n, i, :k] = rng.standard_normal((n, k))
    got = _mas(cost, lengths, tokens)
    for i, (n, k) in enumerate(sizes):
        space = []
        for cuts in itertools.combinations(range(1, n), k - 1):
            candidate = np.searchsorted(cuts, np.arange(n), side="right")
            value = cost[np.arange(n), i, candidate].sum()
            space.append((value, candidate))
        np.testing.assert_array_equal(
            got[:n, i], min(space, key=lambda item: item[0])[1]
        )
    with pytest.raises(ValueError):
        _mas(cost, np.array([1]), np.array([2]))


def test_duration_rounding_preserves_every_letter_and_total():
    rng = np.random.default_rng(204)
    text = "я, ш+иро! ёж, чуть чуть."
    required = sum(c in ALPHABET for c in text)
    for total in [required, required + 1, 99, 197, 198, 899, 32767]:
        for _ in range(12):
            counts = rng.integers(0, 20, 2 * len(text) + 1)
            level = rng.uniform(-60, 0, counts.sum())
            _invariants(text, _durations(text, counts, total, level), total)
    with pytest.raises(ValueError, match="few"):
        _durations(text, counts, required - 1)
    with pytest.raises(ValueError, match="int16"):
        _durations("а", np.array([1, 2, 1]), 32768)


def test_silence_and_contrastive_quality():
    text = "да. нет."
    flat = np.zeros((80, 2 * len(text) + 1), np.float32)
    level = np.full(80, -5, np.float32)
    level[10:13] = -60
    level[33:52] = -60
    _pause_prior(flat, level, text)
    assert flat[11, 1] == 0
    assert flat[41, 1] > flat[41, 5]
    assert flat[57, 1] < flat[57, 5]
    cost = np.full((8, 4), 10.0)
    path = np.repeat(np.arange(4), 2)
    cost[np.arange(8), path] = 0.0
    assert _quality(cost, path, path) > 0.98
    assert _quality(cost[::-1], path, path) < 0.1


def test_short_lattice_fallback_is_conservative():
    texts = ["+ум.", "+ум.", "+ум.", "+ум."]
    lengths = np.array([12, 5, 2, 1])
    tokens = np.array([9] * 4)
    levels = np.zeros((4, 12))
    cost = np.random.default_rng(11).normal(size=(12, 4, 9)).astype("f4")
    saved = cost.copy()
    result = list(_paths(cost, lengths, tokens, texts, levels))
    np.testing.assert_array_equal(cost, saved)
    for i, (counts, quality) in enumerate(result):
        _invariants(texts[i], _durations(texts[i], counts, 6), 6)
        assert 0 <= quality <= 1
    assert result[-1][1] == 0
    assert result[-2][1] < 0.25
    assert tokens.tolist() == [9] * 4


@pytest.mark.parametrize(
    "x", [np.zeros((2, 240)), np.array([], dtype="f4"), np.ones(80, dtype="i2")]
)
def test_invalid_audio_rejected(x):
    with pytest.raises(ValueError, match="mono"):
        _as_wave(x)


def test_bad_batch_and_empty_input_do_not_reuse_scores():
    # No weights are needed to test the input contract.
    a = object.__new__(Aligner)
    a.scores = [0.9]
    assert a.align_batch([], [], []) == []
    assert a.scores == []
    with pytest.raises(ValueError):
        a.align_batch(["да."], [], [])
    with pytest.raises(ValueError, match="few"):
        a.align_batch(["нет."], [np.zeros(1200, dtype="f4")], [2])
    assert a.scores == []


@pytest.fixture(scope="module")
def aligner():
    if not (CHECKPOINT / "model.safetensors").exists():
        pytest.skip("requires local frozen Russian VITS")
    pytest.importorskip("transformers")
    return Aligner(CHECKPOINT, device="cpu")


def _read(name):
    sf = pytest.importorskip("soundfile")
    if name == "n12":
        text, path = DEMO_TEXT, DEMO
    else:
        base = Path("assets/voice")
        text = json.loads((base / "lines.json").read_text(encoding="utf-8"))[name]
        path = base / (name + ".wav")
    if not path.is_file():
        pytest.skip("optional local audio sample unavailable")
    x, sr = sf.read(path, dtype="float32")
    assert sr == 24000 and x.ndim == 1
    return Pronouncer(Path(".local/models/accent.bin")).stress(text), x, len(x) // 256


def test_real_mixed_tensor_and_numpy_batch_has_no_padding_leakage(aligner):
    s, x, n = _read("hello")
    t, y, m = _read("confirm")
    a = aligner.align_batch([s, t], [x, torch.from_numpy(y)[None]], [n, m])
    scores = aligner.scores.copy()
    for i, (text, samples, total) in enumerate([(s, x, n), (t, y, m)]):
        _invariants(text, a[i], total)
        b = aligner.align_batch([text], [samples], [total])
        assert np.max(np.abs(np.cumsum(a[i]) - np.cumsum(b[0]))) <= 1
        assert aligner.scores[0] == pytest.approx(scores[i], abs=0.002)
    assert min(scores) > 0.70
    aligner.align_batch([s, s], [x[::-1], np.zeros_like(x)], [n, n])
    assert aligner.scores[0] < scores[0]
    assert aligner.scores[1] == 0
    bad = x.copy()
    bad[-1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        aligner.align_batch([s], [bad], [n])
    assert aligner.scores == []


def test_teacher_n12_sentence_boundaries_and_well_formed_output(aligner):
    text, x, total = _read("n12")
    dur = aligner.align_batch([text], [x], [total])[0]
    _invariants(text, dur, total)
    assert aligner.scores[0] > 0.6
    if len(x) == 154624:
        # Pauses from independent 10 ms RMS measurements in the original
        # example. A new teacher render may have different timing.
        first = text.index(".")
        second = text.index("?")
        observed = np.cumsum(dur) * 256 / 24000
        assert observed[first - 1] == pytest.approx(2.06, abs=0.12)
        assert observed[first + 1] == pytest.approx(3.11, abs=0.12)
        assert observed[second - 1] == pytest.approx(4.24, abs=0.12)
        assert observed[second + 1] == pytest.approx(4.70, abs=0.12)


@pytest.mark.skipif(
    os.environ.get("SHIRO_BENCH_MEL") != "1", reason="optional CPU controls"
)
def test_profile_assets_and_mismatched_controls(aligner):
    names = [
        "n12",
        *json.loads(Path("assets/voice/lines.json").read_text(encoding="utf-8")),
    ]
    data = sorted(map(_read, names), key=lambda x: len(x[1]))
    seconds = sum(len(x) for _, x, _ in data) / 24000
    rng = np.random.default_rng(1412)
    scores = {}
    for kind in ("paired", "swapped", "reversed", "noise"):
        out = []
        tic = time.perf_counter()
        for start in range(0, len(data), 8):
            batch = data[start : start + 8]
            if kind == "swapped":
                batch = [
                    (batch[(i + 1) % len(batch)][0], x, n)
                    for i, (_, x, n) in enumerate(batch)
                ]
            if kind == "reversed":
                batch = [(s, x[::-1], n) for s, x, n in batch]
            if kind == "noise":
                batch = [
                    (s, rng.standard_normal(len(x), dtype="float32") * 0.05, n)
                    for s, x, n in batch
                ]
            result = aligner.align_batch(*zip(*batch, strict=True))
            for (s, _, n), d in zip(batch, result, strict=True):
                _invariants(s, d, n)
            out.extend(aligner.scores)
        scores[kind] = np.array(out)
        print(
            kind,
            len(data),
            round(seconds, 2),
            round(time.perf_counter() - tic, 3),
            round(float(np.median(out)), 4),
        )
    for name, v in scores.items():
        if name == "paired":
            continue
        auc = float(np.mean(scores["paired"][None, :] > v[:, None]))
        print(name, "paired score wins", round(auc, 4))
        assert auc > 0.9
    for threshold in (0.64, 0.68, 0.72, 0.80):
        print(threshold, {k: int((v >= threshold).sum()) for k, v in scores.items()})
