"""Deterministic acoustic checks without microphone, corpus or sound device."""

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from bench.audio_lab import resolve
from bench.room import echoes, pcm
from shira.room import BLOCK, HISTORY, MAX_PATHS, Paths, fit


def record(n=50):
    rng = np.random.default_rng(58120)
    return np.round(np.clip(rng.normal(0, 5100, n * BLOCK), -28000, 28000)).astype(
        "<i2"
    )


def apply(front, mic, ref):
    blocks = []
    flags = []
    for a in range(0, len(mic), BLOCK):
        x, flag, _ = front.filter(mic[a : a + BLOCK], ref[a : a + BLOCK])
        assert x.shape == (BLOCK,) and x.dtype == np.dtype("<i2")
        assert len(front.delays) <= MAX_PATHS * 3
        blocks.append(x)
        flags.append(flag)
    return np.concatenate(blocks), flags


def test_blind_headphone_and_silence_pass_through_exactly():
    x = record()
    for ref in (np.zeros_like(x), record(53)[3 * BLOCK :]):
        # Independent noise, not a delayed copy of the far end.
        if ref.any():
            ref = ref[::-1]
        result, flags = apply(Paths(), x, ref)
        assert not any(flags)
        np.testing.assert_array_equal(result, x)
    with pytest.raises(ValueError):
        Paths().filter(x, np.zeros(22))


def test_fit_constant_and_collinear_reference():
    x = np.full(HISTORY, 2250, np.float32)
    error, taps, coef = fit(x, x[:BLOCK], [-1, 0, 1, 1, 2, HISTORY - BLOCK, HISTORY])
    assert taps.tolist() == [0, 1, 2, HISTORY - BLOCK]
    assert np.isfinite(coef).all()
    assert np.abs(error).max() < 5
    assert not np.any(fit(x * 0, x[:BLOCK], [0, 1])[2])


@pytest.mark.parametrize("kind", ["single", "room", "drift"])
def test_room_removes_echo_without_looking_ahead(kind):
    x = record()
    mic = np.clip(echoes(x, kind, 221, "dev"), -32768, 32767).astype("<i2")
    front = Paths()
    a, flags = apply(front, mic, x)
    late = 12 * BLOCK
    v = np.asarray(mic[late:], np.float64)
    z = np.asarray(a[late:], np.float64)
    assert z @ z < 0.05 * (v @ v)
    assert sum(flags[12:]) >= 34
    if kind == "single":
        assert front.reused > 20
    front.reset()
    assert len(front.weights) == front.lock == front.reused == 0
    assert not front.history.any()
    mid = 24 * BLOCK
    b, _ = apply(front, mic[:mid], x[:mid])
    np.testing.assert_array_equal(a[:mid], b)


def test_known_reflections_preserve_dominant_interruption():
    x = record(80)
    near = np.zeros(len(x))
    near[26 * BLOCK : 40 * BLOCK] = record(14) * 0.81
    src = echoes(x, "room", 81, "dev")
    mic = np.clip(src + near, -32768, 32767).astype("<i2")
    a, flags = apply(Paths(), mic, x)
    y = a[26 * BLOCK : 40 * BLOCK].astype("f")
    z = near[26 * BLOCK : 40 * BLOCK]
    assert not any(flags[26:40])
    assert np.corrcoef(y, z)[0, 1] > 0.95
    assert np.sum((y - z) ** 2) < 0.10 * np.sum(z**2)


def test_no_invalid_clip_names(tmp_path):
    items = json.loads(Path("data/audio_lab.json").read_bytes())
    assert len(items) == 16
    for record in items:
        with pytest.raises(ValueError):
            resolve({**record, "filename": "../a.wav"})
        with pytest.raises(ValueError):
            resolve({**record, "sha256": "not a digest"})
    src = tmp_path / "input.wav"
    with wave.open(str(src), "wb") as f:
        f.setparams((1, 2, 24000, 0, "NONE", ""))
        f.writeframes(np.asarray([1, 4, 7, -3, -6, -9], "<i2").tobytes())
    assert pcm(src).tolist() == [2, 6, -4, -8]
