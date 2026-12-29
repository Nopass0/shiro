"""Synthetic controls for the independent log-mel investigation."""

from __future__ import annotations

import numpy as np
import pytest

from bench.voice_harmonics import Harmonics, MelBank


def harmonic(pitch, count=9):
    bank = MelBank()
    freq = bank.center
    density = 2.4 + np.cos(2 * np.pi * freq / pitch) - 2.6 * (freq / 1110) ** 0.8
    return np.tile((density + np.log(bank.width)).astype("f4"), (count, 1))


@pytest.mark.parametrize("f0", [160, 210, 260, 310, 392])
def test_known_tone_and_constant_energy(f0):
    engine = Harmonics()
    x = harmonic(f0)
    old = x.copy()
    y = engine.apply(x)
    np.testing.assert_array_equal(x, old)
    assert y.dtype == np.float32 and y.shape == x.shape
    assert not np.array_equal(x, y)
    np.testing.assert_allclose(engine.prepare(x)[5], f0, atol=2)
    p = engine.bank.power(x).sum(1)
    np.testing.assert_allclose(engine.bank.power(y).sum(1) / p, 1, rtol=0.003)
    np.testing.assert_array_equal(engine.apply(x, amount=0, treble=0), x)


def test_does_not_fill_quiet_pauses_or_amplify_fricatives():
    engine = Harmonics()
    quiet = harmonic(256) - 8
    high = harmonic(210)
    high[:, engine.bank.hf] = 3.25
    x = np.vstack([quiet, high, quiet])
    np.testing.assert_array_equal(engine.apply(x), x)
    hold = np.repeat(np.log(engine.bank.width)[None], 9, 0)
    np.testing.assert_array_equal(engine.apply(hold), hold)


def test_time_blocks_retain_neighbor_frames_and_cause_no_seams():
    engine = Harmonics()
    x = harmonic(232, 71)
    x[8:13] -= 7
    x[43:45] = np.float32(-3.0)
    x += np.random.default_rng(83).normal(size=x.shape).astype("f4") * 0.15
    full = engine.apply(x)
    parts = []
    for i in range(0, len(x), 7):
        lo = max(i - 1, 0)
        block = engine.apply(x[lo : i + 8])
        parts.append(block[i - lo : i - lo + 7])
    np.testing.assert_allclose(full, np.vstack(parts), rtol=0, atol=2e-6)


@pytest.mark.parametrize(
    "value",
    [
        np.zeros(100),
        np.zeros((0, 100)),
        np.zeros((2, 80)),
        np.full((10, 100), np.nan),
        np.full((5, 100), 50),
    ],
)
def test_reject_invalid_mel(value):
    with pytest.raises(ValueError):
        Harmonics().apply(value)


def test_paired_punctuation_and_alignment_boundaries():
    import re

    from bench.voice_breath import PROMPTS, differences, masks, seed

    for i in range(0, len(PROMPTS), 2):
        words = lambda t: re.findall("[а-яё]+", t.lower())
        assert words(PROMPTS[i]) == words(PROMPTS[i + 1])
        assert seed(i) == seed(i + 1)
    v, h, b, p = masks("а, са!", np.array([9, 8, 2, 4, 10, 4]), 37)
    assert v.sum() == 11 and h.sum() == 4 and b[p[0]]
    assert len(p) == 1 and not b[-1]
    assert differences([{"index": 0, "v": None}], [{"index": 0, "v": 5}], ["v"])[
        "v"
    ] == [None, 0, 0, 0]
    with pytest.raises(ValueError):
        differences([{"index": 0, "v": 1}], [{"index": 1, "v": 5}], ["v"])


def test_pause_detail_needs_existing_low_level_texture_and_spoken_flanks():
    from bench.voice_harmonics import preserve_air

    engine = Harmonics()
    speech = harmonic(245, 30)
    p = engine.bank.power(speech)[0].sum()
    noise = 0.5 * np.log(engine.bank.width * p * 10 ** (-4.4) / 100)
    gap = np.tile(noise, (25, 1)).astype("f4")
    x = np.vstack([speech, gap, speech])
    y, g = preserve_air(x, engine)
    assert np.all(g[:32] == 0) and np.all(g[-32:] == 0)
    assert np.count_nonzero(g) >= 3 and 0 < g.max() <= 6
    np.testing.assert_allclose(np.ptp(y - x, axis=1), 0, atol=1e-6)
    for other in [
        np.vstack([gap, speech]),
        np.vstack([speech, gap]),
        np.vstack([speech, gap - 5, speech]),
        np.vstack([speech, gap[:8], speech]),
    ]:
        out, adj = preserve_air(other, engine)
        assert not adj.any()
        np.testing.assert_array_equal(out, other)


def test_selective_correction_leaves_clean_treble_unchanged():
    h = Harmonics()
    x = harmonic(250)
    np.testing.assert_array_equal(h.apply(x, selective=True), x)


def test_pause_measurement_tracks_existing_pcm_and_has_no_reference_effect():
    from bench.voice_breath import Clip, pause_levels

    engine = Harmonics()
    speech = harmonic(221, 40)
    p = engine.bank.power(speech)[0].sum()
    noise = 0.5 * np.log(engine.bank.width * p * 10 ** (-4.4) / 100)
    mel = np.vstack([speech, np.tile(noise, (25, 1)), speech]).astype("f4")

    class Project:
        @staticmethod
        def render(x):
            levels = np.sqrt(engine.bank.power(x).sum(1))
            # Same frame centering and (T-1) * 256 length as Vocos.
            return np.repeat(levels, 256)[128:-128]

    pcm = Project.render(mel)
    rows = pause_levels(Clip("neutral", 0, "", mel, pcm), Project, engine)
    assert len(rows) == 1 and rows[0]["raised_frames"] > 0
    assert 0 < rows[0]["affected_pcm_change_db"] <= 6
    assert rows[0]["affected_pcm_before_db"] == pytest.approx(-44, abs=0.1)
    first = pause_levels(Clip("sound", 0, "", mel, pcm), Project, engine)[0]
    assert first["existing_frames"] == rows[0]["existing_frames"]
    assert not first["raised_frames"] and first["affected_pcm_after_db"] is None


def test_alternating_pair_error_can_be_removed_with_global_offsets():
    from bench.voice_parity import estimate, remove

    t = np.arange(89, dtype=np.float32)[:, None]
    target = np.broadcast_to(0.01 * t - 4, (len(t), 100)).copy()
    bias = np.linspace(-0.1, 0.1, 100, dtype=np.float32)
    x = target + (1 - 2 * (t % 2)) * bias
    seen = estimate(x, np.ones(len(x), dtype=bool))
    np.testing.assert_allclose(seen, bias, rtol=0, atol=3e-7)
    after = remove(x, seen)
    np.testing.assert_allclose(after, target, rtol=0, atol=6e-7)
    chunks = [remove(x[i : i + 7], seen, offset=i) for i in range(0, len(x), 7)]
    np.testing.assert_array_equal(np.vstack(chunks), after)
    wrong = estimate(remove(x, seen, scale=-1), np.ones(len(x), dtype=bool))
    np.testing.assert_allclose(wrong, 2 * bias, rtol=0, atol=6e-7)


def test_acoustic_am_probe_checks_46hz_against_adjacent_modulation_rates():
    from bench.voice_parity import coherent

    t = np.arange(256 * 180) / 24000
    carrier = np.sin(2 * np.pi * 937.5 * t)
    mask = np.ones(180, bool)
    for rate, expected in [(23.4375, 0), (46.875, 1), (70.3125, 2)]:
        modulated = carrier * (1 + 0.18 * np.sin(2 * np.pi * rate * t))
        bands = coherent(modulated, mask)
        strength = np.hypot(bands[:, 3], bands[:, 10])
        assert np.argmax(strength) == expected and strength[expected] > 0.4


def test_existing_pcm_pause_detail_uses_only_a_quiet_nonstationary_patch():
    from scipy import signal

    from bench.voice_pause import contour

    rng = np.random.default_rng(7)
    n = 240 * 40
    speech = np.sin(2 * np.pi * 220 * np.arange(n) / 24000).astype("f4") * 0.2
    gap = np.zeros(n, "f4")
    z = signal.sosfilt(
        signal.butter(4, 3200, fs=24000, output="sos"), rng.normal(size=n // 3)
    )
    gap[3000 : 3000 + len(z)] = z * (0.2 / np.sqrt(2) * 10 ** (-49 / 20) / np.std(z))
    x = np.r_[speech, gap, speech]
    y, rows, changed = contour(x)
    assert len(rows) == 1 and rows[0]["changed_ms"] >= 50
    assert 4.0 < rows[0]["delta_db"] <= 6
    assert rows[0]["max_db"] < -38
    assert not changed[: n + 720].any() and not changed[-n - 720 :].any()
    np.testing.assert_array_equal(x[~changed], y[~changed])
    np.testing.assert_array_equal(x, contour(x, limit_db=0)[0])
    for other in (
        gap * 0,
        gap * 5,
        gap * 0.03,
        rng.normal(size=n) * 0.0007,
        speech * 0.003,
    ):
        a = np.r_[speech, other, speech].astype("f4")
        b, _, mask = contour(a)
        assert not mask.any()
        np.testing.assert_array_equal(b, a)
    with pytest.raises(ValueError):
        contour(np.array([1, np.nan], np.float32))
    with pytest.raises(ValueError):
        contour(x, limit_db=7)
