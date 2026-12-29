"""Analytical controls for the 24 kHz speech diagnostics, without a teacher."""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")
pytest.importorskip("scipy")
from bench import voice_quality as q

SR = q.SR


def harmonic(f=230.0, duration=1.5, sr=SR):
    t = np.arange(round(duration * sr)) / sr
    coordinates = 2 * np.pi * f * t
    return np.asarray(
        0.2 * np.sin(coordinates)
        + 0.06 * np.sin(2 * coordinates)
        + 0.03 * np.sin(3 * coordinates + 0.23),
        np.float32,
    )


@pytest.mark.parametrize("freq", [87, 110, 160, 207, 268, 321, 390])
def test_pitch_and_harmonicity_on_stable_control(freq):
    r = q.measure(harmonic(freq))
    assert r["f0_hz"] == pytest.approx(freq, abs=0.3)
    assert r["hnr_db"] > 25
    assert r["weak_core_pct"] == 0
    assert r["step_p95_st"] < 0.05
    assert not r["breaks_ms"] and not r["short_dips_ms"]


@pytest.mark.parametrize("snr", [6, 12, 18])
def test_known_additive_noise_tracks_broadband_ratio(snr):
    x = harmonic(duration=2.0)
    noise = np.random.default_rng(3).normal(size=len(x))
    noisy = x + noise * np.std(x) / np.std(noise) * 10 ** (-snr / 20)
    r = q.measure(noisy)
    assert r["hnr_db"] == pytest.approx(snr, abs=1.0)
    assert r["vowel_hf_floor_db"] > q.measure(x)["vowel_hf_floor_db"] + 40


def test_gain_and_resampling_preserve_shape_and_pitch():
    x = harmonic(245, 1, sr=48000)
    stereo = np.stack((x, x), 1)
    a = q.measure(stereo, 48000)
    b = q.measure(stereo * 0.2, 48000)
    assert a["f0_hz"] == pytest.approx(245, abs=0.4)
    assert b["f0_hz"] == pytest.approx(a["f0_hz"], abs=0.1)
    assert b["peak_dbfs"] - a["peak_dbfs"] == pytest.approx(
        20 * np.log10(0.2), abs=0.01
    )
    assert b["seconds"] == 1 and b["weak_core_pct"] == a["weak_core_pct"]


def test_silence_and_unvoiced_noise_do_not_create_a_valid_pitch():
    for x in (
        np.zeros(SR),
        np.zeros(q.WIN),
        np.random.default_rng(6).normal(size=SR) * 0.02,
    ):
        result = q.measure(x)
        json.dumps(result, allow_nan=False)
        assert result["f0_hz"] is None and result["core_s"] == 0
        assert result["hnr_db"] is None


@pytest.mark.parametrize(
    "bad",
    [[], [np.nan] * 3000, [np.inf] * 3000, np.zeros((1, 1, 1)), np.zeros(q.WIN - 1)],
)
def test_invalid_clip(bad):
    with pytest.raises(ValueError):
        q.measure(bad)


def test_internal_gap_is_not_confused_with_edges_or_brief_cut():
    voiced = harmonic(200, 1)
    x = np.concatenate([np.zeros(2400), voiced, np.zeros(5040), voiced, np.zeros(4800)])
    x[2400 + SR // 2 : 2400 + SR // 2 + 720] = 0
    r = q.measure(x)
    assert r["leading_ms"] == 100
    assert r["trailing_ms"] == 200
    assert r["internal_pauses_ms"] == [[1100, 1310]]
    assert r["short_dips_ms"] == [600]
    assert r["longest_pause_ms"] == 210


def test_fixed_narrowband_disturbances_and_abrupt_glitches():
    x = harmonic(237, duration=2)
    controls = dict(q.controls(x))
    h = q.measure(controls["hum_100"])
    assert h["steady_low_hz"] == pytest.approx(100, abs=2)
    assert h["steady_low_ms"] >= 1200
    w = q.measure(controls["whistle_3900"])
    assert w["stationary_hz"] == pytest.approx(3900, abs=24)
    assert w["stationary_ms"] >= 1200
    assert q.measure(x)["clicks"] == 0
    assert q.measure(controls["impulses"])["clicks"] == 2
    assert q.measure(controls["clipped"])["clipped_pct"] > 0
    assert q.measure(controls["rough_am_71hz"])["hnr_db"] < q.measure(x)["hnr_db"] - 10
    assert q.measure(controls["drop_30ms"])["short_dip_count"] == 2


def test_pitch_discontinuity_within_loud_speech():
    t = np.arange(SR) / SR
    f = np.where(t < 0.5, 207, 306)
    y = 0.15 * np.sin(2 * np.pi * np.cumsum(f) / SR)
    result = q.measure(y)
    assert result["span_st"] > 5
    assert result["large_steps"] or result["weak_core_pct"] > 0


def test_vowel_centers_use_alignment_but_never_score_an_unreliable_match():
    x = harmonic(243, duration=1.28)
    d = np.array([40, 40, 40])
    data = q._vowels(x, "аоу", d, 0.83)
    assert data["vowels"] == 3 and data["accepted"]
    assert data["weak_pct"] == 0 and data["f0_hz"] == pytest.approx(243, abs=0.3)
    x[SR // 4 : SR // 4 + 2400] = 0
    loss = q._vowels(x, "аоу", d, 0.83)
    # A hole has no speech energy. It counts as a discontinuity but not
    # as evidence for low harmonicity in audible vowel frames.
    assert loss["frames"] < data["frames"] and loss["internal_loss_ms"]
    assert q._vowels(x, "аоу", d, 0.44) == {"fit": 0.44, "accepted": False}


def test_log_envelope_comparison_accounts_for_offset_gain_and_speed():
    y = harmonic(220, duration=3)
    for start in (0.25, 0.65, 1.1, 1.52, 2.15, 2.45):
        y[int(start * SR) : int((start + 0.12) * SR)] *= 0.02
    z = np.interp(np.arange(0, len(y), 1 / 1.05), np.arange(len(y)), y)
    recording = np.pad(z * 0.3, (SR // 2, SR))
    r = q.envelope_match(recording, y)
    assert q.envelope_match(np.zeros_like(y), y) is None
    assert q.envelope_match(y, np.zeros(20)) is None
    assert r["start_ms"] == pytest.approx(500, abs=5)
    assert r["duration_ratio"] == pytest.approx(1.05, abs=0.003)
    assert r["envelope_correlation"] > 0.98


def test_report_is_numeric_only_and_exclusive(tmp_path, monkeypatch):
    source = tmp_path / "private-input.wav"
    out = tmp_path / "output.json"
    sf.write(source, harmonic(257), SR, subtype="PCM_16")
    monkeypatch.setattr(
        sys, "argv", ["voice_quality", str(source), "--report", str(out)]
    )
    q.main()
    content = out.read_text("utf-8")
    assert source.name not in content and str(tmp_path) not in content
    assert json.loads(content)["medians"]["f0_hz"] == pytest.approx(257, abs=0.5)
    with pytest.raises(FileExistsError):
        q.main()
    assert content == out.read_text("utf-8")


def test_unvoiced_noise_replacing_speech_triggers_wideband_alarm():
    x = harmonic(207, 2.5)
    bad = dict(q.controls(x))["replace_50ms"]
    assert q.measure(x)["broadband_burst_count"] == 0
    assert q.measure(bad)["broadband_burst_count"] >= 2


def test_fixed_pitch_harmonics_are_not_a_whistle():
    x = harmonic(247, duration=1.1)
    assert q.measure(x)["stationary_ms"] == 0


def test_prompt_from_stdin_is_not_part_of_report(tmp_path, monkeypatch):
    import io

    source = tmp_path / "fixture.wav"
    out = tmp_path / "result.json"
    sf.write(source, harmonic(), SR)

    def dummy(items):
        assert items["0"][0] == "голос"
        return {"0": {"accepted": True}}

    monkeypatch.setattr(q, "aligned", dummy)
    monkeypatch.setattr(
        sys,
        "argv",
        ["voice_quality", str(source), "--prompt-stdin", "--report", str(out)],
    )
    monkeypatch.setattr(sys, "stdin", io.StringIO("голос\n"))
    q.main()
    data = out.read_text("utf-8")
    assert "голос" not in data
    assert json.loads(data)["prompt_vowels"]["0"]["accepted"]


def test_pitch_bins_require_evidence_and_report_paired_change():
    low = q._f0_bands(harmonic(270))
    high = q._f0_bands(harmonic(330))
    assert list(low) == ["240-300"] and list(high) == ["300-360"]
    assert not q._f0_bands(harmonic(330, 0.09))
    unpaired = q.high_pitch([low, high])
    assert unpaired["paired"] == 0
    assert unpaired["hnr_db"]["median_change"] is None
    joined = {**low, **high}
    joined["300-360"] = dict(joined["240-300"])
    joined["300-360"]["hnr_db"] -= 3
    paired = q.high_pitch([low, joined, high])
    assert paired["total"] == 3 and paired["paired"] == 1
    assert paired["slow"]["paired"] == 1
    assert paired["hnr_db"]["median_change"] == -3
    assert paired["hnr_db"]["higher"] == 0
    assert paired["hnr_db"]["lower"] == 1
    json.dumps(paired, allow_nan=False)


def test_high_pitch_tone_does_not_inherently_reduce_measured_harmonicity():
    noise = np.random.default_rng(772).standard_normal(SR * 2)
    samples = []
    for pitch in (270, 331):
        x = harmonic(pitch, duration=2)
        samples.append(x + noise * np.std(x) / np.std(noise) * 0.25)
    bands = q._f0_bands(np.concatenate(samples))
    comparison = q.high_pitch([bands])
    assert comparison["paired"] == 1
    assert abs(comparison["hnr_db"]["median_change"]) < 0.7
    assert abs(comparison["slow"]["hnr_db"]["median_change"]) < 0.7
