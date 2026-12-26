"""DSP checks on generated test tones, optional offline validation on private sources."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from bench.voice_continuity import (
    HOP,
    SR,
    Timbre,
    analyze,
    controls,
    fbank,
    levels,
    mono,
    pauses,
    pitch_summary,
    pitch_track,
    reference_data,
    runs,
)

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/raw/voice2/voice.zip"
CAM = ROOT / "data/raw/camp.onnx"


def tone(hz, seconds=1.0, sr=SR):
    t = np.arange(round(sr * seconds)) / sr
    return (0.15 * np.sin((2 * np.pi * hz) * t)).astype(np.float32)


def pitch(x):
    _, gate = levels(x)
    return pitch_summary(pitch_track(x, gate))


def test_run_boundaries():
    np.testing.assert_array_equal(runs([True, True, False, True]), [[0, 2], [3, 4]])
    assert runs(np.zeros(0, bool)).shape == (0, 2)


def test_downmix_and_resample():
    x = tone(240, sr=48000)
    stereo = np.stack((x, x), axis=-1)
    single = mono(stereo, 48000)
    assert single.shape == (SR,)
    np.testing.assert_allclose(single[24:-24], tone(240)[24:-24], atol=0.0004)
    for bad in ([], [np.nan], np.ones((3, 4, 5))):
        with pytest.raises(ValueError):
            mono(bad, SR)


def test_detector_ignores_edges_and_short_quiet_regions():
    y = np.r_[
        np.zeros(20 * HOP),
        tone(200),
        np.zeros(11 * HOP),
        tone(200),
        np.zeros(27 * HOP),
        tone(200),
        np.zeros(25 * HOP),
    ]
    result = pauses(*levels(y))
    assert (result["leading_ms"], result["trailing_ms"]) == (200, 250)
    assert result["gaps_ms"] == [270]
    assert result["intervals_ms"] == [[2310, 2580]]
    assert result["includes_long_zero_ms"] == [270]
    assert result["other_gaps_ms"] == []
    assert result["zero_runs_200ms"] == 1
    assert result["abrupt_dropouts"] == 1
    assert pauses(*levels(0.1 * y))["gaps_ms"] == result["gaps_ms"]


def test_artificial_controls_are_separate_and_in_memory():
    clean = tone(210, 3.5)
    original = clean.copy()
    warped, broken = controls(clean)
    np.testing.assert_array_equal(original, clean)
    assert not pauses(*levels(clean))["gaps_ms"]
    assert not pauses(*levels(warped))["gaps_ms"]
    damaged = pauses(*levels(broken))
    assert damaged["abrupt_dropouts"] == 1 and damaged["gaps_ms"] == [900]
    assert pitch(warped)["range_st"] == pytest.approx(12 * np.log2(1.5), abs=0.2)


@pytest.mark.parametrize("hz", [110, 190, 245, 315, 440])
def test_pitch_tracking_on_single_tones(hz):
    result = pitch(tone(hz))
    assert result["median_hz"] == pytest.approx(hz, abs=0.2)
    assert result["steps_over_4st"] == 0
    assert result["voiced_s"] > 0.9


def test_pitch_jump_is_not_counted_across_pause():
    a, b = tone(190), tone(285)
    abrupt = pitch(np.r_[a, b])
    assert abrupt["steps_over_4st"] == 1
    assert abrupt["largest_step_at_ms"] == pytest.approx(1000, abs=30)
    assert abrupt["max_step_st"] == pytest.approx(12 * np.log2(1.5), abs=0.25)
    assert pitch(np.r_[a, np.zeros(40 * HOP), b])["steps_over_4st"] == 0
    assert (
        pitch_summary(np.array([140, 140, 140, np.nan, np.nan, 220, 220, 220]))[
            "steps_over_4st"
        ]
        == 1
    )
    assert (
        pitch_summary(np.array([140, 140, 140, np.nan, np.nan, np.nan, 220, 220, 220]))[
            "steps_over_4st"
        ]
        == 0
    )


def test_silent_and_short_clips_have_no_spurious_estimates():
    class ShortClip:
        def compare(self, x, foreground, reference):
            return Timbre.compare(self, x, foreground, reference)

        def embed(self, _):
            pytest.fail("insufficient foreground should not be embedded")

    for x in (np.zeros(30, np.float32), np.zeros(SR, np.float32), tone(180, 0.5)):
        result = analyze(x, ShortClip(), None)
        assert result["timbre"]["reference_cos"] is None
        assert result["timbre"]["half_cos"] is None
        if not np.any(x):
            assert result["pitch"]["median_hz"] is None
            assert not result["pause"]["has_foreground"]
        json.dumps(result, allow_nan=False)


def test_fbank_dimensions_and_gain_invariance():
    rng = np.random.default_rng(24)
    waveform = rng.standard_normal(SR, dtype=np.float32) * 0.02
    a, b = fbank(waveform), fbank(waveform * 0.25)
    assert a.shape == (98, 80) and a.dtype == np.float32
    np.testing.assert_allclose(a - a.mean(0), b - b.mean(0), atol=2.0e-5)


@pytest.mark.skipif(
    not (CAM.exists() and ARCHIVE.exists()), reason="local reference files are optional"
)
def test_camplusplus_uses_held_out_clips_without_serializing_features():
    valid, calibration = reference_data(ARCHIVE, set())
    assert len(calibration) == 24 and len(valid) == 12
    net = Timbre(CAM)
    x = valid[0]
    ref = net.representations(x)
    result = analyze(x, net, ref)
    assert result["timbre"]["reference_cos"] == pytest.approx(1.0, abs=0.0001)
    assert result["timbre"]["active_reference_cos"] == pytest.approx(1.0, abs=0.0001)
    assert all(
        value is None or isinstance(value, (int, float))
        for value in result["timbre"].values()
    )
    assert result["timbre"]["parts"] >= 2
