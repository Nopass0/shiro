"""Model-independent checks for profile fitting and safe client selection."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from bench.voice_challenge import canonical, paired
from bench.voice_clock import calibrate, data_block, fit, masks, save, timing_stats
from shira.mel import letters
from shira.mel_profile import FEATURES, STYLES, VoiceProfile, timing_features
from shira.mel_sampler import DesktopVoice, interpretation


def mock_profile():
    offsets = np.tile(np.array([0.2, 0.5, 0.35, 0], "f"), (len(STYLES), 1))
    return VoiceProfile("a" * 64, offsets, np.zeros(FEATURES, "f"), 0.5, 0.69)


def test_profile_matches_checkpoint_and_style_order(tmp_path):
    p = mock_profile()
    path = tmp_path / "voice_profile.npz"
    assert VoiceProfile.load(path, p.source) is None
    save(path, p)
    assert VoiceProfile.load(path, "b" * 64) is None
    readback = VoiceProfile.load(path, p.source)
    assert readback.source == p.source
    np.testing.assert_array_equal(readback.clock, p.clock)
    np.testing.assert_array_equal(readback.offsets, p.offsets)
    with np.load(path, allow_pickle=False) as a:
        fields = dict(a)
    fields["styles"] = fields["styles"][::-1]
    np.savez(path, **fields)
    assert VoiceProfile.load(path, p.source) is None


@pytest.mark.parametrize(
    "bad",
    (
        {"clock": np.full(FEATURES, np.nan)},
        {"clock": np.zeros(FEATURES + 1)},
        {"source": "b" * 62},
        {"source": "g" * 64},
        {"offsets": np.zeros((len(STYLES), 3))},
        {"offsets": np.full((len(STYLES), 4), np.inf)},
        {"influence": -1.0},
        {"level": 1.5},
        {"influence": np.nan},
        {"level": np.nan},
    ),
)
def test_bad_profile_rejected(bad):
    with pytest.raises(ValueError):
        replace(mock_profile(), **bad)


def test_residual_keeps_short_answers_and_bounds_motion():
    p = mock_profile()
    for s in ("я тут.", "подожд+и, я провер+яю."):
        h = letters(s)[1]
        x = np.ones((1, len(h), 256), dtype=np.float32)
        pred = np.log1p(np.full((1, len(h)), 8.0, "f")) - 2
        f, base = timing_features(h, x[0], pred)
        assert f.shape == (len(h), FEATURES)
        lower = replace(p, clock=-np.ones(FEATURES, "f")).timing(h, x, pred)
        upper = replace(p, clock=np.ones(FEATURES, "f")).timing(h, x, pred)
        if len(h) < 14:
            assert lower is pred and upper is pred
            continue
        assert lower.dtype == upper.dtype == np.float32
        assert lower.shape == upper.shape == pred.shape
        np.testing.assert_allclose(
            np.expm1(lower[0] + 2) * 1.09, base - (base + 2) * 0.12, rtol=1e-6
        )
        np.testing.assert_allclose(
            np.expm1(upper[0] + 2) * 1.09, base + (base + 2) * 0.15, rtol=1e-6
        )
        assert replace(p, influence=0).timing(h, x, pred) is pred
        with pytest.raises(ValueError):
            timing_features(h, x[0, :, :-1], pred)


def test_calibration_preserves_dynamic_prosody():
    p = mock_profile()
    offset = calibrate({"neutral": np.array([0.5, 1, 1, 0.25], "f")}, [0.25] * 4)
    p = replace(p, offsets=offset)
    kind, a = interpretation("neutral", 0, {"intent": "с улыбкой"})
    _, b = interpretation("neutral", 0.2, {"intent": "с улыбкой"})
    assert kind == "playful"
    np.testing.assert_allclose(
        p.controls(kind, b) - p.controls(kind, a), b - a, atol=1e-6
    )
    assert not np.array_equal(p.controls("calm", a), p.controls("joy", a))
    assert np.max(np.abs(p.controls("playful", np.full(4, 10.0, "f")))) <= 2


def test_fit_uses_disjoint_splits_and_bounded_influence():
    rng = np.random.default_rng(51)
    h = letters("в+ижу откр+ытое окн+о.")[1]
    n = 22
    f = np.tile(h, (n, 1))
    x = rng.normal(size=(len(f), 256)).astype("f")
    y = np.where(f[:, 1], 12.0, 6.0).astype("f")
    d = {
        "old": np.log1p(np.full(len(f), 7.0, "f")) - 2,
        "x": x,
        "y": y,
        "hints": f,
        "lens": np.full(n, len(h), "i4"),
        "score": np.full(n, 0.87, "f"),
    }
    select = masks(np.arange(n) % 7 == 2)
    assert np.all(sum(v.astype(int) for v in select.values()) == 1)
    weights = fit(data_block(d, select["fit"]))
    test = data_block(d, select["valid"])
    assert (
        timing_stats(test, weights, 1)["letters"]
        < timing_stats(test, weights, 0)["letters"]
    )
    d["y"][np.repeat(select["valid"], d["lens"])] = 99
    np.testing.assert_array_equal(fit(data_block(d, select["fit"])), weights)


def test_challenge_scoring():
    assert canonical("Ш+иро ещё ждёт!") == canonical("ШИ́РО, еще ждет.")
    with pytest.raises(ValueError):
        paired([], [])


@pytest.mark.skipif(
    not Path("runs/mel90-base/mel/flow.onnx").is_file()
    or not Path("models/voice_profile.npz").is_file(),
    reason="local exported voice and profile required",
)
def test_real_profile_matches_reproducible_cancellation(tmp_path):
    import shutil

    base = Path("runs/mel90-base")
    for name in ("accent.bin", "mel"):
        (tmp_path / name).symlink_to(
            (base / name).resolve(), target_is_directory=name == "mel"
        )
    shutil.copyfile("models/voice_profile.npz", tmp_path / "voice_profile.npz")
    synth = DesktopVoice(tmp_path, threads=1)
    assert synth.profile is not None and synth.identity == synth.profile.source
    value = "Подожди, мне нужно немного времени."
    first = list(synth.stream(value, mode="focused"))
    assert len(first) > 1 and all(a.dtype == np.int16 for a in first)
    assert np.isfinite(np.concatenate(first)).all()
    second = list(synth.stream(value, mode="focused"))
    np.testing.assert_allclose(np.concatenate(first), np.concatenate(second), atol=1)
    assert list(synth.stream(value, cancel=lambda: True)) == []
    default = DesktopVoice(tmp_path, threads=1, calibrated=False)
    assert default.profile is None
    assert not np.array_equal(
        np.concatenate(first),
        np.concatenate(list(default.stream(value, mode="focused"))),
    )
