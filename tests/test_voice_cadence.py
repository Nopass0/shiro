"""Timing, acoustic bounds and isolation of the cl15 cadence controls."""

from pathlib import Path

import numpy as np
import pytest

from bench.voice_cadence_fit import fit
from bench.voice_cadence_offsets import MODES, VIEWS, aggregate
from shira.mel import letters
from shira.mel_cadence import (
    COEFFICIENTS,
    F,
    attack,
    confidence,
    features,
    landing,
    register,
    timing,
)
from shira.mel_sampler import DesktopVoice


def pitch_track(n=114):
    x = np.zeros((n, 4), "f")
    x[:, 1:3] = 1
    return x


def test_reference_projection_matches_shape_and_solver():
    rng = np.random.default_rng(6907)
    x = rng.normal(size=(700, 30))
    y = rng.uniform(-0.05, 0.05, (700, 2))
    actual = fit(x, y)
    expected = np.linalg.solve(x.T @ x + 600 * np.eye(30), x.T @ y)
    assert actual.shape == COEFFICIENTS.shape == (30, 2)
    np.testing.assert_allclose(actual, expected, atol=1e-7)
    sampled = features(pitch_track(), "прим+ер.", register(pitch_track()))
    assert sampled.shape == (114, 30)
    assert np.isfinite(sampled).all()


def test_paired_phases_count_improvements_per_utterance():
    z = np.zeros((10, len(MODES), len(VIEWS), 2), "i4")
    z[3, -1, :, 0] = 2
    z[5, -1, ::2, 0] = 2
    z[8, 0, :, 0] = 1
    z[4, 2:, :, 1] = 1
    result = aggregate(z)
    changes = result["errors"]["paired_per_utterance"]["baseline_to_pace"]
    assert changes["mean_difference"] == 2
    assert changes["better"] == 1
    assert changes["worse"] == 2
    assert result["last_word_errors"]["totals_by_view"]["contour"] == [1] * 8
    with pytest.raises(ValueError):
        aggregate(z[:, :, 2:])


@pytest.mark.parametrize("frames", [1, 4, 19, 41, 42, 80, 131, 711])
def test_empty_flat_and_unvoiced_tracks_have_no_intervention(frames):
    plain = "первый день."
    _, h = letters("п+ервый д+ень.")
    spans = np.full(len(h), 6)
    for q in (pitch_track(frames), np.zeros((frames, 4), "f")):
        assert attack(q, h, spans) is None
        assert landing(q, plain) is None
        assert np.all((confidence(q) >= 0) & (confidence(q) <= 1))


def test_first_peak_follows_accent_and_never_colors_an_unvoiced_row():
    _, h = letters("вперв+ые удал+ось.")
    spans = np.full(len(h), 6)
    q = pitch_track()
    q[11:20, 0] = 6 / F
    q[16, 1] = -1
    delta, db = attack(q, h, spans)
    assert -1.4001 <= delta.min() < -1
    assert -0.5001 <= db.min() < -0.2
    assert np.all(delta <= 0) and np.all(db <= 0)
    assert delta[16] == 0 and db[16] == 0
    h[:, 2] = 0
    assert attack(q, h, spans) is None
    q[11:20, 0] = 0
    q[51:62, 0] = 5 / F
    h[0, 2] = 1
    assert attack(q, h, spans) is None


def test_sustained_dip_rescues_only_voiced_tail():
    q = pitch_track()
    q[-22:, 0] = -8 / F
    q[-7, 1] = -1
    q[-3:, 1] = -1
    delta, db = landing(q, "важное событие.")
    assert 0.15 < delta.max() <= 2.701
    assert delta.min() >= 0
    assert -0.151 <= db.min() <= db.max() <= 0.426
    assert not np.any(delta[:-30])
    assert not np.any(db[:-30])
    assert delta[-7] == db[-7] == 0
    assert not np.any(delta[-3:])


@pytest.mark.parametrize("drop", [(2, 7.0), (19, 2.5), (24, 1.0)])
def test_brief_or_moderate_dip_is_ignored(drop):
    frames, amount = drop
    q = pitch_track()
    q[-frames:, 0] = -amount / F
    assert landing(q, "это решение.") is None


@pytest.mark.parametrize("rate", [1.09 / 1.2, 1.09, 1.09 / 0.82])
def test_suffix_clock_never_steals_the_last_vowels(rate):
    text = "н+овое предлож+ение."
    _, h = letters(text)
    plain = text.replace("+", "")
    base = np.full(len(h), 6, "i4")
    base[-7:-3] = [10, 14, 19, 20]
    base[-3:] = [3, 2, 9]
    saved = base.copy()
    after = timing(plain, h, base, rate)
    np.testing.assert_array_equal(base, saved)
    assert after.dtype == base.dtype
    assert after.sum() < base.sum()
    assert np.all(after > 0)
    assert np.all(after <= base)
    assert np.all(after >= np.floor(base * 0.5))
    np.testing.assert_array_equal(after[-3:], base[-3:])
    np.testing.assert_array_equal(after[:-7], base[:-7])


@pytest.mark.parametrize(
    "text",
    [
        "возьм+у +это предлож+ение?",
        "смотр+ю на фотогр+афию.",
        "эт+о телевиден+ие.",
        "быв+ало и так.",
        "зад+ание.",
    ],
)
def test_other_clocks_return_original(text):
    _, h = letters(text)
    d = np.full(len(h), 15, "i4")
    assert timing(text.replace("+", ""), h, d, 1.09) is d


def test_compact_ending_preserves_normal_timing():
    text = "усл+ышала поздр+авление!"
    _, h = letters(text)
    d = np.full(len(h), 5, "i4")
    assert timing(text.replace("+", ""), h, d, 1.09) is d


@pytest.fixture
def calibrated_voice(tmp_path):
    base = Path("runs/mel90-base")
    if not (base / "mel/flow.onnx").is_file():
        pytest.skip("optional local cl15 graphs")
    if not (base / "voice_boundaries.npz").is_file():
        try:
            for name in ("mel", "accent.bin"):
                (tmp_path / name).symlink_to(
                    (base / name).resolve(), target_is_directory=name == "mel"
                )
            for f in Path("models").glob("voice_*.npz"):
                (tmp_path / f.name).symlink_to(f.resolve())
        except OSError:
            pytest.skip("cannot link optional local graphs")
        base = tmp_path
    v = DesktopVoice(base, threads=1, pacing=False, final_clock=False, cadence=False)
    if not v.clusters or not v.boundaries:
        pytest.skip("cl15 profiles missing")
    v.fast_cpu = False
    return v


def test_desktop_cadence_cancellation_and_protected_material(calibrated_voice):
    v = calibrated_voice
    test = "Впервые вижу такое интересное предложение."

    def run(text, **kwargs):
        return np.concatenate(list(v.stream(text, **kwargs)))

    protected = [
        ("Ой, не туда поставила ладью.", {"style": "calm"}),
        ("Впервые вижу та́кое интересное предложение.", {}),
        ("Хи-хи, а вот и мой секретный ход!", {"style": "playful"}),
        ("Впервые вижу такое интересное предложение?", {}),
        (test, {"mode": "elated"}),
        (test, {"expression": {"breath": True}}),
    ]
    reference = [run(t, **kw) for t, kw in protected]
    original = run(test)
    v.cadence = "speech"
    edited = run(test)
    assert len(edited) < len(original)
    assert np.max(np.abs(edited.astype("i4"))) < 32767
    for (t, kw), ref in zip(protected, reference, strict=True):
        np.testing.assert_array_equal(run(t, **kw), ref)
    active = True
    stream = v.stream(test, cancel=lambda: not active)
    first = next(stream)
    np.testing.assert_array_equal(first, edited[: len(first)])
    active = False
    assert list(stream) == []
    np.testing.assert_array_equal(run(test), edited)
    v.cadence = False
    np.testing.assert_array_equal(run(test), original)
