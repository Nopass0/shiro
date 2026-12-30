from types import SimpleNamespace

import numpy as np
import pytest

from bench.voice_sustain_features import (
    BASIS,
    LENGTH,
    OFFSETS,
    PHASE,
    cues,
    curve,
    lookup,
    profile,
)
from bench.voice_sustain_fit import regress, smooth_targets
from bench.voice_sustain_live import Controller, apply, change
from shira.mel_emphasis import SOURCE


def source(stop=49):
    z = np.full((LENGTH, 100), -10.0, dtype=np.float32)
    z[:stop, 9:13] = -0.55
    z[stop - 9 : stop, 9:13] -= np.linspace(0.2, 1.6, 9)[:, None]
    z[stop - 23 : stop - 13] = -10.0
    return z


def test_only_terminal_multisyllable_unstressed_vowels_or_optional_stop():
    assert lookup("здесь м+узыку.").kind == "vowel"
    assert lookup("здесь ид+ея!").kind == "pair"
    assert lookup("м+ожешь показать рис+унок?").kind == "stop"
    for t in (
        "м+узыку.",
        "я слышу шаг.",
        "покажи мне музыку.",
        "слушаю теб+я!",
        "м+ы идём дом+ой?",
        "помоги мне ш+иро.",
        "вот это ид+е+я!",
    ):
        assert lookup(t) is None


def test_release_anchor_requires_voicing_and_has_context():
    a = profile(source())
    assert (a.last, a.length) == (48, 13)
    assert a.window().shape == (18, 7)
    assert cues(lookup("здесь м+узыку."), a).shape == (34,)
    np.testing.assert_allclose(PHASE.sum(1), 1, atol=2.0e-7)
    np.testing.assert_allclose(BASIS.sum(0), 1, atol=2.0e-7)
    for z in (
        source(59),
        source(21),
        np.full((LENGTH, 100), -10.0),
        np.ones((LENGTH, 100)),
    ):
        assert profile(z) is None
    with pytest.raises(ValueError):
        profile(source()[:-1])


def test_capped_spectrum_ignores_early_frames_and_clock_never_changes():
    a = profile(source())
    end = lookup("давай проверим м+узыку.")
    gains = curve(end, a, np.full((len(OFFSETS), 7), 1000.0), 1.0)
    assert gains.min() >= 0 and gains.max() < 6
    assert not gains[0].any() and not gains[-1].any()
    w = np.ones((34, 4, 7), "f") * 0.33
    q = np.vstack((source(), source(), source()[:2]))
    prior = ((q + 2) * 0.5).reshape(1, -1, 200)
    before = prior.copy()
    for c in (Controller(), Controller(0.85, 1.3, 7.0, 0.65)):
        y = change(prior, 120, end, w, c)
        assert y.dtype == np.float32 and y.shape == prior.shape and np.isfinite(y).all()
        assert np.array_equal(prior, before)
        front = y.reshape(-1, 100)
        assert np.array_equal(front[:87], prior.reshape(-1, 100)[:87])
        assert np.array_equal(front[-1], prior.reshape(-1, 100)[-1])
        assert not np.array_equal(y, prior)
    stop = lookup("твой рис+унок.")
    assert change(prior, 120, stop, w, Controller()) is prior
    assert change(prior, 42, end, w, Controller()) is prior


def test_ridge_is_deterministic_and_finite_even_with_repeated_features():
    x = np.ones((5, 34), "f")
    y = smooth_targets(np.zeros((5, 18, 7), "f"))
    w = regress(x, y)
    assert w.shape == (34, 4, 7) and w.dtype == np.float32 and not w.any()
    with pytest.raises(ValueError):
        regress(x[:3], y)


def test_adapter_preserves_cancelled_and_ineligible_speech_and_other_graphs():
    t = "сначала проверю м+узыку."
    prior = ((source() + 2) * 0.5).reshape(1, -1, 200)
    result = (LENGTH, None, prior)

    def original(*_):
        return result

    synth = SimpleNamespace(_condition=original, settings={})
    v = SimpleNamespace(identity=SOURCE, synth=synth)
    w = np.ones((34, 4, 7), "f") * 0.1
    with apply(v, w, Controller()):

        def get(cancel=False):
            return synth._condition(t, "neutral", lambda: cancel)

        assert get(True) is result
        assert get()[-1] is not prior
        for name in (
            "explicit",
            "following",
            "entering",
            "marked",
            "cue",
            "links",
            "link_incoming",
            "link_outgoing",
            "final_clock",
        ):
            synth.settings = {name: True}
            assert get() is result
        synth.settings = {}
        v.identity = "unknown"
        assert get() is result
    assert v.synth._condition is original
