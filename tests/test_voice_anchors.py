"""Acoustic landmarks are detached from the nearest grapheme duration."""

import numpy as np

from bench.voice_anchors import (
    ROOT,
    SOFT,
    adjust,
    cue_clock,
    cue_text,
    locate,
)
from shira.mel import letters
from shira.mel_contact import landmark
from shira.mel_dialogue import CENTRES


def test_transfer_requires_clearly_unstressed_penult():
    for marked, ok in (
        ("чей под+арок?", True),
        ("имя под+ар+ок.", False),
        ("сним+и пар+ик.", False),
        ("фотогр+аф и х+удожник.", False),
        ("в+ижу скв+ерик.", True),
    ):
        _, hints = letters(marked)
        hit = locate(marked.replace("+", ""), hints, extended=False)
        assert bool(hit) == ok


def test_only_seven_embeddings_but_no_added_syllables():
    class Fake:
        calls = 0

        def run(self, unused, inputs):
            n = inputs["ids"].shape[1]
            self.calls += 1
            assert tuple(inputs) == ("ids", "hints", "style")
            assert n == len(plain) + len(" от тебя")
            return np.ones((1, n, 3), "f"), np.full(n, -1000)

    sample = "ты куп+ила под+арок?"
    plain = sample.replace("+", "")
    n = len(plain)
    old = np.zeros((1, n, 3), "f")
    original = np.full(n, 6, dtype=int)
    encoder = Fake()
    for choice, weights in ((False, SOFT), (True, ROOT)):
        out = cue_text(sample, None, encoder, old, choice)
        assert old.shape == out.shape and not old.any()
        assert out[:, :-8].sum() == out[:, -1].sum() == 0
        np.testing.assert_array_equal(out[0, -8:-1, 0], weights)
        for rate in (1.09 / 1.2, 1.09, 1.09 / 0.82):
            changed = cue_clock(original, rate, choice)
            assert (changed > 0).all() and (original == 6).all()
            assert len(original) == len(changed)
            np.testing.assert_array_equal(original[:-5], changed[:-5])
    assert encoder.calls == 2


def test_local_stop_needs_both_closure_and_friction():
    d = np.full(20, 5, dtype=int)
    n = d.sum()
    base = np.full((n, 100), -8, dtype="f")
    base[25:34, (CENTRES > 540) & (CENTRES < 3000)] = -1
    assert landmark(base, d, 8) is None
    base[39:52, CENTRES > 6000] = -1
    assert landmark(base, d, 8) == (33, 34)
    original = ((base + 2) / 2).reshape(1, -1, 200)
    out = adjust(d, original, 8, 1.15)
    assert out.shape == original.shape and out.dtype == original.dtype
    change = (out - original).reshape(-1, 100)
    assert np.abs(change[30:40]).sum() > 0
    assert np.abs(change[:23]).sum() == np.abs(change[45:]).sum() == 0
    assert change[34, CENTRES < 300].max() < 0
    assert change[35, (CENTRES > 1900) & (CENTRES < 2300)].min() > 0
    for pos in (-1, 0, 1, 19, 20):
        assert adjust(d, original, pos, 1.15) is original
    flat = np.full_like(original, -4)
    assert adjust(d, flat, 8, 1.15) is flat
