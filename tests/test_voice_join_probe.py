"""Public checks on single-pass and second-context cl15 comma trials."""

from __future__ import annotations

import numpy as np
import pytest

from bench.voice_join_probe import auxiliary, contact, cuts, prune, summary
from shira.mel import letters
from shira.mel_turn import Rest


def test_short_cue_and_english_punctuation_are_not_comma_carriers():
    assert cuts("да, я иду") == []
    assert cuts("ага, это я") == []
    assert cuts("смотри. ну, что-то видно") == [10]
    assert cuts("смотри, вот эта точка") == [6]
    assert cuts("ох, как же так?") == []


def test_context_removes_commas_without_dropping_explicit_stress():
    text = "постой, покаж+и, где +ящик."
    ids, _ = letters(text)
    style = np.zeros((1, 10), "f")
    source = np.ones((1, len(ids), 8), "f")
    calls = []

    def encoder(_, feed):
        calls.append(True)
        np.testing.assert_array_equal(feed["ids"][0], letters(text.replace(",", ""))[0])
        assert feed["style"] is style
        return np.full((1, len(feed["ids"][0]), 8), 4.0, "f"), None

    assert auxiliary(encoder, style, ids[None], source, 0.0) is None
    assert not calls
    move = auxiliary(encoder, style, ids[None], source, 0.34)
    assert calls == [True]
    assert move.shape == source.shape
    marks = cuts(text.replace("+", ""))
    assert not np.any(move[:, marks])
    assert np.all(move[:, np.asarray(marks) - 1] > 0.0)
    assert np.max(move) <= 1.021
    assert np.all(source == 1.0)


def sample():
    t = "постой, взгляни."
    d = np.full(len(t), 4, "i")
    cut = t.index(",")
    d[cut : cut + 2] = [16, 4]
    n = int(d.sum())
    q = np.ones((n // 2, 4), "f")
    q[: n // 4, 0] = -0.4
    q[n // 4 :, 0] = 1.1
    m = np.full((n, 100), 0.2, "f")
    a = int(d[:cut].sum())
    b = a + 20
    return t, d, q, m, a, b


def test_unvoiced_context_is_left_untouched():
    t, d, q, _, _, _ = sample()
    q[:, 1] = -1.0
    assert not any(np.any(x) for x in contact(t, d, q, 0.89))


def test_contact_changes_opposite_sides_in_opposite_directions():
    t, d, q, _, a, b = sample()
    q[: a // 2, 0] = -0.5
    q[a // 2 : b // 2, 1] = -1.0
    shift, power = contact(t, d, q, 0.89)
    assert shift[: a // 2].max() > 0.8
    assert shift[b // 2 :].min() < -0.5
    assert not shift[a // 2 : b // 2].any()
    assert np.isfinite(power).all() and power.min() >= 0.0


def test_preview_excludes_nonquiet_rows_and_moves_only_later_pauses():
    t, d, _, m, a, b = sample()
    rests = (Rest(6, 7), Rest(len(m) - 3, 8))
    assert prune(t, d, m, rests) == (None, rests)
    m[a + 1 : b - 1, :] = -6.0
    m[a + 1 : a + 5, :] = 0.0
    keep, shifted = prune(t, d, m, rests)
    missing = np.setdiff1d(np.arange(len(m)), keep)
    assert len(missing) == 9
    assert np.all(np.diff(missing) == 1)
    assert missing[0] >= a + 6 and missing[-1] <= b - 3
    assert shifted == (Rest(6, 7), Rest(len(m) - 12, 8))


def test_missing_phrase_rejected():
    with pytest.raises(ValueError, match="incomplete"):
        summary([], 1, {}, {})
