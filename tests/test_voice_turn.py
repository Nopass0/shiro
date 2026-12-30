"""Guards for punctuation-conditioned contour and pause experiments."""

from types import SimpleNamespace

import numpy as np

from bench import voice_turn as turn
from bench.voice_endings import signature
from bench.voice_turn_board import SIGNATURE, board
from bench.voice_turn_fit import near_silence
from shira.mel_emphasis import SOURCE
from shira.mel_turn import eligible, on_clock, regions


def test_selection_keeps_head_and_terminal_audio():
    t = "тут, видишь. поехали? я иду!"
    a, b = list(regions(t))
    assert not a.final and not b.final
    assert a == (0, t.index("."), True, False, False)
    assert b == (a.right + 2, t.index("?"), True, True, False)
    assert list(regions("почему?")) == []
    assert list(regions("ладно.", following=True)) == [(0, 5, True, False, True)]
    assert not list(regions("да, нет, я думаю, всё."))


def test_sentence_clock_changes_only_punctuation_and_space():
    t = "эм! да. ты здесь? дальше."
    d = np.full(len(t), 6, dtype="i4")
    selected = list(regions(t))
    changed = on_clock(t, d, selected, 1.09)
    assert (d == 6).all() and (changed >= d).all()
    assert changed.sum() % 2 == d.sum() % 2
    assert changed is not d
    changed_letters = {int(i) for i in np.flatnonzero(changed - d)}
    assert changed_letters == {j for r in selected for j in (r.right, r.right + 1)}
    sizes = [sum(changed[r.right : r.right + 2]) for r in selected]
    assert sizes[0] > sizes[1] >= sizes[2] >= 32
    assert on_clock(t, d, (), 1.09) is d
    assert on_clock(t, d, selected, 1.65) is d
    d[t.index("!")] = 100
    assert on_clock(t, d, selected[:1], 1.09) is d
    d[0] = 2000
    assert on_clock(t, d, selected, 1.09) is d


def test_question_has_its_own_longer_predicted_pause():
    text = "да? домой."
    d = np.full(len(text), 4)
    d[2:4] = 15, 16
    selected = tuple(regions(text))
    changed = on_clock(text, d, selected, 1.09)
    assert 38 <= changed[2:4].sum() <= 40
    assert np.all(changed >= d)
    assert changed[4:].tolist() == d[4:].tolist()


def test_preexisting_large_first_pause_is_unchanged_by_pairing():
    text = "один. два. три."
    d = np.full(len(text), 5)
    d[4:6] = 41, 46
    changed = on_clock(text, d, list(regions(text)), 1.09)
    assert changed[:9].tolist() == d[:9].tolist()
    assert changed[9:11].sum() > d[9:11].sum()
    assert changed.sum() % 2 == d.sum() % 2


def test_protect_explicit_and_unsupported_controls():
    base = {
        "tint": object(),
        "clusters": SimpleNamespace(source=SOURCE),
        "connected": True,
    }
    assert eligible(base)
    for key in (
        "explicit",
        "marked",
        "pacing",
        "final_clock",
        "cadence",
        "cue",
        "packet",
        "breaths",
    ):
        assert not eligible(dict(base, **{key: True}))
    assert not eligible(dict(base, tint=None))
    assert not eligible(dict(base, connected=False))
    assert not eligible(dict(base, clusters=SimpleNamespace(source="other")))


def test_weak_rise_follows_stress_and_excludes_question_words():
    t = "ещё? ты дома? где шкаф? готов."
    signs = np.zeros((len(t), 3), dtype="f")
    signs[:, 1] = [c in "аеиоуёыэюя" for c in t]
    signs[t.index("дом") + 1, 2] = 1
    d = np.full(len(t), 7)
    ticks = np.arange(1, d.sum(), 2)
    w = np.ones(len(ticks))
    a, b = turn.short_questions(t, signs, d, ticks, w)
    assert a.max() > 0 and b.max() > 0
    assert not a[ticks >= 7 * 5].any()
    assert not b[ticks >= t.index("где") * 7].any()
    assert not list(turn.short_questions(t, signs, d, ticks, np.zeros_like(w)))


def test_silence_is_local_and_contiguous_in_pcm():
    e = np.full(300, -19.0)
    e[20:53] = -65
    e[64:65] = -80
    e[90:120] = -66
    e[140:184] = -72
    assert near_silence(e, -47, 1260, 500, 2000) == 300
    assert near_silence(e, -47, 640, 350, 1140) == 0
    assert near_silence(e, -47, 1620, 950, 1800) == 0


def test_audit_signature():
    rows = list(board())
    assert signature(rows) == SIGNATURE
    assert len(rows) == 88 and len({t for _, _, t, _ in rows}) == 88
