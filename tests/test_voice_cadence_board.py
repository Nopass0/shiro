"""Guard the blind delivery and control conditions."""

from collections import Counter

from bench.voice_cadence_board import SIGNATURE, board
from bench.voice_challenge import canonical
from bench.voice_endings import examples, signature
from shira.mel_reactions import select


def test_frozen_cadence_text_style_and_speed():
    trials = list(board())
    assert signature(trials) == SIGNATURE
    counts = Counter(g for g, *_ in trials)
    assert counts == {
        "calm": 24,
        "playful": 24,
        "joins": 24,
        "mixed": 24,
        "reactions": 20,
        "protected": 8,
    }
    phrases = {canonical(text) for _, _, text, _ in trials}
    assert len(phrases) == len(trials)
    assert not phrases.intersection(canonical(t) for _, t, _ in examples())
    for group, _, text, rate in trials:
        assert (group == "protected") == ("\u0301" in text)
        assert 0.85 <= rate <= 1.15


def test_reaction_board_covers_four_examples_per_transition():
    selected = [
        select(text, style) for group, style, text, _ in board() if group == "reactions"
    ]
    assert Counter(selected) == {
        "laugh": 4,
        "giggle": 4,
        "gasp": 4,
        "sigh": 4,
        "surprise": 4,
    }
