from collections import Counter

from bench.voice_cadence_board import board as old_board
from bench.voice_challenge import canonical
from bench.voice_endings import examples, signature
from bench.voice_groups_board import SIGNATURE, board


def test_fixed_group_board_is_fresh():
    cases = list(board())
    assert signature(cases) == SIGNATURE
    counts = Counter(g for g, *_ in cases)
    assert len(counts) == 5 and set(counts.values()) == {20}
    current = {canonical(t) for _, _, t, _ in cases}
    assert len(current) == len(cases)
    assert not current.intersection(canonical(t) for _, _, t, _ in old_board())
    assert not current.intersection(canonical(t) for _, t, _ in examples())
    assert [i for i, (_, _, text, _) in enumerate(cases) if "\u0301" in text] == [
        95,
        96,
        97,
        98,
        99,
    ]
