from collections import Counter

from bench.voice_cadence_board import board as cadence
from bench.voice_challenge import canonical
from bench.voice_endings import examples, signature
from bench.voice_groups_board import board as groups
from bench.voice_sync_board import SIGNATURE, board


def test_sync_board_fixed_before_evaluation():
    rows = list(board())
    assert signature(rows) == SIGNATURE
    assert len(rows) == 120
    assert set(Counter(k for k, *_ in rows).values()) == {24}
    names = {canonical(t) for _, _, t, _ in rows}
    assert len(names) == len(rows)
    for reference in (cadence, groups):
        assert not names.intersection(canonical(t) for _, _, t, _ in reference())
    assert not names.intersection(canonical(t) for _, t, _ in examples())
    assert [i for i, (_, _, t, _) in enumerate(rows) if "\u0301" in t] == list(
        range(116, 120)
    )
