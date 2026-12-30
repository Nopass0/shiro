from collections import Counter

from bench.voice_cadence_board import board as cadence
from bench.voice_challenge import canonical
from bench.voice_edges_board import board as edges
from bench.voice_endings import examples, signature
from bench.voice_entry_board import SIGNATURE, board
from bench.voice_groups_board import board as groups
from bench.voice_sync_board import board as sync


def test_entry_board_precedes_evaluation():
    rows = list(board())
    assert signature(rows) == SIGNATURE
    assert len(rows) == 96
    assert set(Counter(g for g, *_ in rows).values()) == {24}
    names = {canonical(t) for _, _, t, _ in rows}
    assert len(names) == len(rows)
    for reference in (cadence, groups, sync, edges):
        assert not names.intersection(canonical(t) for _, _, t, _ in reference())
    assert not names.intersection(canonical(t) for _, t, _ in examples())
    assert [i for i, (_, _, t, _) in enumerate(rows) if "\u0301" in t] == list(
        range(92, 96)
    )
