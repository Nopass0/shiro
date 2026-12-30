from collections import Counter

from bench.voice_cadence_board import board as cadence
from bench.voice_challenge import canonical
from bench.voice_edges_board import SIGNATURE, board
from bench.voice_endings import examples, signature
from bench.voice_groups_board import board as groups
from bench.voice_sync_board import board as sync
from shira.mel_reactions import select


def test_new_voice_edges_board():
    rows = list(board())
    assert signature(rows) == SIGNATURE
    current = {canonical(t) for _, _, t, _ in rows}
    assert len(current) == len(rows) == 100
    assert Counter(g for g, *_ in rows) == {"speech": 64, "reactions": 24, "other": 12}
    assert Counter(select(t, s) for g, s, t, _ in rows if g == "reactions") == {
        "sigh": 12,
        "giggle": 12,
    }
    assert set(Counter(s for g, s, _, _ in rows if g == "speech").values()) == {8}
    for reference in (cadence, groups, sync):
        assert not current.intersection(canonical(t) for _, _, t, _ in reference())
    assert not current.intersection(canonical(t) for _, t, _ in examples())
