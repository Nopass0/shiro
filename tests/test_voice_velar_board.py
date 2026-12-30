import re
from collections import Counter

from bench.voice_cadence_board import board as cadence
from bench.voice_challenge import canonical
from bench.voice_edges_board import board as edges
from bench.voice_endings import examples, signature
from bench.voice_entry_board import board as entry
from bench.voice_final_hour_board import board as hour
from bench.voice_groups_board import board as groups
from bench.voice_switch_board import board as switch
from bench.voice_sync_board import board as sync
from bench.voice_velar_board import SIGNATURE, board
from shira.language import clean


def test_velar_board_precedes_measurement():
    rows = list(board())
    assert signature(rows) == SIGNATURE
    assert Counter(k for k, *_ in rows) == {
        "wait": 24,
        "race": 24,
        "transfer_go": 24,
        "other": 16,
    }
    names = {canonical(t) for _, _, t, _ in rows}
    assert len(names) == len(rows)
    for reference in (cadence, edges, entry, groups, hour, switch, sync):
        assert names.isdisjoint(canonical(t) for _, _, t, _ in reference())
    assert names.isdisjoint(canonical(t) for _, t, _ in examples())
    pattern = {
        "wait": r"\bпогоди\b",
        "race": r"\bгон(?:к[ауеи]|кой|ках|ками)\b",
        "transfer_go": r"\bго[а-я]{2,}\b",
    }
    for k, _, t, _ in rows:
        if k in pattern:
            assert re.search(pattern[k], clean(t))
        elif "\u0301" not in t:
            assert not re.search(pattern["wait"] + "|" + pattern["race"], clean(t))
