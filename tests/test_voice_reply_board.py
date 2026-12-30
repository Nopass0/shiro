from collections import Counter

from bench.voice_cadence_board import board as cadence
from bench.voice_challenge import canonical
from bench.voice_edges_board import board as edges
from bench.voice_endings import examples, signature
from bench.voice_entry_board import board as entry
from bench.voice_final_hour_board import board as previous
from bench.voice_groups import alternatives
from bench.voice_groups_board import board as groups
from bench.voice_reply_board import SIGNATURE, board
from bench.voice_switch_board import board as switch
from bench.voice_sync_board import board as sync
from shira.language import clean


def test_check_contrast_strings_before_speech():
    prompts = list(board())
    assert signature(prompts) == SIGNATURE
    assert Counter(g for g, *_ in prompts) == {
        "initial": 12,
        "send": 12,
        "singular": 12,
        "time": 24,
        "connected": 16,
        "other": 8,
    }
    unique = {canonical(t) for _, _, t, _ in prompts}
    assert len(unique) == len(prompts)
    for reference in (cadence, edges, entry, groups, switch, sync, previous):
        assert unique.isdisjoint(canonical(t) for _, _, t, _ in reference())
    assert unique.isdisjoint(canonical(t) for _, t, _ in examples())
    for g, _, text, _ in prompts:
        if g == "connected":
            assert alternatives("time", clean(text))
        elif g != "other":
            assert alternatives(g, clean(text))
        if g == "time":
            assert clean(text).endswith(" в восемь")
