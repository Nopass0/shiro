from collections import Counter

from bench.voice_cadence_board import board as cadence
from bench.voice_challenge import canonical
from bench.voice_edges_board import board as edges
from bench.voice_endings import examples, signature
from bench.voice_entry_board import board as entry
from bench.voice_groups_board import board as groups
from bench.voice_switch_board import SIGNATURE, board
from bench.voice_sync_board import board as sync
from shira.mel_reactions import select


def test_switch_board_fixed_before_evaluation():
    prompts = list(board())
    assert signature(prompts) == SIGNATURE
    assert len(prompts) == 136
    assert Counter(g for g, *_ in prompts) == {
        "initial": 24,
        "send": 16,
        "singular": 16,
        "mixed": 16,
        "other": 16,
        "sigh": 20,
        "giggle": 20,
        "quoted": 8,
    }
    names = {canonical(t) for _, _, t, _ in prompts}
    assert len(names) == len(prompts)
    for reference in (cadence, groups, sync, edges, entry):
        assert not names.intersection(canonical(t) for _, _, t, _ in reference())
    assert not names.intersection(canonical(t) for _, t, _ in examples())
    for g, s, t, _ in prompts:
        reaction = select(t, s)
        if g in ("sigh", "giggle"):
            assert reaction == g
        else:
            assert reaction is None
