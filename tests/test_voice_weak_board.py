from collections import Counter

from bench.voice_cadence_board import board as cadence
from bench.voice_challenge import canonical
from bench.voice_edges_board import board as edges
from bench.voice_endings import examples, signature
from bench.voice_entry_board import board as entry
from bench.voice_final_hour_board import board as previous
from bench.voice_groups_board import board as groups
from bench.voice_reply_board import board as reply
from bench.voice_resonance_board import board as resonance
from bench.voice_switch_board import board as switch
from bench.voice_sync_board import board as sync
from bench.voice_tint_board import board as tint
from bench.voice_velar_board import board as velar
from bench.voice_weak_board import SIGNATURE, board


def test_check_contrast_strings_before_speech():
    prompts = list(board())
    assert signature(prompts) == SIGNATURE
    assert Counter(g for g, *_ in prompts) == {
        "advice": 16,
        "counsel": 24,
        "lamp": 24,
        "near": 20,
        "other": 16,
    }
    unique = {canonical(t) for _, _, t, _ in prompts}
    assert len(unique) == len(prompts)
    for reference in (
        cadence,
        edges,
        entry,
        groups,
        switch,
        sync,
        previous,
        reply,
        velar,
        tint,
        resonance,
    ):
        assert unique.isdisjoint(canonical(t) for _, _, t, _ in reference())
    assert unique.isdisjoint(canonical(t) for _, t, _ in examples())
    assert canonical("Хорошо, без советов. Я слушаю.") not in unique
    assert (
        canonical(
            "Можно иначе. Как насчёт фонаря, который освещает одну-единственную снежинку?"
        )
        not in unique
    )
