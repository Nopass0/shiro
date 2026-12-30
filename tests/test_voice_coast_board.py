from collections import Counter

from bench.voice_air_board import board as air
from bench.voice_anchors_board import board as anchors
from bench.voice_cadence_board import board as cadence
from bench.voice_carry_board import board as carry
from bench.voice_challenge import canonical
from bench.voice_coast_board import SIGNATURE, board
from bench.voice_contact_board import board as contact
from bench.voice_contacts_live_board import board as live
from bench.voice_edges_board import board as edges
from bench.voice_endings import examples, signature
from bench.voice_entry_board import board as entry
from bench.voice_final_hour_board import board as previous
from bench.voice_flow_questions_board import board as questions
from bench.voice_gaps_board import board as gaps
from bench.voice_groups_board import board as groups
from bench.voice_pickup_board import board as pickup
from bench.voice_reply_board import board as reply
from bench.voice_resonance_board import board as resonance
from bench.voice_rise_board import board as rise
from bench.voice_switch_board import board as switch
from bench.voice_sync_board import board as sync
from bench.voice_tint_board import board as tint
from bench.voice_velar_board import board as velar
from bench.voice_weak_board import board as weak


def test_new_coast_speech_split():
    prompts = list(board())
    assert signature(prompts) == SIGNATURE
    assert Counter(g for g, *_ in prompts) == {
        "vowel": 24,
        "pair": 24,
        "liquid": 24,
        "stop": 24,
        "other": 16,
    }
    unique = {canonical(t) for _, _, t, _ in prompts}
    assert len(unique) == len(prompts)
    for reference in (
        carry,
        gaps,
        air,
        rise,
        questions,
        live,
        pickup,
        contact,
        anchors,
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
        weak,
    ):
        assert unique.isdisjoint(canonical(t) for _, _, t, _ in reference())
    assert unique.isdisjoint(canonical(t) for _, t, _ in examples())
