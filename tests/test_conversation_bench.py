"""Invariants for the benchmark. No model files or generated outputs required."""

from __future__ import annotations

import json

import pytest

from bench.conversation import blind, check, save
from bench.conversation_cases import DEV, TRANSFER, Turn
from bench.conversation_pairs import prepare, score


def sample(version):
    rows = []
    for i, (scene, steps) in enumerate(TRANSFER.items()):
        for j, t in enumerate(steps):
            rows.append(
                {
                    "scene": scene,
                    "turn": j,
                    "text": t.text,
                    "answer": version + str(i + j),
                    "command": t.command,
                }
            )
    return {
        "rows": rows,
        "scenarios": "script-v1",
        "split": "transfer",
        "worker": "test",
        "model_sha": "demo",
        "draft": "demo",
        "threads": 1,
        "passes": 2,
    }


def test_distinct_conversations_and_masked_scene_order():
    assert {x.text for scene in DEV.values() for x in scene}.isdisjoint(
        x.text for scene in TRANSFER.values() for x in scene
    )
    a, b = sample("X"), sample("Y")
    pairs, swapped = blind(a, b, 17)
    for scene, turns in pairs.items():
        assert all(t["A"].startswith("Y" if swapped[scene] else "X") for t in turns)
    b["rows"][1]["text"] = "Другая реплика"
    with pytest.raises(ValueError):
        blind(a, b, 17)


def test_validated_review(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    save(a, sample("X"))
    save(b, sample("Y"))
    folder = tmp_path / "blind"
    prepare(a, b, folder)
    with pytest.raises(ValueError):
        score(folder)
    cards = json.loads((folder / "pairs.json").read_text("utf8"))
    save(
        folder / "marks.json",
        {
            scene: [
                None if t["command"] else [0, 2] if t["A"].startswith("X") else [2, 0]
                for t in turns
            ]
            for scene, turns in cards.items()
        },
    )
    result = score(folder)
    assert result["turns"] == result["after_better"] == 41
    assert result["after_total"] == 82 and result["before_total"] == 0
    save(folder / "pairs.json", {})
    with pytest.raises(ValueError):
        score(folder)


def test_narrow_signals_do_not_claim_overall_quality():
    assert check(Turn("Неформальный диалог"), "любой ответ") is None
    t = Turn("Какого цвета?", ("зелен",), ("красн",), 2)
    assert check(t, "Зелёный.")
    assert not check(t, "Зелёный или красный.")
    assert not check(t, "")
