"""Checks for the standalone, non-generative measurement and paired review."""

from __future__ import annotations

import copy

import pytest

from bench import conversation_pairs, grounded, grounded_extra, grounded_pairs
from bench.conversation import save


def extra_report():
    rows = []
    for i, scene in enumerate(grounded_extra.user_turns(), 1):
        for k, text in enumerate(scene):
            rows.append(
                {
                    "scene": f"scene-{i:02d}",
                    "turn": k,
                    "command": False,
                    "text": text,
                    "answer": "Готово.",
                    "stream_ok": True,
                    "route": "chat",
                    "length": "short",
                    "tone": "",
                }
            )
    return {
        "rows": rows,
        "sources": {
            key: "sample"
            for key in [
                "router",
                "goals",
                "episodes",
                "affect",
                "memory",
                "llama",
                "draft",
                "dialogue",
            ]
        },
        "model": "one",
        "draft": "two",
        "passes": 2,
        "threads": 1,
        "turn_spacing_s": 6,
        "cases": "sample",
    }


def test_extra_conditions_are_never_given_to_runtime(tmp_path):
    source = tmp_path / "prompts.json"
    save(source, grounded_extra.user_turns())
    turns = [t for s in grounded.get_scenes(source).values() for t in s]
    assert len(turns) == 13
    assert all(not t.require and not t.reject and not t.command for t in turns)
    report = extra_report()
    checked = grounded_extra.evaluate(report)
    assert checked["checked"] == 12
    report["rows"][0]["text"] = "A different prompt"
    with pytest.raises(ValueError):
        grounded_extra.evaluate(report)


def test_extra_conditions_include_stream_and_route(tmp_path):
    before = extra_report()
    after = copy.deepcopy(before)
    for row in (before["rows"][0], after["rows"][0]):
        row["answer"] = "07:16"
    after["rows"][0]["stream_ok"] = False
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    save(a, before)
    save(b, after)
    check = grounded_extra.compare(a, b)
    assert check["before"]["passed"] == check["after"]["passed"] + 1
    after["rows"][0].update(stream_ok=True, route="stop")
    save(b, after)
    assert check["after"] == grounded_extra.compare(a, b)["after"]
    after["draft"] = "different"
    save(b, after)
    with pytest.raises(ValueError):
        grounded_extra.compare(a, b)


def test_masked_transcripts_exclude_runtime_metadata(tmp_path):
    before, after = extra_report(), extra_report()
    for row in after["rows"]:
        row["answer"] = "Другой вариант."
    a, b, d = tmp_path / "a.json", tmp_path / "b.json", tmp_path / "review"
    save(a, before)
    save(b, after)
    grounded_pairs.prepare(a, b, d)
    masked = conversation_pairs.read(d / "pairs.json")
    assert all(
        set(t) == {"A", "B", "command", "text"}
        for turns in masked.values()
        for t in turns
    )
    marks = {
        key: [
            [int(t["A"] == "Другой вариант."), int(t["B"] == "Другой вариант.")]
            for t in turns
        ]
        for key, turns in masked.items()
    }
    save(d / "marks.json", marks)
    results = conversation_pairs.score(d)
    assert results["before_total"] == 0 and results["after_total"] == 13
    after["sources"]["router"] = "changed"
    save(b, after)
    with pytest.raises(ValueError):
        grounded_pairs.prepare(a, b, tmp_path / "other")
