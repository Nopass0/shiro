"""Selective diagnostics never receive the answer via observation fields."""

from collections import Counter

import numpy as np

from bench.work_confidence import monetary_limit, probes, summarize, support
from shira.work_meaning import ROLE
from shira.work_transfer import LABELS, TOPICS, WIDTH


def test_controls_have_unique_paragraphs_and_permitted_choices():
    count = Counter()
    seen = set()
    for family, stage, obs, target in probes():
        assert set(obs) == {"ok", "task", "facts", "status", "candidates"}
        sources = {**obs["facts"], "task": obs["task"]}
        assert [name for name, value in sources.items() if value] == [ROLE[stage]]
        key = (stage, sources[ROLE[stage]])
        assert key not in seen
        seen.add(key)
        offered = [item["id"] for item in obs["candidates"]]
        assert len(offered) > 1
        assert all(item.startswith(f"sheet.{stage}.") for item in offered)
        if family in ("missing", "incompatible"):
            assert target is None
        else:
            assert target in offered
        count[family] += 1
    assert count == {
        "contrast": 510,
        "numbers": 528,
        "missing": 330,
        "incompatible": 340,
        "with_limit": 84,
    }


def test_nonanswers_never_count_as_selections_and_boundary_is_inclusive():
    summary = summarize([(False, 0.65), (True, 0.99), (True, 0.0)])
    assert summary["examples"] == 3
    at = summary["thresholds"]
    assert at["0.65"] == {"accepted": 2, "wrong": 1, "risk_given_acceptance": 0.5}
    assert at["0.99"]["accepted"] == 1
    assert at["0.999"]["risk_given_acceptance"] is None


def test_monetary_tolerance_is_distinct_from_direction():
    line = "предел расхождения в суммах 3,05 рубля"
    assert monetary_limit("trigger", line)
    assert not monetary_limit("offer", line)
    assert not monetary_limit("trigger", line + " только для переплаты")
    assert not monetary_limit("trigger", line + " или 4,15 рубля")
    assert not monetary_limit("trigger", "отклонение по знаку в обе стороны")


def test_diagnostic_conflict_filters_mark_opposite_independent_requests():
    class Sentences:
        def _reader_output(self, units):
            rows = np.zeros((len(units), WIDTH), dtype=np.float32)
            rows[:, len(LABELS) + 1 + TOPICS.index("revision")] = 5
            for i, (s, _) in enumerate(units):
                label = "revision.last" if "поздн" in s else "revision.first"
                rows[i, LABELS.index(label)] = 5
            return rows

        def _score(self, stage, s):
            if "поздн" in s:
                return "semantic", {"first": 0, "last": 8}
            return "semantic", {"first": 8, "last": 0}

    source = "Возьми самую раннюю версию."
    obs = {"facts": {"letter": source}}
    guards = {"topic_conflict", "independent_conflict", "no_disagreement"}
    model = Sentences()
    for other, expected in [(source, guards), ("Нужна более поздняя версия.", set())]:
        obs["facts"]["letter"] = source + "\n" + other
        result = support(model, "revision", obs, "sheet.revision.first")
        assert result & guards == expected
        assert "deployed" in result
