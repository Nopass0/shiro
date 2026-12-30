"""Контроль независимости парной проверки и обычных ошибок измерения."""

import pytest

from bench.office_catalog_pairs import inputs
from bench.office_catalog_scores import compare, count, sign_test


def test_pair_prompts_and_names():
    examples = list(inputs())
    assert len(examples) == 128
    for former, later in zip(examples[::2], examples[1::2], strict=True):
        assert former["names"] == later["names"]
        assert former["mode"] == later["mode"]
        assert former["expected"] == later["expected"]
        assert former["seed"] == later["seed"]
        assert former["pcm"] != later["pcm"]
        assert len(set(former["names"])) == len(former["names"])
        assert {former["variant"], later["variant"]} == {"full", "short"}
        if former["expected"]:
            assert former["expected"][0] in former["names"]
    # Первая фраза встречается и в списке, где нет нужной таблицы.
    assert len({d["text"] for d in examples}) == len(examples) - 2
    assert len({(d["text"], tuple(d["names"])) for d in examples}) == len(examples)


def test_definitions():
    expected = ["Утро.eml", "Сверь сумму"]
    rows = [
        {"expected": expected, "read": expected},
        {"expected": expected, "read": ["Утро.csv", "Сверь сумму"]},
        {"expected": expected, "read": None},
        {"expected": None, "read": None},
        {"expected": None, "read": expected},
    ]
    assert set(count(rows, "read").values()) == {1}
    assert sign_test(0, 0) == sign_test(1, 1) == 1
    assert sign_test(1, 7) == sign_test(7, 1) == pytest.approx(18 / 256, abs=1e-6)


def test_pair_disagreement_and_no_average_across_unrelated_files():
    cases = []
    for row in list(inputs())[:8]:
        expected = row["expected"]
        ok = row["index"] == 0 or row["index"] == (1 if row["variant"] == "full" else 2)
        cases.append(
            {
                **row,
                "accepted": True,
                "heard": [row["text"]],
                "sound": row["text"],
                "control": row["text"],
                "control_baseline": expected,
                "control_extended": expected,
                "sound_baseline": expected if ok else None,
                "sound_extended": expected if ok else None,
                "duration_ms": 88,
                "asr_ms": 17,
            }
        )
    result = compare(cases)
    assert set(result["paired_valid"].values()) == {1}
    assert result["paired_sign_two_sided"] == 1
    cases[0]["names"] = ["Рассвет.csv"]
    with pytest.raises(ValueError, match="не совпали"):
        compare(cases)
