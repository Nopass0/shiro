"""Ensure measurements use paired utterances and never expose private material."""

import json
from pathlib import Path

import pytest

from bench.voice_flow_probe import SOURCE, report, statistics


def test_flow_statistics_keep_alignment_and_missing_voices():
    clocks = [(10, None), (11, 2), (90, 160)]
    rows = [
        {
            "scores": {
                "raw": {"x": left, "short": None},
                "copy": {"x": left, "short": None},
                "timed": {"x": left, "short": None},
                "live": {"x": right, "short": 1.0},
            }
        }
        for left, right in clocks
    ]
    result = statistics(rows)
    assert result == statistics(rows)
    assert result["x"]["arms"]["raw"] == {"n": 3, "median": 11.0}
    assert result["x"]["arms"]["live"] == {"n": 2, "median": 81.0}
    change = result["x"]["shifts"]["raw_live"]
    assert change == {"pairs": 2, "median": 30.5, "ci95": [-9.0, 70.0]}
    assert result["short"]["shifts"] == {}
    assert result["short"]["arms"]["raw"] == {"n": 0, "median": None}


def test_flow_rejects_held_out_or_repeated_recordings(tmp_path):
    row = {"j": 12, "g": "train"}
    for bad in [[row, row], [dict(row, g="valid")], [dict(row, g="other")]]:
        with pytest.raises(ValueError, match="unexpected split"):
            report(bad, tmp_path)
    with pytest.raises(ValueError, match="no measurements"):
        statistics([])


def test_published_flow_probe_contains_aggregates_only():
    path = Path("reports/voice_flow_probe.json")
    record = json.loads(path.read_text(encoding="utf8"))
    assert set(record) == {
        "source",
        "version",
        "direct",
        "seed",
        "arms",
        "parts",
        "style",
        "stats",
    }
    assert record["source"] == SOURCE
    assert record["parts"] == {"train": 105, "dev": 23}
    assert sum(record["style"].values()) == 128
    for count in record["stats"].values():
        assert set(count["arms"]) == set(record["arms"])
        for arm in count["arms"].values():
            assert set(arm) == {"n", "median"}
            assert 0 <= arm["n"] <= 128
        for change in count["shifts"].values():
            assert set(change) == {"pairs", "median", "ci95"}
            assert change["ci95"][0] <= change["median"] <= change["ci95"][1]
