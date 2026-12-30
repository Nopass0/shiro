"""Eligibility, timeouts and denominator checks. No game assets or network."""

import json

import numpy as np
import pytest

from bench.motion_fresh import (
    LOCK,
    RATES,
    REC,
    TICKS,
    evaluate,
    expected,
    protocol,
    targets,
    verify,
)


def sample(n):
    r = np.zeros((n, len(RATES), TICKS), REC)
    r["age"] = expected(n)
    r["live"][:] = 3
    r["live"][:, list(RATES).index("4"), 4:] = 1
    return r


def test_new_sources_and_cohorts():
    assert protocol() == json.loads(LOCK.read_bytes())
    assert len(targets()) == 4
    assert len({r["group"] for r in targets().values()}) == 3
    assert len({(r["group"], r["shard"]) for r in targets().values()}) == 4
    assert max(r["bytes"] for r in targets().values()) < 110_000_000


def test_phase_resets_and_early_cancellation_uses_full_denominator():
    data = [sample(3), sample(4)]
    truth = [np.zeros((k, TICKS, 11), "f") for k in (3, 4)]
    report = evaluate(data, truth, np.repeat(["A", "B"], [3, 4]))
    assert report["4"]["cancel_pass"]
    assert report["4"]["fresh"]["cancelled_ticks"] == 7 * (TICKS - 4)
    assert report["4"]["fresh"]["ticks"] == 7 * TICKS
    for name, row in report.items():
        assert row["scheduled_hz"] == row["distinct_hz"]
        assert row["fresh"]["idle"] == [0, 7 * TICKS]
        assert row["base"]["latency"]["all"]["n"] == 3 * TICKS
        if name != "4":
            assert row["fresh"]["latency"]["all"]["n"] == 3 * TICKS


@pytest.mark.parametrize(
    "key,index,value",
    [
        ("age", 1, 0),
        ("fresh", 1, 1),
        ("camera", 1, 2.0),
        ("base", 2, 128),
        ("live", 1, 1),
        ("fresh", 0, 16),
        ("camera", 0, 1.0),
        ("ns", 4, -1),
        ("look", 4, float("nan")),
    ],
)
def test_invalid_replay(key, index, value):
    z = sample(1)
    verify(z)
    z[key][0, 6, index] = value
    with pytest.raises(ValueError):
        verify(z)


def test_slow_stream_must_stop():
    z = sample(3)
    z["live"][:, 7, 4:] = 3
    with pytest.raises(ValueError, match="late stop"):
        verify(z)


def test_independent_recordings_fresh_keeps_failed_modes_in_report():
    from bench.motion_fresh import REPORT, sha

    data = json.loads(REPORT.read_bytes())
    assert sha(LOCK) == data["locked"] and not data["primary_pass"]
    assert data["ticks"] == 16480 and data["windows"] == 103
    assert [r["episode"] for r in data["rows"]] == list(targets())
    rates = data["rates"]
    assert (
        rates["4"]["cancel_pass"] and rates["4"]["fresh"]["cancelled_segments"] == 103
    )
    assert [k for k, r in rates.items() if r.get("pass")] == [
        "13.33",
        "8",
        "6.67",
        "5",
        "mixed",
    ]
    assert [k for k, r in rates.items() if r.get("pass") is False] == ["16", "10"]
    assert rates["5"]["fresh"]["triple"][1:] == [38, 308, 373]
    assert rates["5"]["fresh"]["idle"] == [377, 5637]
    for row in rates.values():
        for arm in ("base", "fresh"):
            m = row[arm]
            assert (
                m["ticks"] == 16480 and m["idle"][1] == 5637 and m["triple"][3] == 373
            )
