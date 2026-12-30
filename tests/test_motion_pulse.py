"""CPU-only tests of the causal width, calibration, freeze and masks."""

import json

import numpy as np
import pytest

from bench import motion_pulse_cache as cache
from bench import motion_pulse_eval as replay
from bench import motion_pulse_fit as fit


def sample(n):
    m = np.zeros((n, 5, 160), replay.RECORD)
    m["age"] = replay.schedule(n)
    m["live"][:] = 7
    m["live"][:, 4, 4:] = 1
    return m


def test_selection_and_binding():
    spec = replay.protocol()
    assert json.loads(replay.FREEZE.read_bytes()) == spec
    assert sorted(cache.TRAIN) == sorted(r["episode"] for r in cache.known("train"))
    assert len(spec["train"]) == 21 and len(spec["development"]) == 6
    assert {r["fold"] for r in spec["targets"]} == {"test"}
    assert len({(r["group"], r["shard"]) for r in spec["targets"]}) == 6
    rows = replay.seen()
    for field in ("episode", "sha256", "actions_sha256"):
        assert len(rows) == len({r[field] for r in rows})
    train = json.loads(fit.REPORT.read_bytes())
    assert len(train["candidates"]) == 4
    best = train["candidates"][train["selected"]]
    assert best["eligible"]
    assert best["train"]["samples"] == 56176 and best["train"]["weights"] == 4620
    assert best["train"]["optimizer_state_bytes"] < 12000
    assert train["sha256"] == spec["weights"]
    assert np.all(np.asarray(best["best"])[:, 6:] < np.asarray(best["base"])[:, 6:])
    parity = json.loads(replay.CHECK.read_bytes())
    assert parity["scheduled_ticks"] == 28000 and parity["changed"] > 0
    assert parity["unequal"] == 0


def test_binary_strict():
    raw = fit.WEIGHTS.read_bytes()
    assert fit.encode(*fit.decode(raw)) == raw
    for b in (raw[4:], raw[:-4], raw + b"extra", raw[:4] + b"\xff" * 4 + raw[8:]):
        with pytest.raises(ValueError):
            fit.decode(b)


def test_history_is_causal_and_ignores_hidden_frames():
    z = np.zeros((1, 1, 160), cache.DTYPE)
    z["age"][0, 0, :5] = [0, 1, 2, 3, 0]
    z["raw"][0, 0, :, 0] = np.arange(1, 161)
    z["camera"][0, 0, 4:, 1] = 1
    x, active, *_ = fit.implementation(z)
    index = [0, 43, 86, 129, 130]
    np.testing.assert_allclose(x[0, 0, 4, index], [5, 1, 0.25, 4, 0.4])
    np.testing.assert_allclose(x[0, 0, 5, index], [6, 5, 1.4375, 1, 0.5])
    assert active[0, 0, 4] and not active[0, 0, 10:].any()
    z["raw"][0, 0, 5:] = 200
    z["raw"][0, 0, 1:4] = -200
    np.testing.assert_allclose(fit.implementation(z)[0][0, 0, 4], x[0, 0, 4])


def test_change_domain_all_legal_inputs():
    m = np.arange(128, dtype=np.uint8)
    m = m[
        ((m & 3) != 3)
        & ((m & 12) != 12)
        & (((m & 32) == 0) | (((m & 1) != 0) & ((m & 64) == 0)))
    ]
    k = fit.bits(np.repeat(m, 3))
    turn = np.tile([-1, 0, 1], len(m))
    valid = (np.abs(turn) + k[:, 0] + k[:, 4]) > 0
    p = np.ones((len(k), 12), dtype="f")
    _, costs = fit.decode(fit.WEIGHTS.read_bytes())
    for flag in (False, True):
        out, yaw = fit.decisions((valid & flag, k, turn, p), costs)
        assert np.array_equal(yaw, turn)
        assert np.all(out[~valid] == k[~valid])
        assert np.all(out[:, [1, 2, 3, 6]] == k[:, [1, 2, 3, 6]])
        assert not (out[:, 0] * out[:, 1]).any()
        assert not ((out[:, 5] > 0) & (out[:, 0] == 0)).any()
        if flag:
            assert (out[:, 0] > k[:, 0]).any() and (out[:, 4] > k[:, 4]).any()
        else:
            assert np.array_equal(out, k)


def test_replays_preserve_cancelled_ticks_and_actor():
    data = [sample(3), sample(4)]
    truth = [np.zeros((len(v), 160, 11), "f") for v in data]
    rates = replay.evaluate(data, truth, np.repeat(["A", "B"], [3, 4]))
    assert rates["4"]["cancel_pass"]
    assert rates["4"]["pulse"]["cancelled"] == 7
    assert rates["4"]["pulse"]["idle"] == [0, 7 * 160]
    assert rates["4"]["pulse"]["latency"]["all"]["n"] == 3 * 4
    assert all(rates[k]["pass"] is False for k in fit.BASE)
    for row in rates.values():
        assert row["pulse"]["fully_idle_ticks"] == 7 * 160
        assert row["pulse"]["grounded_guard"]["idle"] == [0, 7 * 160]
        assert row["paired"]["triple"] == [0.0, 0.0, 0.0]


@pytest.mark.parametrize(
    "field,rate,tick,value",
    [
        ("live", 4, 4, 7),
        ("live", 3, 20, 3),
        ("base", 1, 1, 128),
        ("fresh", 1, 1, 1),
        ("pulse", 1, 1, 1),
        ("pulse", 1, 2, 3),
        ("ns", 1, 2, -1),
        ("age", 2, 1, 0),
        ("camera", 2, 1, 2),
        ("guard", 0, 2, 16),
    ],
)
def test_disallow_invalid_records(field, rate, tick, value):
    z = sample(1)
    replay.verify(z)
    z[field][0, rate, tick] = value
    with pytest.raises(ValueError):
        replay.verify(z)


def test_no_extra_controls():
    z = sample(1)
    z["camera"][0, 1, 2, 1] = 0.74
    z["pulse"][0, 1, 2] = 1
    z["guard"][0, 1, 2, 2] = 1
    with pytest.raises(ValueError, match="new key"):
        replay.verify(z)
    z["camera"][0, 1, 2, 1] = 0.75
    replay.verify(z)
    z["pulse"][0, 1, 2] = 5
    z["guard"][0, 1, 2, 2] = 5
    with pytest.raises(ValueError, match="unrelated"):
        replay.verify(z)


def test_held_results_include_degradation_after_jump_guard():
    summary = json.loads(replay.RESULT.read_bytes())
    assert replay.sha(replay.FREEZE) == summary["freeze"]
    assert summary["primary_pass"] and summary["windows"] == 185
    assert summary["ticks"] == 29600
    assert [r["episode"] for r in summary["rows"]] == [
        r["episode"] for r in replay.targets()
    ]
    rates = summary["rates"]
    assert rates["20"]["changes"] == 0
    assert rates["4"]["pulse"]["cancelled"] == 185
    assert rates["4"]["cancel_pass"]
    for rate in fit.BASE:
        r = rates[rate]
        assert r["pass"] and r["paired"]["idle_rate"][-1] < 0
        a, b = r["pulse"], r["fresh"]
        assert a["idle_w"] < b["idle_w"] and a["idle_jump"] < b["idle_jump"]
        assert a["ticks"] == b["ticks"] == 29600
        assert a["triple"][0] > b["triple"][0]
        ga = a["grounded_guard"]["triple"][0]
        gb = b["grounded_guard"]["triple"][0]
        assert (ga > gb) if rate == "5" else (ga < gb)
