"""Onset scoring, delayed feedback and exact differentiable jump guards."""

import json
import shutil

import numpy as np
import pytest
import torch

from bench import motion_takeoff_dev as dev
from bench import motion_takeoff_fit as fit
from bench import motion_takeoff_jvm as jvm
from bench import motion_takeoff_report as report


@pytest.fixture(scope="module")
def guard(tmp_path_factory):
    if shutil.which("g++") is None:
        pytest.skip("Takeoff CPU training uses g++")
    return fit.kernel(tmp_path_factory.mktemp("marginal"))


def test_analytic_marginals_and_derivatives_include_holds_beyond_cooldown(guard):
    # 4096 request combinations. The long hold overlaps two later cooldown
    # windows. Exact corner probabilities exercise zero factors in derivatives.
    positions = np.array([8, 9, 10, 11, 16, 17, 18, 19, 24, 26, 27, 28])
    count = 1 << len(positions)
    requests = np.zeros((count, 160), dtype=bool)
    requests[:, 8:32] = True
    requests[:, positions] = (
        (np.arange(count)[:, None] >> np.arange(len(positions))) & 1
    ) != 0
    torch.manual_seed(573)
    p = torch.tensor(
        [0.7, 0.8, 1.0, 0.5, 0.5, 0.6, 0.91, 0.0, 0.8, 0.7, 0.7, 0.2],
        requires_grad=True,
    )
    pr = torch.where(
        torch.from_numpy(requests[:, positions]), p.double(), 1 - p.double()
    ).prod(1)
    support = np.ones(160, bool)
    support[[8, 11, 21, 24, 25]] = False
    prop = torch.zeros(1, 160)
    prop[:, 8:32] = 1
    prop[:, positions] = p
    actual = fit.frozen.guard(requests, support)
    expected_down = pr @ torch.from_numpy(actual).double()
    expected_start = pr @ torch.from_numpy(fit.onset(actual)).double()
    launch, held = guard(prop, torch.from_numpy(support[None]).float())
    torch.testing.assert_close(expected_start, launch[0].double(), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(expected_down, held[0].double(), atol=1e-6, rtol=1e-6)
    a, b = torch.randn(2, 160)
    left = torch.autograd.grad((expected_start * a + expected_down * b).sum(), p)[0]
    right = torch.autograd.grad((launch * a + held * b).sum(), p)[0]
    torch.testing.assert_close(left, right, atol=2e-5, rtol=2e-5)


def test_analytic_corners_and_bad_shapes(guard):
    rng = np.random.default_rng(9801)
    x = rng.random((50, 160)) < 0.72
    g = rng.random((50, 160)) < 0.8
    ref = fit.frozen.guard(x, g)
    a, b = guard(torch.from_numpy(x).float(), torch.from_numpy(g).float())
    np.testing.assert_array_equal(a.numpy(), fit.onset(ref))
    np.testing.assert_array_equal(b.numpy(), ref)
    p = torch.zeros(2, 160)
    for bad in (p[:1], p.double(), p + 0.5, p + np.nan):
        with pytest.raises(ValueError):
            guard(p, bad)
    with pytest.raises(ValueError):
        guard(p + 1.1, p)
    with pytest.raises(ValueError):
        guard(p, p.clone().requires_grad_())
    with pytest.raises(ValueError):
        guard(torch.ones(1, 161), torch.ones(1, 161))


def test_no_future_input_no_sensitivity_proxy_or_truth_in_policy():
    z = np.zeros((1, 3, 160), dtype=fit.data.cache.DTYPE)
    z["fresh"][:, :, :] = 17
    z["fresh"][..., 0] = 0
    z["age"][..., 1::2] = 1
    z["fresh"][..., 1::2] = 0
    z["raw"] = np.random.default_rng(11).normal(size=z["raw"].shape)
    raw = dev.WEIGHTS.read_bytes()
    before = dev.apply(z, raw)
    other = z.copy()
    other["raw"][..., 100:, :] = 50
    other["fresh"][..., 100:] = 0
    after = dev.apply(other, raw)
    for i in range(4):
        np.testing.assert_array_equal(before[i][..., :100, :], after[i][..., :100, :])
    q = z.copy()
    q["raw"][..., 1::2, :] = 30
    np.testing.assert_array_equal(dev.apply(q, raw)[3], before[3])
    y = np.zeros((1, 160, 11), dtype="f")
    a, labels_a = fit.examples(z, y, np.ones((1, 160), bool))
    b, labels_b = fit.examples(z, y + 1, np.zeros((1, 160), bool))
    assert not np.array_equal(labels_a, labels_b)
    np.testing.assert_array_equal(a, b)


def test_first_frame_and_single_use_causal_onsets():
    keys = np.zeros((3, 160), dtype="B")
    truth = np.zeros((3, 160, 11), dtype="f")
    keys[0, [0, 10, 12, 20, 25, 159]] = 16
    truth[0, [0, 12, 19, 27], 4] = 1
    truth[1, [0, 1], 4] = 1
    keys[2, [20, 30, 40]] = 16
    truth[2, [20, 31, 42], 4] = 1
    got = report.edges(keys, truth)
    assert got.tolist() == [[5, 3, 1, 0, 0, 2], [0, 0, 0, 0, 0, 0], [3, 3, 1, 1, 1, 1]]
    # Already held through the window boundary is not an observed new start.
    assert report.summary(got)["matched_by_lead"] == [1, 1, 3]
    interval = report.interval(got, got)
    assert interval["causal_start"] == [0, 0, 0]


def test_replay_fails_closed_and_counts_entire_windows():
    live = np.zeros((4, 5, 160), dtype=jvm.RECORD)
    live["age"] = np.tile(jvm.frozen.pulse.schedule(2), (2, 1, 1))
    live["live"] = 31
    live["live"][:, 4, 4:] = 1
    jvm.verify(live[:2])
    y = np.zeros((4, 160, 11), "f")
    y[1:, 25:28, 4] = 1
    result = report.assess(live, live["guard"], y, np.repeat(["a", "b"], 2), [2, 2])
    json.dumps(result)
    assert not result["passed"]
    over = result["results"]["4"]["methods"]["takeoff"]
    assert over["cancelled"] == 4 and over["static"]["jump_onsets"]["target"] == 3
    for field, bit in (("live", 16), ("takeoff", 16), ("takeoff", 1)):
        bad = live[:2].copy()
        bad[field][0, 1, 18] ^= bit
        with pytest.raises(ValueError):
            jvm.verify(bad)
    bad = live[:2].copy()
    bad["guard"][0, 1, 18, 4] = 16
    with pytest.raises(ValueError):
        jvm.verify(bad)


def test_integrity_and_frozen_split():
    data = dev.WEIGHTS.read_bytes()
    values, t = dev.decode(data)
    assert dev.encode(values, t) == data
    for bad in (data + b"x", data + b"abcd", data[:10], b"fail" + data[4:]):
        with pytest.raises(ValueError):
            dev.decode(bad)
    assert report.protocol() == json.loads(report.LOCK.read_bytes())
    assert sum(r["bytes"] for r in report.targets()) < 360_000_000
    summary = json.loads(dev.REPORT.read_bytes())
    assert summary["training"]["human_jump_starts"] == 677
    assert summary["eligible"] > 0 and min(summary["restored_requests"]) > 0


def test_first_prospective_run_keeps_the_failed_decision():
    result = json.loads(report.REPORT.read_bytes())
    assert result["lock"] == report.sha(report.LOCK)
    assert [x["episode"] for x in result["rows"]] == [x["episode"] for x in report.targets()]
    assert result["windows"] * report.TICKS == result["ticks"] == 25_280
    assert result["verified_guards"] == result["ticks"] * 5 * 5 * 2
    assert not result["passed"] and not any(result["checks"].values())
    mixed = result["results"]["mixed"]["methods"]
    ref = mixed["fresh"]["static"]["jump_onsets"]
    current = mixed["takeoff"]["static"]["jump_onsets"]
    assert current["target"] == ref["target"] == 147
    assert sum(ref["matched_by_lead"]) == 27
    assert sum(current["matched_by_lead"]) == 19
    assert current["lead_f1"] < ref["lead_f1"]
    assert result["results"]["4"]["methods"]["takeoff"]["cancelled"] == 158
