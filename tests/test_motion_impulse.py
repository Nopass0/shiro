"""Mechanical limits and temporal separation for the jump experiment."""

import itertools
import json

import numpy as np
import pytest

from bench import motion_impulse_cache as source
from bench import motion_impulse_fit as fit


def test_altitude_is_a_per_window_sensitivity_probe():
    y = np.zeros(2 * fit.N + 13)
    y[6:9] = [0.30, 0.58, 0.77]
    y[fit.N :] = 1
    raw = b"\n".join(json.dumps({"pose": {"y": val}}).encode() for val in y)
    support = source.support(raw, len(y))
    assert support.shape == (2, fit.N)
    assert set(np.flatnonzero(~support[0])) == set(range(6, 10))
    assert support[1].all()
    with pytest.raises(ValueError):
        source.support(raw, 2 * fit.N)


def test_jump_guard_preserves_held_keys_and_requires_space_between_edges():
    k = np.zeros((2, fit.N), dtype=bool)
    k[0, :14] = True
    k[0, 15:19] = True
    k[1, 8::2] = True
    stable = np.ones_like(k)
    stable[0, 9:11] = False
    stable[1, 8:30] = False
    r = fit.guard(k, stable)
    assert set(np.flatnonzero(r[0])) == {*range(8, 14), 17, 18}
    assert list(np.flatnonzero(r[1])) == list(range(30, fit.N, 10))
    assert not (r & ~k).any()
    with pytest.raises(ValueError):
        fit.guard(k[:, :-1], stable)


def test_dynamic_program_matches_finite_brute_force():
    reward = np.zeros((2, fit.N), "f")
    positions = [8, 14, 17, 22, 28, 33, 150, 154, 159]
    reward[0, positions] = [1, 0.7, 1, -4, 2, 1, 2, 3, 3]
    reward[1] = -reward[0]
    candidates = reward != 0
    margin, value = fit.choice(reward, candidates)
    valid = [
        seq
        for n in range(1, len(positions) + 1)
        for seq in itertools.combinations(positions, n)
        if all(b - a >= fit.WAIT for a, b in itertools.pairwise(seq))
    ]
    for i, score in enumerate(reward):
        assert value[i] == max(sum(score[list(seq)]) for seq in valid)
        chosen = []
        for t in positions:
            if margin[i, t] > 0 and (not chosen or t - chosen[-1] >= fit.WAIT):
                chosen.append(t)
        assert sum(score[chosen]) == value[i]
    assert margin[0, 8] > 0 and margin[0, 14] < 0
    with pytest.raises(ValueError):
        fit.choice(reward[:, :-1], candidates)


def test_impulse_veto_causality_and_freeze():
    from bench import motion_impulse_dev as dev

    z = np.zeros((3, 2, fit.N), dtype=source.cache.DTYPE)
    z[:, 0, 1::2]["age"] = 1
    z[:, 1, 1:4]["age"] = np.arange(1, 4)
    z[:, 1, 4:]["age"] = -1
    z[:, 0, 2::2]["fresh"] = 17
    z[:, 0, 2::2]["camera"][..., 1] = 1.25
    rng = np.random.default_rng(20)
    z["raw"][:, 0, 2::2] = rng.uniform(-1, 1, (3, 79, 35))
    source.cache.check(
        np.concatenate([z, z[:, [1, 1, 1]]], axis=1, dtype=source.cache.DTYPE)
    )
    model = dev.OUTPUT.read_bytes()
    raw, pulse, revised, turn = dev.apply(z, model)
    changed = revised != pulse
    assert not changed[..., :8, :].any()
    assert (pulse >= revised).all()
    assert not changed[..., [0, 1, 2, 3, 5, 6]].any()
    assert not revised[:, 1].any()
    assert not revised[z["age"] != 0].any()
    assert not turn[:, 1].any()
    z["raw"][:, 0, 84::2] *= -5
    z["fresh"][:, 0, 84::2] = 0
    for a, b in zip((raw, pulse, revised, turn), dev.apply(z, model), strict=True):
        assert np.array_equal(a[:, :, :84], b[:, :, :84])


def test_weights_bound_to_training_and_validation():
    from bench import motion_impulse_dev as dev

    model = dev.OUTPUT.read_bytes()
    cfg = json.loads(dev.DEVELOPMENT.read_bytes())
    assert cfg["sha256"] == source.cache.sha(model)
    assert cfg["pulse"] == source.cache.sha(fit.BASE)
    assert cfg["bytes"] == len(model) == 15796
    params, config = dev.decode(model)
    assert dev.encode(params, config) == model
    assert sum(p.size for p in params[2:]) == 3654
    for invalid in [
        model[:-1],
        model + bytes(4),
        b"FAIL" + model[4:],
        model[:-4] + bytes([255] * 4),
    ]:
        with pytest.raises(ValueError):
            dev.decode(invalid)
    m = cfg["measurements"]
    for new, old in zip(m["impulse"][0], m["fresh"][0], strict=True):
        assert new[0] >= old[0] and new[1] > old[1] and new[2] <= old[2]


def test_unseen_archives_and_verified_guard():
    from bench import motion_impulse_report as study

    assert study.protocol() == json.loads(study.LOCK.read_bytes())
    assert len(study.targets()) == 5
    assert sum(r["bytes"] for r in study.targets()) < 330_000_000
    check = json.loads(study.jvm.PARITY.read_bytes())
    assert check["scheduled"] == 28000 and check["veto"] > 0 and check["errors"] == 0
    assert check["static_guard_masks"] == check["stable_guard_masks"] == 112000


def test_primary_outcome_counts_cancelled_ticks():
    from bench import motion_impulse_report as study

    jvm = study.jvm
    live = np.zeros((4, 5, fit.N), dtype=jvm.RECORD)
    live["age"] = np.tile(jvm.pulse.schedule(2), (2, 1, 1))
    live["live"] = 15
    live["live"][:, 4, 4:] = 1
    jvm.verify(live[:2])
    jvm.verify(live[2:])
    y = np.zeros((4, fit.N, 11), "f")
    y[1:, :, 0] = 1
    y[1:, 30:35, 4] = 1
    y[1:, 30:35, 10] = 3
    ids = np.repeat(["a", "b"], 2)
    out = study.assess(live, live["guard"], y, ids, [2, 2])
    json.dumps(out)
    assert not out["passed"]
    method = out["results"]["4"]["methods"]["impulse"]
    assert method["cancelled"] == 4 and method["static"]["triple"][3] == 15
    invalid = live.copy()
    invalid["impulse"][0, 1, 16] = 16
    with pytest.raises(ValueError):
        jvm.verify(invalid[:2])
    invalid = live.copy()
    invalid["guard"][0, 1, 16, -1] = 16
    with pytest.raises(ValueError):
        jvm.verify(invalid[:2])


def test_oracle_bound_matches_exhaustive_veto_with_held_actions():
    from bench import motion_impulse_ceiling as study

    rng = np.random.default_rng(9017)
    for _ in range(20):
        enabled = np.zeros((2, fit.N), bool)
        enabled[:, [4, 6, 8, 9, 10, 11, 14, 17, 18, 19, 21, 22, 23, 30, 31]] = True
        exposed = np.zeros_like(enabled)
        exposed[0, [8, 9, 11, 14, 17]] = True
        exposed[1, [8, 9, 17, 21]] = True
        pred, truth, ground = rng.integers(0, 2, (3, *enabled.shape)).astype(bool)
        actual = pred & truth
        computed = study.ceiling(enabled, exposed, actual, pred, ground, truth)
        n = int(exposed.sum())
        gate = np.tile(enabled, (1 << n, 1, 1))
        gate[:, exposed] = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
        emit = fit.guard(gate, ground)
        n_true = (emit & actual).sum((1, 2))
        n_pred = (emit & pred).sum((1, 2))
        target = 2 * n_true / (n_pred + truth.sum())
        assert computed[0] == round(float(target.max()), 6)


def test_oracle_handles_all_missed_and_no_eligible_ticks():
    from bench import motion_impulse_ceiling as study

    seen = np.zeros((3, fit.N), bool)
    assert study.ceiling(seen, seen, seen, seen, ~seen, ~seen) == [0.0, 0, 0, 480]
    assert study.ceiling(seen, seen, seen, seen, ~seen, seen) == [0.0, 0, 0, 0]


def test_report_includes_first_failure_and_exact_oracle_comparison():
    from pathlib import Path

    from bench import motion_impulse_report as study

    held = json.loads(study.REPORT.read_bytes())
    bounds = json.loads(Path("reports/motion-impulse-ceiling.json").read_bytes())
    assert held["lock"] == study.sha(study.LOCK)
    assert bounds["report"] == study.sha(study.REPORT)
    assert held["verified_guards"] == held["ticks"] * 5 * 4 * 2 == 908800
    assert not held["passed"] and held["checks"] == {"static": False, "stable": True}
    assert not held["results"]["10"]["static"]["checks"]["idle_jump"]
    assert held["results"]["4"]["methods"]["impulse"]["cancelled"] == held["windows"]
    for rate, item in held["results"].items():
        method = item["methods"]["impulse"]
        limit = bounds["stages"][rate]
        counts = [
            limit[k]
            for k in (
                "human",
                "scheduled",
                "observed",
                "signed_turn",
                "forward_turn",
                "jump_requested",
            )
        ]
        assert counts == sorted(counts, reverse=True)
        for support in study.SUPPORT:
            assert limit[support][0] + 1e-5 >= method[support]["triple"][0]
            assert limit[support][1] <= limit["jump_requested"]
