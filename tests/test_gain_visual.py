"""Adversarial command/physics logs for the RGB-only jump scheduler."""

import hashlib
import json

import numpy as np
import pytest

from bench.gain_visual_fit import COUNT, FIRST, N, projected, read, stats, wait
from bench.gain_visual_report import (
    FIELDS,
    LOCK,
    METHODS,
    PARTS,
    TRAIN,
    WEIGHTS,
    assess,
    compare,
    conditions,
    prefix,
    signature,
)


def record(*, loss=3):
    start, end, phase, shift, multiplier, orders = conditions(1371909, 0, 2)
    rows = []
    for i in range(75):
        command = 49 if i == 61 else 33
        mask = 49 if i == 65 else 33
        if start <= i < end and (i + phase) % 3 < loss:
            mask &= ~32
        tick = (
            1371909,
            0,
            2,
            loss,
            "Visual",
            start,
            end,
            phase,
            shift,
            multiplier,
            i,
            orders.get(i, 0),
            int(i > 28),
            int(i % 4 == 0),
            command,
            mask,
            -2.25,
            int(i >= 28),
            4 if i == 61 else -1,
            9.7 if i == 61 else -1,
            0.75 if i == 61 else -1,
            int(i >= 28),
            int(i >= 65),
            0,
            0,
            0,
            "WrongGate" if i == 74 else "Running",
        )
        rows.append(dict(zip(FIELDS, tick, strict=True)))
    return rows


def test_acknowledgments_are_not_used_in_visual_arms():
    assert conditions(1371909, 0, 2) == (
        48,
        136,
        2,
        66,
        0.5,
        {16: 1, 62: 2, 115: 3, 131: 1},
    )
    baseline, visual = record(loss=0), record()
    prefix(baseline, visual, same_method=True)
    summary = assess(visual, 0.55)
    assert summary["tokens"] == 2 and summary["switches"] == 1
    assert summary["wait_ticks"] == 4 and summary["forward_turn_launch"] == 1
    assert summary["denied"] == 27 and summary["WrongGate"] == 1
    visual[47]["wait"] = 2
    with pytest.raises(ValueError):
        prefix(baseline, visual, same_method=True)


@pytest.mark.parametrize(
    "i,f,value",
    [
        (0, "fresh", 0),
        (16, "order", 2),
        (27, "mask", 49),
        (28, "next", 0),
        (29, "done", 0),
        (30, "gain", 2),
        (47, "state", "Complete"),
        (50, "mask", 33),
        (54, "yaw", 19.0),
        (57, "eta", 11),
        (61, "risk", 0.25),
        (61, "eta", 3),
        (61, "wait", 8),
        (63, "mask", 17),
        (65, "mask", 1),
        (74, "state", "Running"),
    ],
)
def test_damaged_trace_rejected(i, f, value):
    seq = record()
    seq[i][f] = value
    with pytest.raises(ValueError):
        assess(seq, 0.55)


def test_no_contaminated_training_rows(tmp_path):
    a = np.zeros((2, N + 4))
    a[:, 0] = [FIRST, FIRST + COUNT - 1]
    a[:, 3] = [4.2, 11.4]
    f = tmp_path / "tiny.csv"
    np.savetxt(f, a, delimiter=",")
    assert np.array_equal(read(f), a)
    for bad in (PARTS["dev"][0], PARTS["test"][0], FIRST, FIRST + COUNT):
        a[1, 0] = bad
        np.savetxt(f, a, delimiter=",")
        with pytest.raises(ValueError):
            read(f)


def test_delay_is_bounded_even_at_extreme_predictions():
    assert stats(np.array([5.0, 6.0, 7.0]), 0)["delayed"] == 0
    assert stats(np.array([5.0, 6.0, 7.0]), 2)["delayed"] == 3
    prediction = np.array([[10, 0.4], [9.7, 0.8], [400, 1.0], [-10, 1.0]])
    assert list(wait(prediction, 0.6)) == [0, 4, 8, 0]
    assert list(projected(np.array([0, 6, 16]), 0)) == [False, True, False]
    assert stats(np.array([12, 6]), np.array([6, 6])) == {
        "requests": 2,
        "delayed": 2,
        "cleared": 1,
        "rescued": 1,
        "harm": 1,
    }


def test_paired_ci_clusters_companion_routes():
    sample = {
        (seed, 0, 2, level, m): {"clean": int(seed == 2 and m == "Time")}
        for seed in (1, 2)
        for level in range(4)
        for m in METHODS
    }
    p = compare(sample, "Raw")
    assert p["delta_pp"] == 50 and p["gain"] == 4
    assert p["bootstrap95_pp"] == [0.0, 100.0]


def test_protocol_and_weights():
    assert signature() == json.loads(LOCK.read_bytes())
    blob = WEIGHTS.read_bytes()
    assert len(blob) == 5772 and blob[:4] == b"SVT1"
    assert hashlib.sha256(blob).hexdigest() == json.loads(TRAIN.read_bytes())["sha256"]
    used = set(range(FIRST, FIRST + COUNT))
    for start, count in PARTS.values():
        subset = set(range(start, start + count))
        assert not subset & used
        used.update(subset)


@pytest.mark.parametrize("part", ["dev", "test"])
def test_published_trial_arithmetic(part):
    report = json.loads((LOCK.parent / f"gain-visual-{part}.json").read_bytes())
    assert report["split"] == part
    assert (
        report["signature"]
        == hashlib.sha256(json.dumps(signature(), sort_keys=True).encode()).hexdigest()
    )
    assert report["runs"] == PARTS[part][1] * 16 * len(METHODS)
    assert report["ticks"] == sum(x["ticks"] for x in report["all"].values())
    for arm in METHODS:
        m = report["all"][arm]
        assert m["runs"] == 16 * PARTS[part][1]
        assert m["clean"] <= m.get("Complete", 0)
        assert (
            sum(m.get(k, 0) for k in ("Complete", "WrongGate", "Edge", "Timeout"))
            == m["runs"]
        )
        assert m["contact_runs"] + m["clean"] <= m["runs"]
        assert m["forward_turn_launch"] <= m["jumps"]
        for cuts in ("loss_per_three", "lag_ms"):
            for metric in ("clean", "ticks", "runs", "faults", "views", "tokens"):
                assert sum(
                    ss[arm].get(metric, 0) for ss in report[cuts].values()
                ) == m.get(metric, 0)
        if arm != "Time":
            delta = m["time_vs_this"]
            assert delta["both"] + delta["gain"] == report["all"]["Time"]["clean"]
            assert delta["both"] + delta["loss"] == m["clean"]
            assert (
                sum(delta[n] for n in ("both", "gain", "loss", "neither")) == m["runs"]
            )
