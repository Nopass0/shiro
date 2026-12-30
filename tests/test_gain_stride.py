"""Tiny replay doubles catch too-early actions and accidental leakage."""

import hashlib
import json

import numpy as np
import pytest

from bench.gain_stride_fit import COUNT, FIRST, N, read
from bench.gain_stride_report import (
    FIELDS,
    LOCK,
    PARTS,
    ROOT,
    TEST,
    WEIGHTS,
    changes,
    mix,
    paired,
    schedule,
    signature,
    verify,
)


def record():
    shift, slow, normal = changes(1371909)
    rows = []
    for i in range(79):
        order = int(i == 19)
        done = int(i >= 34)
        tick = (
            1371909,
            0,
            2,
            "Learned",
            0.5,
            i,
            order,
            shift,
            slow,
            normal,
            int(i % 4 == 0),
            int(i >= 35),
            done,
            49 if i == 62 else 33,
            33 if i < slow else 17 if i == 68 else 1,
            1.1,
            int(i >= 68),
            0,
            0,
            0,
            0,
            done,
            "WrongGate" if i == 78 else "Running",
        )
        rows.append(dict(zip(FIELDS, tick, strict=True)))
    return rows


def test_read_target_only_from_distinct_training_routes(tmp_path):
    raw = np.zeros((2, N + 4))
    raw[:, 0] = [FIRST, FIRST + 12]
    raw[:, 3] = [10, 12]
    file = tmp_path / "cases.csv"
    np.savetxt(file, raw, delimiter=",")
    assert np.array_equal(raw, read(file))
    raw[1, 0] = PARTS["test"][0]
    np.savetxt(file, raw, delimiter=",")
    with pytest.raises(ValueError):
        read(file)


def test_trigger_uses_only_confirmed_denials():
    assert changes(1371909) == (54, 58, 111)
    assert mix(0) == mix(2**32)
    score = verify(record())
    assert score["adapter_requests"] == 1 and score["wait_ticks"] == 6
    assert score["walk_launch"] == 1 and score["sprint_turn_launch"] == 0
    assert score["tokens"] == score["switches"] == 1 and not score["clean"]


@pytest.mark.parametrize(
    "i,k,bad",
    [
        (19, "order", 0),
        (20, "fresh", 0),
        (27, "mask", 49),
        (34, "next", 0),
        (39, "state", "Complete"),
        (42, "tick", 19),
        (59, "mask", 33),
        (62, "slow", 72),
        (68, "mask", 1),
        (68, "jumps", 3),
        (70, "yaw", 15),
        (78, "state", "Running"),
    ],
)
def test_reject_invalid_trace(i, k, bad):
    rows = record()
    rows[i][k] = bad
    with pytest.raises(ValueError):
        verify(rows)


def test_bootstrap_uses_one_cluster_per_course():
    sample = {
        k: ({"clean": int(k[3] == "Learned" and k[0] != 1)}, None)
        for k in schedule(1, 2, TEST)
    }
    pairs = paired(sample, "Slow", "Learned")
    assert pairs["gain"] == 12 and pairs["loss"] == 0
    assert pairs["delta_pp"] == 50 and pairs["cluster_bootstrap_95pp"] == [0.0, 100.0]


def test_frozen_protocol_and_export():
    assert signature() == json.loads(LOCK.read_bytes())
    info = json.loads((ROOT / "reports/gain-stride-train.json").read_bytes())
    blob = WEIGHTS.read_bytes()
    assert len(blob) == 1048 and blob[:4] == b"SJS1"
    assert hashlib.sha256(blob).hexdigest() == info["sha256"]
    used = set(range(FIRST, FIRST + COUNT))
    for start, count in PARTS.values():
        subset = set(range(start, start + count))
        assert not subset & used
        used.update(subset)


def test_held_summary_has_all_routes_and_conditions():
    summary = json.loads((ROOT / "reports/gain-stride-test.json").read_bytes())
    expected = hashlib.sha256(
        json.dumps(signature(), sort_keys=True).encode()
    ).hexdigest()
    assert summary["split"] == "test" and summary["signature"] == expected
    per_method = PARTS["test"][1] * 12
    assert summary["runs"] == per_method * len(TEST)
    assert sum(item["ticks"] for item in summary["all"].values()) == summary["ticks"]
    assert len(summary["source_sha256"]) == 1
    for name in TEST:
        item = summary["all"][name]
        assert item["runs"] == per_method
        assert item["clean"] <= item["Complete"] <= per_method
        for group in ("sensitivity", "delay_ms"):
            cells = [sub[name] for sub in summary[group].values()]
            for key in ("ticks", "runs", "clean", "jumps", "done"):
                assert sum(x[key] for x in cells) == item[key]
        if name != "Learned":
            pair = summary["paired"][name]
            assert (
                pair["gain"] - pair["loss"]
                == summary["all"]["Learned"]["clean"] - item["clean"]
            )
            assert pair["success_both"] + pair["loss"] == item["clean"]
            assert (
                pair["success_both"] + pair["loss"] + pair["gain"] + pair["absent_both"]
                == per_method
            )
