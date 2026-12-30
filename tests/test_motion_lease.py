"""Prove suppression and persistent stop using synthetic, non-game RGB."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from bench.motion_lease import (
    MOD,
    REC,
    SOURCES_JAVA,
    TICKS,
    TIMING,
    alternatives,
    check_protocol,
    digest,
    jvm,
    schedule,
    targets,
    verify,
)
from scripts.minecraft import compile_sources


def test_frozen_four_new_sources():
    check_protocol()
    assert len(targets()) == 4
    assert sum(r["bytes"] for r in targets().values()) == 394442813


def valid():
    a = np.zeros((1, 4, TICKS), REC)
    a["age"] = schedule(1)
    verify(a)
    return a


@pytest.mark.parametrize(
    "field,value,tick",
    [
        ("age", 0, 1),
        ("age", 3, 1),
        ("age", 4, 1),
        ("age", -1, 1),
        ("mouse", 1, 2),
        ("mouse", 1, 1),
        ("lease", 16, 1),
        ("lease", 1, 2),
        ("source", 1, 2),
        ("lease", 128, 4),
        ("mouse", float("nan"), 8),
        ("lease", 1, 0),
        ("lease", 1, 4),
        ("ns", -1, 4),
    ],
)
def test_bad_telemetry_is_rejected(field, value, tick):
    a = valid()
    a[field][0, 2, tick] = value
    with pytest.raises(ValueError):
        verify(a)


def test_held_does_not_become_ground_truth():
    a = valid()
    a["source"][0, 2, 4:8] = 1
    a["lease"][0, 2, 4] = 1
    verify(a)
    proposals = {name: m[0, :8].tolist() for name, m, _ in alternatives(a[:, 2])}
    assert proposals["lease"] == proposals["neutral"] == [0] * 4 + [1, 0, 0, 0]
    assert proposals["one"] == [0] * 4 + [1, 1, 0, 0]
    assert proposals["repeat"] == [0] * 8


@pytest.mark.skipif(
    not MOD.is_file() or not shutil.which("java"), reason="build Timing first"
)
def test_explicit_cancellation_and_unseen_frames(tmp_path):
    assert digest(MOD) == TIMING
    compile_sources([*SOURCES_JAVA, Path("bench/LeaseTrial.java")], tmp_path, [MOD])
    command = jvm(tmp_path, TICKS)
    command[-3] = "dev.shiro.motion.LeaseTrial"
    result = subprocess.check_output(command[:-1], text=True)
    assert "Trial cases 34, mask pairs 16384" in result
    rng = np.random.default_rng(44004)
    pixels = rng.integers(0, 256, size=(TICKS, 72, 128, 3), dtype="B")
    pixels[40:50] = pixels[39]
    pixels[91:93] = 0

    def run(a):
        raw = subprocess.check_output(jvm(tmp_path, TICKS), input=a.tobytes())
        z = np.frombuffer(raw, REC).reshape(1, 4, TICKS)
        verify(z)
        return z

    z = run(pixels)
    assert z["age"][0, 0, 39:44].tolist() == [0, 1, 2, 3, -1]
    assert (z["age"][0, 0, 43:] == -1).all()
    assert (z["age"][0, 2, 44:] == -1).all()
    assert (z["mouse"][0, 0, 40:] == 0).all()
    assert (z["lease"][0, 0, 41:] == 0).all()
    pixels[np.arange(TICKS) % 4 != 0] ^= 255
    modified = run(pixels)
    for key in REC.names:
        if key != "ns":
            assert np.array_equal(modified[key][:, 2], z[key][:, 2])


def test_aggregate_keeps_record_byte_order_and_restarts_the_schedule():
    from bench.motion_lease import evaluate

    a = valid()
    # Copy never changes byte order in a single episode, but np.concatenate
    # defaults to the host byte order. The second episode restarts at phase zero.
    b = np.concatenate([a, a], dtype=REC)
    assert b.dtype == REC
    truth = np.zeros((2, TICKS, 11), "f")
    ids = np.array(["a", "b"])
    rates = evaluate(b, truth, ids)
    assert rates["mixed"]["schedule_hz"] == rates["mixed"]["observed_hz"]


def test_fresh_holdout_includes_the_failed_mixed_rate():
    import json

    from bench.motion_lease import FIX, LOCK, REPORT, sha

    data = json.loads(REPORT.read_bytes())
    assert data["freeze_sha256"] == sha(LOCK) and data["aggregation_sha256"] == sha(FIX)
    assert data["total_ticks"] == 22880 and data["cancel_tests"] == 1287
    assert [r["episode"] for r in data["episodes"]] == list(targets())
    assert not data["all_pass"]
    rates = data["rates"]
    assert rates["10"]["pass"] and rates["5"]["pass"] and not rates["mixed"]["pass"]
    assert rates["mixed"]["metrics"]["lease"]["idle"] == [951, 7892]
    assert rates["mixed"]["metrics"]["repeat"]["idle"] == [945, 7892]
    for row in rates.values():
        assert sum(row["ticks_at_age_minus_one_to_three"]) == data["total_ticks"]
        assert all(
            m["ticks"] == 22880 and m["triple"][3] == 1143
            for m in row["metrics"].values()
        )
