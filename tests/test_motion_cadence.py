"""No VPT media or network required. JVM check uses only self-made pixels."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from bench.motion_cadence import (
    DEV,
    DEVELOPMENT,
    GUARDED,
    HELD,
    JAVA,
    LOCK,
    MOD,
    RECORD,
    TIMING,
    TRAIN,
    WEIGHTS,
    choices,
    command,
    digest,
    expiry,
    fingerprint,
    parse,
    schedule,
    select,
    verify,
)
from bench.motion_cadence_fit import TICKS, encoded, future, load_head
from scripts.minecraft import compile_sources


def test_non_overlapping_windows_and_cohorts():
    rows = select(True)
    held = select(False)
    assert tuple(rows) == DEV and tuple(held) == HELD
    assert not rows.keys() & held.keys()
    assert all(r["part"] == "dev" and r["fold"] == "train" for r in rows.values())
    assert all(r["part"] == "test" and r["fold"] == "test" for r in held.values())
    assert sum(r["count"] // TICKS for r in rows.values()) == 107
    assert sum(r["count"] // TICKS for r in held.values()) == 159
    assert json.loads(LOCK.read_bytes()) == fingerprint()
    train = json.loads(TRAIN.read_bytes())
    assert train["episodes"] == 407 and train["windows"] == 12029
    assert train["samples"] == 12029 * (TICKS - 4)
    assert train["sha256"] == digest(WEIGHTS)
    assert train["parameters"] == 1068 and train["bytes"] == 4276
    dev = json.loads(DEVELOPMENT.read_bytes())
    assert dev["guarded_pass"] and dev["guarded_thresholds"] == GUARDED
    assert dev["thresholds"] == [0.5, 0.3, 0.4]


def test_horizons_do_not_leak_across_cold_start():
    truth = np.zeros((2, TICKS, 11), "f")
    truth[0, -1, [0, 4, 10]] = [1, 1, -0.75]
    truth[1, 0, [0, 4, 10]] = [1, 1, 0.75]
    truth[1, 1, [4, 10]] = [1, 0.75]
    target = future(truth)
    assert target.shape == (2, 157, 12)
    assert target[0].sum() == 3
    assert target[1].sum() == 2
    assert target[0, -1].tolist() == [0] * 8 + [1, 1, 1, 0]
    assert target[1, 0].tolist() == [0, 1, 0, 1] + [0] * 8
    with pytest.raises(ValueError):
        future(truth[:, 1:])


def test_encoding_ignores_unbound_attack_and_use_and_checks_finite():
    data = np.zeros((2, 50), np.float32)
    data[1, [7, 8, 46, 47]] = 1
    assert np.array_equal(encoded(data), np.zeros((2, 31), "f"))
    data[0, 24] = -100
    data[0, 48] = 0.15
    assert encoded(data)[0, 7] == -2.5
    assert encoded(data)[0, 29] == pytest.approx(0.15)
    data[1, 0] = np.inf
    with pytest.raises(ValueError):
        encoded(data)


def test_expiry_masks_only_and_never_resurrects_during_gap():
    rows = np.zeros((1, 4, TICKS), RECORD)
    rows["age"] = schedule(1)
    rows["hold"] = 1 + 16 + 32
    rows["sparse"] = [0.33, -1]
    rows["prob"] = 0.95
    rows["prob"][:, :, 1, 0:3] = 0
    mask, a = expiry(rows, GUARDED)
    assert mask[0, 2, :5].tolist() == [49, 0, 0, 0, 49]
    assert mask[0, 1, :5].tolist() == [49, 0, 49, 49, 49]
    assert mask[0, 0].min() == 49
    assert a[0, 2, :5, 1].tolist() == [-1, 0, 0, 0, -1]
    choices_by_name = {label: (k, v) for label, k, v in choices(rows, [0.0, 0.0, 0.0])}
    for label in ("straight", "guarded"):
        keys, angles = choices_by_name[label]
        assert not np.any(angles[rows["age"] > 0])
        assert np.all(keys[rows["age"] == 0] == 49)
    assert np.array_equal(choices_by_name["expiry"][0], rows["hold"])
    for invalid in ([np.nan, 0, 0], [1, 1, 2], [1, -1, 0.5], [1, 1]):
        with pytest.raises(ValueError):
            expiry(rows, invalid)


def test_jvm_export_invalid_values():
    raw = WEIGHTS.read_bytes()
    p = load_head(raw)(np.zeros((8, 31), "f"))
    assert p.shape == (8, 3, 4) and np.all((p > 0) & (p < 1))
    for bad in (
        raw[:-1],
        raw + b"\0",
        b"ZZZZ" + raw[4:],
        raw[:4] + b"\xff" * 4 + raw[8:],
    ):
        with pytest.raises(ValueError):
            load_head(bad)


@pytest.mark.skipif(
    not MOD.is_file() or not shutil.which("java"), reason="build Timing first"
)
def test_jvm_cannot_see_skipped_frames(tmp_path):
    assert digest(MOD) == TIMING
    compile_sources([JAVA], tmp_path, [MOD])
    rng = np.random.default_rng(1929383)
    rgb = rng.integers(0, 256, size=(TICKS, 72, 128, 3), dtype="B")
    altered = rgb.copy()
    altered[np.arange(TICKS) % 4 != 0] ^= 255

    def run(pixels):
        b = subprocess.check_output(
            command(tmp_path, TICKS, GUARDED), input=pixels.tobytes()
        )
        rows = parse(b, TICKS)
        assert verify(rows, GUARDED) < 1e-5
        return rows

    a, b = run(rgb), run(altered)
    for key in RECORD.names:
        if key != "ns":
            assert np.array_equal(a[key][:, 2], b[key][:, 2])
    assert not np.array_equal(a["input"][:, 0], b["input"][:, 0])


def test_control_result_and_failed_five_hertz_gate_are_preserved():
    import hashlib

    from bench.motion_cadence import FINAL

    data = json.loads(FINAL.read_bytes())
    assert (
        data["protocol_sha256"]
        == hashlib.sha256(LOCK.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    )
    assert data["ticks"] == 25440 and data["windows"] == 159
    assert not data["guarded_pass"]
    assert all(ep["maximum_head_error"] < 1e-5 for ep in data["episodes"].values())
    rates = data["rates"]
    assert rates["10"]["guarded_pass"] and rates["mixed"]["guarded_pass"]
    assert not rates["5"]["guarded_pass"]
    assert rates["5"]["metrics"]["guarded"]["idle"] == [1318, 13551]
    assert rates["5"]["metrics"]["repeat"]["idle"] == [1163, 13551]
    for block in rates.values():
        methods = block["metrics"]
        assert (
            methods["guarded"]["triple"]
            == methods["neutral"]["triple"]
            == methods["straight"]["triple"]
        )
        assert all(row["ticks"] == 25440 for row in methods.values())
        assert all(row["triple"][3] == 255 for row in methods.values())
