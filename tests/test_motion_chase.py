"""Evidence and separation checks for the private RGB pursuit exercise."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def read_report(suffix=""):
    return json.loads((ROOT / f"reports/motion-chase{suffix}.json").read_bytes())


def digest(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def test_holdout_protocol_fixes_worlds_weights_and_estimates():
    frozen = read_report("-freeze")
    report = read_report()
    assert report["manifest_sha256"] == digest("reports/motion-chase-freeze.json")
    for path, expected in frozen["assets"].items():
        assert digest(path) == expected, path
    total = sum(
        count * len(rates) * len(drives) * len(modes)
        for _, count, _, rates, drives, modes, _ in frozen["conditions"].values()
    )
    assert total == frozen["attempts"] == report["attempts"] == 4640
    unique = {
        seed
        for first, count, *_ in frozen["conditions"].values()
        for seed in range(first, first + count)
    }
    assert len(unique) == 144
    assert min(unique) > 16001 + 10000
    assert report["passed"] and all(report["checks"].values())
    assert report["first_or_late_unsafe"] == []
    assert report["callback_parity"] == [160, 160]
    rows = [
        item
        for profile in report["profiles"].values()
        for label, trials in profile.items()
        if label.startswith("Steady_")
        for item in trials.values()
    ]
    assert sum(r["n"] for r in rows) == report["candidate_attempts"] == 2272
    assert not any(r["wrong"] or r["bad"] or r["stale"] for r in rows)
    assert any(
        r["done"] < r["n"]
        for r in report["profiles"]["command"]["Steady_switch"].values()
    )


@pytest.mark.parametrize("network", ["sight", "watch", "motor"])
def test_model_format_and_export_replay(network):
    report = read_report("-" + network)
    path = f"models/motion/chase_{network}.bin"
    blob = (ROOT / path).read_bytes()
    assert digest(path) == report["model_sha256"]
    assert blob[:4] == (b"CSM1" if network == "motor" else b"CSE1")
    a, b, c = report["shape"]
    values = np.frombuffer(blob[4:], dtype="<f4")
    assert values.size == a * 2 + (a + 1) * b + (b + 1) * c
    assert np.isfinite(values).all()
    assert np.all(values[a : a * 2] > 0)
    assert report["parity"]["rows"] == report["examples_dev"]
    assert report["parity"]["max_error"] < 1e-4


def test_camera_metadata_never_becomes_a_network_feature():
    pytest.importorskip("torch")
    from bench import motion_chase_fit as fit

    ids = np.arange(300)
    patches = np.zeros((len(ids), 75), "<f4")
    patches[:, 0] = fit.EYE_DATA[0] + ids
    patches[:, 1] = ids % 64
    patches[:, 2] = ids % 7
    x, labels, train = fit.classifier_samples(patches.tobytes())
    assert x.shape == (300, 72) and not x.any()
    assert np.array_equal(labels, ids % 7) and train.sum() == 240
    motor = np.zeros((len(ids), 37), "<f4")
    motor[:, 0] = fit.MOVES[0] + ids
    motor[:, 1] = 1 + ids % 190
    motor[:, 2] = ids % 6
    motor[:, 3] = ids % 5
    motor[:, -1] = ids % 2
    features, actions, train = fit.motion_samples(motor.tobytes())
    assert features.shape == (300, 24) and not features.any()
    assert np.array_equal(actions[:, -1], ids % 2) and train.sum() == 240
    for reader, rows in [
        (fit.classifier_samples, patches),
        (fit.motion_samples, motor),
    ]:
        with pytest.raises(ValueError):
            reader(rows[:-1].tobytes())
        with pytest.raises(ValueError):
            reader(rows.tobytes()[:-1])
        rows[5, 10] = np.nan
        with pytest.raises(ValueError):
            reader(rows.tobytes())


def test_native_windows_and_portable_run_have_identical_trial_outcomes():
    from scripts import package_windows as pack

    portable = read_report("-portable")
    native = read_report("-win32")
    assert portable["package_sha256"] == pack.CHASE_SHA
    assert portable["program_sha256"] in (ROOT / "src/cues.rs").read_text()
    assert len(native["canvas_sha256"]) == 10
    win = native["summary"]
    assert win["trials"] == portable["summary"]["trials"]
    assert win["idle"]["timer_polls"] == 0
    route, ramp, freeze, absent = win["trials"]
    assert route["switch"] > 0 and ramp["drops"] > 0
    for item in route, ramp:
        assert item["state"] == "Done" and item["goals"] == item["marks"] == 3
        assert item["joint"] > 0
    assert freeze["state"] == "Interrupted"
    assert freeze["ticks"] - freeze["freeze_last"] == 4
    assert absent["ticks"] == 80 and absent["marks"] == absent["goals"] == 0
    assert all(a["wrong"] == 0 and a["stale"] == 0 for a in win["trials"])
