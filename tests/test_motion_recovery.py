"""Closed-loop recovery checks, paired counterfactual split and negative controls."""

import json
import shutil
import subprocess

import numpy as np
import pytest

from bench import motion_recovery_fit as fit
from bench import motion_recovery_report as report


def test_classifier_checks_training_data_without_leaking_scene_or_physics():
    a = np.zeros((140, 2, 4, 142), dtype="<f4")
    a[:, :, :, 0] = np.arange(21551, 21691)[:, None, None]
    a[:, 1, :, 3] = 1
    a[:, 0, :, 5] = 0.8
    a[:, :, :, 6] = np.arange(1, 5)
    a[:, :, :, 7:] = np.random.default_rng(72).standard_normal(a.shape[:3] + (135,))
    x, y, train = fit.read(a.tobytes())
    assert train.sum() == 800 and (~train).sum() == 320
    a[:, :, :, 1:3] += 5
    a[:, :, :, 4] += 6
    a[:, 0, :, 5] = 0.5
    mutated, labels, same = fit.read(a.tobytes())
    np.testing.assert_array_equal(x, mutated)
    np.testing.assert_array_equal(train, same)
    assert not np.array_equal(y, labels)
    a[3, 1, 2, 0] += 1
    with pytest.raises(ValueError):
        fit.read(a.tobytes())


def test_weights_and_development_scores_are_auditable():
    raw = fit.MODEL.read_bytes()
    summary = json.loads(fit.REPORT.read_bytes())
    assert report.sha(raw) == summary["weights_sha256"]
    assert raw[:4] == b"RCV1" and len(raw) == 4 + 4 * (sum([270, 3364]))
    assert summary["parity"]["mismatches"] == 0
    assert summary["parity"]["cases"] == sum(summary["examples"].values())
    assert summary["candidates"]["color_flow"]["false"] == 0
    if report.LOCK.exists():
        assert json.loads(report.LOCK.read_bytes()) == report.protocol()


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    if not shutil.which("rustc"):
        pytest.skip("rustc required for paired end-to-end tests")
    binary = tmp_path_factory.mktemp("course") / "run"
    subprocess.run(
        ["rustc", *report.FLAGS, report.COURSE / "recovery_check.rs", "-o", binary],
        check=True,
    )
    return subprocess.check_output([binary, "sample", "48332", "1"])


def test_missing_pairs_and_incomplete_timing_are_rejected(sample):
    with pytest.raises(ValueError):
        report.parse(sample.rsplit(b"\n", 2)[0], 48332, 1)
    with pytest.raises(ValueError):
        report.parse(sample + sample.splitlines()[1], 48332, 1)
    broken = sample.splitlines()
    broken[1] = broken[1].rsplit(b",", 2)[0] + b",,"
    with pytest.raises(ValueError):
        report.parse(b"\n".join(broken), 48332, 1)


def test_extra_command_or_changed_injection_can_never_pass(sample):
    records = report.parse(sample, 48332, 1)
    intact = records[48332, False, "Full", "Off", True]
    intact["signature"] = "0" * 16
    records[48332, True, "Mixed", "After", True]["lost"] += 1
    records[48332, False, "Drop", "Off", False]["stale"] = 1
    result = report.assess(records, {"sample": 48332}, 1)
    assert not result["passed"]
    for name in ("Full_passive", "Mixed_exposures", "stale"):
        assert not result["checks"][name]


def test_prospective_interruption_and_deadline_accounting():
    from bench import motion_recovery_audit as audit
    from bench import motion_recovery_deadline as deadline

    first = json.loads(report.REPORT.read_bytes())
    second = json.loads(audit.REPORT.read_bytes())
    assert first["lock"] == report.sha(report.LOCK.read_bytes())
    assert second["lock"] == report.sha(audit.LOCK.read_bytes())
    assert not first["passed"] and not second["passed"]
    assert first["attempts"] == second["attempts"] == 5760
    assert not second["guard_audit_passed"]
    assert second["injected"]["Drop"]["interrupted_in_time"] == 66
    assert second["injected"]["Drop"]["exposed"] == 93
    assert audit.protocol() == json.loads(audit.LOCK.read_bytes())
    assert deadline.protocol() == json.loads(deadline.LOCK.read_bytes())
    portable = json.loads(
        (report.REPORT.parent / "motion-deadline-portable.json").read_bytes()
    )
    old = json.loads((report.REPORT.parent / "motion-recovery-win32.json").read_bytes())
    assert old["recovery"]["trials"] == portable["summary"]["trials"][:7]
    native = json.loads((report.REPORT.parent / "motion-deadline-win32.json").read_bytes())
    assert native["recovery"]["trials"] == portable["summary"]["trials"]
    assert native["recovery"]["ms"]["simulation_step"]["n"] == 952
    assert not native["recovery"]["idle"]["timer_polls"]
    assert len(native["canvas_sha256"]["deadline.png"]) == 64
    expired = portable["summary"]["trials"][7]
    assert expired["rate"] == "Drop" and expired["stop"] == 44
    assert not expired["stale"] and not expired["retry"] and not expired["airborne"]


def test_exposed_alarm_deadlines_and_healthy_controls():
    from bench import motion_recovery_deadline as deadline

    result = json.loads(deadline.REPORT.read_bytes())
    assert result["lock"] == report.sha(deadline.LOCK.read_bytes())
    for name in ["new", "replay"]:
        assert result[name]["paired_attempts"] == 1248
        for sections in result[name]["rates"].values():
            assert sections["healthy"]["pre_trigger_divergence"] == 0
            assert sections["rolling"]["after"] == {"4": 96}
            for values in sections.values():
                assert values["passed"] and not values["unexpected_input"]
    assert result["new"]["rates"]["Drop"]["alarm"]["before"] == {
        "4": 63,
        "5": 25,
        "7": 8,
    }
    assert result["new"]["rates"]["Drop"]["alarm"]["after"] == {"4": 96}
