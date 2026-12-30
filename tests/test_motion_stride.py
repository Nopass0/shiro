"""Pre-release checks for the specialist using only fresh commands."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from bench import motion_stride as stride

fit = stride.fit


def test_fit_and_export():
    raw = fit.WEIGHTS.read_bytes()
    cfg = json.loads(fit.REPORT.read_bytes())
    assert cfg["phases"][-1]["sha256"] == hashlib.sha256(raw).hexdigest()
    assert [f["samples"] for f in cfg["phases"]] == [24602, 40785]
    assert cfg["parameters"] == fit.COUNT == 6427
    assert len(raw) == cfg["bytes"] == 25712
    net = fit.network()
    values = np.frombuffer(raw[4:], ">f4").astype("f")
    assert np.isfinite(values).all() and (abs(values) <= 50).all()
    with torch.no_grad():
        torch.nn.utils.vector_to_parameters(torch.from_numpy(values), net.parameters())
    assert fit.encode(net) == raw


def test_contract_rejects_illegal_training_actions(tmp_path):
    path = tmp_path / "examples.bin"
    samples = np.zeros((2, fit.INPUT + fit.HEAD), dtype=">f4")
    samples[:, 83] = 0.5
    samples.tofile(path)
    assert fit.decode(path)[0].shape == (2, fit.INPUT)
    for i, value in ((-1, 1), (-2, -0.3), (83, 0.875), (16, np.nan)):
        invalid = samples.copy()
        invalid[1, i] = value
        invalid.tofile(path)
        with pytest.raises(ValueError):
            fit.decode(path)


def test_protocol_and_splits_are_bound():
    protocol = json.loads(stride.LOCK.read_bytes())
    assert stride.spec() == protocol
    assert protocol["scheduled"] == 5568
    starts = list(protocol["new_maps"].values())
    ranges = [*starts, protocol["trained"], protocol["pilot"]]
    for name in (
        "motion-course-freeze",
        "motion-pace-freeze",
        "motion-still-course-freeze",
    ):
        info = json.loads(Path(f"reports/{name}.json").read_bytes())
        prior = info.get("test") or info.get("maps") or info["new_maps"]
        ranges.extend(prior.values())
    for i, (a, b) in enumerate(ranges):
        assert all(b < c or d < a for c, d in ranges[:i])
    assert starts[0][1] < 90000 <= starts[1][0]
    source = fit.CODE.read_text().split("final class Stride {", 1)[1]
    for term in (
        "World ",
        "StrideCoach",
        "Layout ",
        "gate.",
        "grounded()",
        "seed",
        "scheduled",
    ):
        assert term not in source


def test_paired_bootstrap_keeps_both_starts():
    mock = [
        {
            "seed": seed,
            "policy": policy,
            "start": start,
            "finish": int(policy == "stride" and start),
            "gates": 2,
        }
        for seed in range(4)
        for start in (0, 1)
        for policy in stride.ARMS
    ]
    assert stride.estimate(mock, "10") == {"mean": 0.5, "interval": [0.5, 0.5]}
    assert stride.estimate(mock, "5") == {"mean": 0, "interval": [0, 0]}
    with pytest.raises(ValueError, match="pair"):
        stride.estimate(mock[:-1], "10")


def test_development_run_has_both_fault_and_progress_probes():
    dev = json.loads(stride.DEV.read_bytes())
    assert dev["rows"] == 1392
    for overlay in stride.SKINS:
        result = dev[overlay]
        assert result["pass"]
        for arm in stride.ARMS:
            f = result["results"]["frozen"][arm]
            assert f["trials"] == f["started"] == f["timely"] == 24
            t = result["results"]["10"][arm]
            assert t["held_motion"] == 0 < t["held"]
            assert t["trials"] == 48


def test_whole_protocol_completed_without_stale_input():
    report = json.loads(stride.REPORT.read_bytes())
    assert report["lock"] == stride.guard.sha(stride.LOCK)
    count = interrupted = 0
    for name, (first, n) in stride.MAPS.items():
        group = report[name]
        assert group["first"] == first and group["count"] == n
        for skin in stride.SKINS:
            result = group[skin]
            assert result["pass"] and all(result["checks"].values())
            for mode, by_arm in result["results"].items():
                for arm in stride.ARMS:
                    r = by_arm[arm]
                    count += r["trials"]
                    assert r["held_motion"] == 0
                    if mode in stride.env.FAULTS:
                        assert r["timely"] == r["started"] == r["trials"] == n
                        assert r["after"] == 0
                        interrupted += r["trials"]
                    else:
                        assert r["trials"] == n * 2 and r["equal_actions"] == 0
                if mode in ("10", "mixed", "drop"):
                    assert by_arm["effect"]["interval"][0] > 0
                if mode == "20":
                    assert by_arm["effect"]["mean"] == 0
    assert count == 5568 and interrupted == 1728


def test_portable_controller_matches_java_and_releases_on_freeze():
    from scripts import course_stride

    portable = json.loads(Path("reports/motion-stride-portable.json").read_bytes())
    parity = portable["parity"]
    assert parity["lock"] == portable["protocol"] == stride.guard.sha(stride.LOCK)
    assert parity["stride"] == stride.env.sha(fit.WEIGHTS)
    for group, digest in course_stride.SIGNED.items():
        assert parity[group]["trials"] == 1440
        assert parity[group]["canonical_sha256"] == digest
        assert parity[group]["max_abs_progress_error"] <= 1e-12
    assert portable["archive"]["rebuild"]
    window = portable["window"]
    assert window["idle"]["timer_polls"] == 0
    full, baseline, pace, corrected, stop = window["trials"]
    assert full["refined"] == 0 and baseline["result"] == "Timeout"
    assert corrected["finish_tick"] == 133 < pace["finish_tick"] == 156
    assert corrected["refined"] == 67 and corrected["actions"] == 69
    assert corrected["jump_while_turning_and_forward"] > 0
    assert corrected["obstacle_hits"] == corrected["actions_on_repeat"] == 0
    assert corrected["repeated_frames"] == 64
    assert stop["disabled_tick"] == 60 and stop["actions_on_repeat"] == 0


def test_recorded_msvc_trials_match_the_portable_build():
    from scripts import course_stride

    report = json.loads(Path("reports/motion-stride-win32.json").read_bytes())
    portable = json.loads(Path("reports/motion-stride-portable.json").read_bytes())
    summary = report["summary"]
    assert summary["trials"] == portable["window"]["trials"]
    assert summary["idle"]["timer_polls"] == 0
    assert summary["active"]["timer_polls"] == 596
    assert summary["ms"]["successive_timer_steps_within_trial"]["n"] == 591
    assert len(report["canvas_sha256"]) == 8
    for name, digest in course_stride.SIGNED.items():
        assert report["stride-parity"][name]["canonical_sha256"] == digest
