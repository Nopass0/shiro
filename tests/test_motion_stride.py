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
