"""Verify independent course sampling, retained failures and corrections."""

import json
from pathlib import Path

import pytest

from bench.motion_course import sha
from bench.motion_course_pace import ART, LOCK, STARTS, TARGETS, seal


def test_no_discovery_or_training_seed_reused():
    first = json.loads(LOCK.read_text())
    frozen = json.loads(ART.read_text())
    assert frozen == seal()
    used = set()
    for lo, hi in [
        first["train"],
        first["development"],
        *first["test"].values(),
        *frozen["new_maps"].values(),
    ]:
        ids = set(range(lo, hi + 1))
        assert used.isdisjoint(ids)
        used.update(ids)


@pytest.mark.parametrize("split", STARTS)
def test_first_paired_correction_holdout(split):
    r = json.loads(Path("reports/motion-pace-held.json").read_text())
    assert r["locked"] == sha(ART)
    s = r[split]
    assert s["runs"] == 1440 and s["result"]["pass"]
    assert s["result"]["preserved_at_20"] and s["result"]["stop_pass"]
    a, b = s["rollouts"]["gates"], s["rollouts"]["pace"]
    for k, t in TARGETS.items():
        assert a[k]["trials"] == b[k]["trials"] == 96
        assert b[k]["equal_actions"] == 0 and b[k]["gates"] <= 288
        z = s["result"]["outcomes"][k]
        assert z["pace"] >= t
        if k == "20":
            assert z["difference"] == 0
        else:
            assert z["difference"] > 0 and z["ci"][0] > 0
    assert b["5"]["finishes"] == 0
    assert 0 < b["10"]["finishes"] < 96
    if split == "ordinary":
        assert b["mixed"]["contacts"] > a["mixed"]["contacts"]
