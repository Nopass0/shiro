"""Checks for the frozen renderer, scoring, and finite-horizon distance bound."""

import json
from pathlib import Path

import pytest

from bench.motion_course import BASES, BASIC, JAR, SOURCE, distance_bound, plan, sha


def test_upper_bound_at_5hz():
    for rolling in (False, True):
        # Even the shortest transfer map has a finish beyond this bound.
        b = distance_bound(4, rolling)
        assert 15 < b < 3 * 5.50 + 1.15
        assert b < distance_bound(2, rolling) < distance_bound(1, rolling)
    with pytest.raises(ValueError):
        distance_bound(0, True)


def test_pilot_uses_production_callbacks_and_distinct_conditions():
    d = json.loads(Path("reports/motion-course-pilot.json").read_text())
    assert d["split"] == "development" and d["jar_sha256"] == JAR
    assert d["source_sha256"] == sha(SOURCE)
    cases = list(plan(d["first_seed"], 10, BASIC + BASES))
    assert len(cases) == len(set(cases)) == d["runs"]
    baseline = d["rollouts"]
    assert baseline["teacher"]["20"]["finishes"] == 20
    assert baseline["periodic"]["20"]["gates"] > 0
    assert baseline["still"]["20"]["gates"] == 0
    assert baseline["fresh"]["20"]["stationary_start"]["actions"] == 0
    assert (
        baseline["timing"]["20"]["finishes"] == baseline["fresh"]["20"]["finishes"] == 0
    )
    assert d["interruptions"]["fresh"]["frozen"]["cancelled_by_deadline"] == 10
    assert d["interruptions"]["timing"]["frozen"]["action_from_200ms"] > 0
    for faults in d["interruptions"].values():
        for name in ("mouse", "focus", "clock", "blank"):
            assert faults[name]["cancelled_by_deadline"] == 10
            assert faults[name]["actions_from_event"] == 0
