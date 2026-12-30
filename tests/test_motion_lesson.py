"""The lesson is local to one failed course and consumes terminal feedback."""

import json
from pathlib import Path

import numpy as np
import pytest

from bench.prism import lesson_fit as fit
from bench.prism import lesson_release as release
from bench.prism import retry_report as report
from scripts import prism_windows as package


def test_controls_match_frozen_training_and_release():
    assert report.freeze() == json.loads(report.FREEZE.read_text())
    raw = report.MODEL.read_bytes()
    assert raw[:4] == fit.MAGIC
    assert fit.digest(raw) == package.LESSON
    matrix = np.frombuffer(raw[4:], dtype="<f4")
    k = (fit.FEATURES + 1) * fit.ARMS
    cov = matrix[k:].reshape(fit.ARMS, fit.ARMS)
    assert np.isfinite(matrix).all()
    assert np.array_equal(cov, cov.T)
    assert np.linalg.eigvalsh(cov).min() > 0
    prior = matrix[:k].reshape(fit.ARMS, -1).T
    assert fit.prior_bytes(prior, cov) == raw
    assert np.array_equal(fit.predict(np.zeros((1, fit.FEATURES)), prior)[0], prior[-1])


def test_no_partial_rows_or_soft_outcomes():
    a = np.zeros((fit.COUNT["dev"], fit.FEATURES + fit.ARMS), dtype="<f4")
    x, y = fit.load(a.tobytes(), "dev")
    assert x.shape == (fit.COUNT["dev"], fit.FEATURES)
    assert y.shape == (fit.COUNT["dev"], fit.ARMS)
    with pytest.raises(ValueError, match="Incomplete"):
        fit.load(a.tobytes()[:-4], "dev")
    for j, bad in ((-1, 0.5), (0, np.nan), (-1, np.inf), (0, 41)):
        b = a.copy()
        b[0, j] = bad
        with pytest.raises(ValueError):
            fit.load(b.tobytes(), "dev")


def test_only_the_observed_failure_changes_the_next_choice():
    score = np.array([0.9, 0.8, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1], dtype=np.float32)
    initial = np.eye(fit.ARMS, dtype=np.float32)
    independent = fit.adaptive(score, initial)
    assert independent == list(range(fit.ARMS))
    initial[0, 1] = initial[1, 0] = 0.6
    snapshot = score.copy(), initial.copy()
    updated = fit.adaptive(score, initial)
    # A miss on arm 0 is evidence against correlated arm 1, not arm 2.
    assert updated[:2] == [0, 2]
    assert sorted(updated) == independent
    assert np.array_equal(score, snapshot[0])
    assert np.array_equal(initial, snapshot[1])
    assert fit.adaptive(score, initial) == updated


def test_fixed_and_cumulative_results_use_one_hit_per_course():
    outcomes = np.zeros((5, fit.ARMS))
    outcomes[:4, 3] = 1
    outcomes[2:4, 1] = 1
    outcomes[4, 5] = 1
    order = fit.frozen_order(outcomes)
    assert order[:2] == [3, 5]
    success = fit.coverage(outcomes, np.broadcast_to(order, outcomes.shape))
    assert success == [4] + [5] * (fit.ARMS - 1)


def test_verification_cannot_be_skipped(tmp_path):
    sample = {
        "attempts": 2,
        "finish": 148,
        "hits": 0,
        "removed_side": 0,
        "delayed_jump": 2,
        "joint": 9,
    }
    data = {
        "ticks": 640,
        "render_included": True,
        "cancelled": True,
        "cleared_on_map": True,
        "frozen_input_discarded": True,
        "steps": [{"finish": 0}, {"finish": 0}, sample, sample.copy()],
    }
    path = tmp_path / "lesson.json"
    path.write_text(json.dumps(data))
    assert release.checked(path) == data
    data["steps"][3]["finish"] = 149
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        release.checked(path)
    data["steps"][3] = sample.copy()
    data["frozen_input_discarded"] = False
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        release.checked(path)


def test_public_report_counts_only_verified_retries():
    r = json.loads(Path("reports/motion-lesson-held.json").read_text())
    assert r["approved"] and all(r["checks"].values())
    assert r["maps_sha256"] == report.MAPS
    assert r["steps_with_unsafe_commands"] == 0
    assert r["initial"] == r["finish"] + r["eligible_failures"]
    assert r["combined_success"] == r["finish"] + r["verification_replays"]
    assert r["retry"]["updates"]["success_by_attempt"][-1] == r["verification_replays"]
    assert r["retry"]["same"]["success_by_attempt"] == [0, 0, 0]
