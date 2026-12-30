"""Keep the new one-demonstration gate narrow and the transfer study verifiable."""

import json

import numpy as np
import pytest

from bench import motion_drift as drift
from bench import motion_sprint as fit
from bench import motion_sprint_jvm as jvm
from bench import motion_sprint_report as study
from scripts.motion_sprint import sources


def test_threshold_compilation_and_order():
    result = json.loads(fit.DEV.read_bytes())
    c = np.array(result["coefficients"])
    out = fit.convert(c)
    np.testing.assert_array_equal(out, result["compiled"])
    fwd = np.arange(1, 160)
    cut = fit.threshold(out, fwd, 0, 2)
    weaker = fit.threshold(out, fwd, 0, 1.999)
    assert np.all(np.diff(cut) > 0)
    assert np.all(weaker < cut)
    assert np.isneginf(fit.threshold(out, 0, 0, 99))
    assert np.isneginf(fit.threshold(out, 159, 1, 99))
    margin = cut - fit.FLOOR
    lp = c[0] + c[1] + c[3] * np.log1p(fwd) + c[4] * margin
    assert np.max(abs(lp - np.log(0.4 / 0.6))) < 5e-7


def test_applied_after_drift_only_for_a_verified_lesson(tmp_path):
    controller, bridge, _ = sources(tmp_path)
    src = controller.read_text("utf-8")
    assert src.index("gait.observe(") > src.index("Invalid demonstration")
    assert src.index("gait.observe(") < src.index("if (++frames==1)")
    assert "gait.clear();" in src
    text = bridge.read_text("utf-8")
    assert "return pace.screen(model, drift.fresh(model, model.tick(rgb)));" in text
    assert "model.useLesson(demo); pace.arm(demo);" in text
    assert "pace.clear();" in text


def fake():
    z = np.zeros((3, 5, 2, jvm.T), jvm.RECORD)
    z[:, 4, :, 1:4]["age"] = np.arange(1, 4)
    z[:, 4, :, 4:]["age"] = -1
    z[:, :4, :, 1]["fresh"] = 33
    z[:, :4, :, 1]["base"] = 33
    z[:, :4, :, 1]["new"] = 33
    z[:, :, :, 1]["score"] = -0.8
    z[0, :4, 1, 1]["new"] = 1
    teaching = np.zeros((3, 160), "u1")
    teaching[0, 1:] = 1
    teaching[1, 0] = 32
    teaching[1, 1:] = 1
    return z, teaching.tobytes()


def test_enforced_cold_start_and_no_sprint_exemptions():
    z, shown = fake()
    limit = jvm.check(z, shown)
    assert np.isfinite(limit).tolist() == [True, False, False]
    # No change allowed on ordinary cold trials or when the starting
    # demonstration frame was a sprint or the whole lesson was idle.
    for row, version in ((0, 0), (1, 1), (2, 1)):
        wrong = z.copy()
        wrong[row, 0, version, 1]["new"] = 1
        with pytest.raises(ValueError, match="sprint filter"):
            jvm.check(wrong, shown)
    z[0, 4, 1, 5]["new"] = 1
    with pytest.raises(ValueError, match="Stale"):
        jvm.check(z, shown)


def test_action_count_fraction_and_cluster_intervals():
    z, _ = fake()
    first = z[:, 0, 1]["new"]
    y = np.zeros((3, 160, 11), "f")
    y[:, 1, 0] = 1
    y[1:, 1, 5] = 1
    y[1:, 1, 10] = 2.0
    c = y[..., 9:].copy()
    c[2, 1, 1] = -2
    cols = study.counts(first, c, y)
    s = study.summary(cols)
    assert s["scores"]["buttons_exact"] == 1
    assert s["counts"]["exact"] == 3 * 160 - 1
    assert s["scores"]["sprint_f1"] == 1
    assert s["scores"]["run_turn_f1"] == 0.5
    assert s["scores"]["multi_f1"] == 1
    assert s["f1_counts_match_pred_true"]["run_jump"] == [0, 0, 0]
    assert study.paired(cols, cols, np.arange(3))["exact"] == [0, 0, 0]
    y[2, 1, 5] = 0
    s = study.summary(study.counts(first, c, y))
    assert s["scores"]["sprint_f1"] == round(2 / 3, 7)
    assert s["scores"]["multi_f1"] == round(2 / 3, 7)


def test_frozen_protocol_and_prior_evaluations_separate():
    p = study.protocol()
    assert p == json.loads(study.LOCK.read_bytes())
    seen = {r["episode"] for r in json.loads(drift.HELD.read_bytes())["rows"]}
    assert not seen & {r["episode"] for r in p["episodes"]}
    if study.HELD.exists():
        report = json.loads(study.HELD.read_bytes())
        assert report["lock"] == study.previous.code_hash(study.LOCK)
        assert report["criteria"] == study.criteria(
            report["rates"], report["cancelled_at_4hz"], report["pairs"]
        )
        assert report["passed"] == all(report["criteria"].values())
