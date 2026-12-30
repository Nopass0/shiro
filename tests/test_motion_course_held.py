"""Read published holdout summaries without requiring Mesa, JDK, or FFmpeg."""

import json

import pytest

from bench.motion_course import FAULTS, RATES, sha
from bench.motion_course_movie import META, RESULT
from bench.motion_course_report import LOCK, SEEDS, WEIGHTS


@pytest.mark.parametrize("label", SEEDS)
def test_interpret_first_run_without_changing_rules(label):
    d = json.loads(RESULT.read_text())
    assert d["sealed_sha256"] == sha(LOCK)
    s = d[label]
    assert s["runs"] == 2928
    assert not s["result"]["all_pass"]
    assert s["result"]["endpoints"]["20"]["pass"]
    assert not s["result"]["endpoints"]["10"]["pass"]
    assert s["result"]["faults_pass"] and s["result"]["no_equal_capture_commands"]
    for fault in FAULTS:
        rr = s["interruptions"]["gates"][fault]
        assert (
            rr["active_at_event"]
            == rr["cancelled_by_deadline"]
            == rr["input_before"]
            == 48
        )
        assert rr["actions_from_event"] == 0
    a = s["rollouts"]["gates"]
    assert a["20"]["finishes"] == 96 and a["20"]["contacts"] == 0
    assert a["20"]["turning_leaps"] > 0
    assert a["5"]["finishes"] == 0
    for k in RATES:
        assert a[k]["equal_actions"] == 0
        assert a[k]["trials"] == 96
        assert a[k]["gates"] <= 288
    for key in ("finishes", "gates", "progress", "actions", "turning_leaps"):
        assert a["mixed"][key] == a["drop"][key]


def test_sample_tape_orientation_and_duration():
    d = json.loads(RESULT.with_name("motion-course-media.json").read_text())
    assert d["evaluation_sha256"] == sha(RESULT) and d["model_sha256"] == sha(WEIGHTS)
    assert META.itemsize == 448 * 252 * 3 + 128 * 72 * 3 + 55
    a, b, c = d["tapes"]
    assert a["row"]["finish"] == "87" and b["row"]["finish"] == "0"
    assert c["row"]["stop"] == "60" and c["row"]["after"] == "0"
    ticks = sum(int(t["row"]["ticks"]) + 20 * d["extras_seconds"] for t in d["tapes"])
    assert ticks == int(d["video"]["nb_read_frames"])
    assert ticks / 20 == float(d["video"]["duration"])
