"""Overruns and omitted reports should remain visible to the operator."""

import json

from bench.beacons_affinity import summarize
from tests.test_beacons_report import fixture


def test_missing_result_and_late_stops_never_pass(tmp_path):
    trial = tmp_path / "opt2"
    trial.mkdir()
    mix = trial / "mixed"
    data = fixture(mix)
    data["speaker"] = {"processor_limit": 2}
    data["summary"].update(
        lost_capture=1,
        lost_transport=0,
        lost_output=0,
        ticks=2,
        stale_action=0,
        post_stop=0,
    )
    data["audio"]["max_backlog"] = 34
    data["warning"] = ["buffer overflow"]
    (mix / "result.json").write_text(json.dumps(data))
    for case in ("mixed", "slow"):
        (tmp_path / ("log-opt2-" + case)).write_text("test result: FAILED.")
    row = summarize(tmp_path)["opt2"]["runs"]
    assert row["slow"] == {"passed": False, "result_missing": True}
    assert row["mixed"]["stop_from_onset_ms"] is None
    assert row["mixed"]["lost_capture"] == 1
    assert row["mixed"]["audio_warning"]
    assert not row["mixed"]["passed"]
