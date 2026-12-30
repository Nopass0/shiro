"""Frozen scheduling comparison: sequence balance, lag and lost speech."""

import json
import shutil

from bench.beacons_pair import CLOCK, ORDER, compare, measure
from tests.test_beacons_report import fixture


def group():
    rows = []
    for n, (rate, styles) in enumerate(ORDER):
        for key in styles:
            rows.append(
                {
                    "mode": key,
                    "block": n,
                    "case": rate,
                    "ok": True,
                    "packet_queue_us": {"95": 90 if key == "plain" else 45},
                    "motor_deviation_ms": {"95": 3 if key == "both" else 15},
                    "stop_ms": 670,
                    "callback_late_ms": {"95": 0.8},
                    "last_hits": 8,
                    "last_errors": 0,
                    "load_windows": 740,
                }
            )
    return rows


def test_priority_and_pacing_independent_protection():
    rows = group()
    assert all(pair["meets_gate"] for pair in compare(rows))
    for row in rows:
        if row["mode"] == "priority" and row["case"] == "slow":
            row["packet_queue_us"]["95"] = 89
    pairs = compare(rows)
    assert pairs[0]["p95_wins"] == 2 and not pairs[0]["meets_gate"]
    assert pairs[1]["meets_gate"]
    for row in rows:
        if row["mode"] == "both":
            row["stop_ms"] = 821
    assert not compare(rows)[1]["meets_gate"]


def test_loss_is_visible_in_packet_rows(tmp_path):
    case = tmp_path / "slow"
    raw = fixture(case)
    raw.update(
        probe="plain",
        packet_priority=0,
        speaker={"processor_limit": 2},
        load=[200, 50],
        packet_delay_us=[[i, 100, 90] for i in range(1, 220) if i != 34],
    )
    raw["summary"].update(
        stale_action=0, post_stop=0, lost_capture=1, lost_transport=0, lost_output=0
    )
    cues = case / "input.json"
    if not cues.exists():
        shutil.copy(case.with_suffix(".json"), cues)
    inputs = json.loads(cues.read_text())
    inputs.update(
        scenario="slow",
        items=[{"onset_ms": k, "offset_ms": k + 8} for k in (0, 24, 48, 80)],
    )
    cues.write_text(json.dumps(inputs))
    raw["scenario"] = "slow"
    (case / "result.json").write_text(json.dumps(raw))
    row = measure(case, "plain")
    assert row["missing_inside"] == row["lost_capture"] == 1
    assert not row["speech_correct"]
    assert row["packet_queue_us"]["95"] == 100
    assert row["motor_deviation_ms"]["95"] == 0


def test_clock_only_keeps_original_pairs_and_gates():
    rows = [r for r in group() if r["mode"] != "priority"]
    for row in rows:
        if row["mode"] == "both":
            row["mode"] = "clock"
    assert [(r["case"], r["mode"]) for r in rows] == [
        (case, mode) for case, styles in CLOCK for mode in styles
    ]
    assert compare(rows, clock_only=True)[0]["meets_gate"]
    rows[1]["callback_late_ms"]["95"] = 2.01
    (pair,) = compare(rows, clock_only=True)
    assert pair["p95_wins"] == 4 and not pair["safe_pairs"]
    assert not pair["meets_gate"]


def test_mirrored_endpoint_order_and_gate():
    from bench.beacons_pair import ENDPOINT, endpoints

    rows = []
    for block, (case, plan) in enumerate(ENDPOINT):
        for endpoint in plan:
            row = group()[3 * block]
            row.update(
                case=case,
                mode="plain",
                endpoint=endpoint,
                early_stops=int(endpoint == "on"),
                stop_ms=400 if endpoint == "on" else 700,
            )
            rows.append(row)
    assert "".join(r["endpoint"][1] for r in rows) == "fnnffnnf"
    assert endpoints(rows)["meets_gate"]
    rows[1]["early_stops"] = 0
    assert endpoints(rows)["meets_gate"]
    rows[2]["stop_ms"] = 664
    assert not endpoints(rows)["meets_gate"]
    rows[2]["stop_ms"] = 400
    rows[-1]["ok"] = False
    assert not endpoints(rows)["meets_gate"]
