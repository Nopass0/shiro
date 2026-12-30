"""No GL or JVM is needed to catch misleading or inconsistent replay telemetry."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from bench.motion_fresh_demo import (
    FPS,
    HANDOFF,
    JAR,
    REARM,
    REPORT,
    H,
    N,
    Tick,
    W,
    chart,
    counts,
    digest,
    validate,
)


def trace():
    age = (
        [0] * 50
        + [0, 1] * 12
        + [0, 1, 2, 3] * 6
        + [0] * 11
        + list(range(1, 18))
        + [0] * (N - 126)
    )
    stream = []
    for i, lag in enumerate(age):
        active = i < 112 or REARM <= i < HANDOFF
        event = "J" if i in (0, REARM) else "mouse" if i == HANDOFF else "-"
        move = active and lag == 0 and i not in (0, 1, REARM, REARM + 1)
        keys = 17 if i == 25 else 1 if move else 0
        stream.append(Tick(i, i - lag, event, active, keys, 0, -1.3 if move else 0, 0))
    return stream


def test_replay_validates_frame_order_and_releases():
    ticks = trace()
    validate(ticks, 193 * 3 * W * H)
    assert counts(ticks)["forward_jump_turn"] == 1
    assert ticks[112].age == 200
    assert ticks[111].active and not ticks[112].active
    assert not ticks[HANDOFF].active
    with pytest.raises(ValueError, match="length"):
        validate(ticks, 193 * 3 * W * H - 1)


@pytest.mark.parametrize(
    "i,edit",
    [
        (51, {"bits": 1}),
        (112, {"yaw": -1.0}),
        (120, {"active": True}),
        (126, {"bits": 17}),
        (129, {"event": "J"}),
        (REARM + 1, {"bits": 1}),
        (211, {"yaw": 1.2}),
        (HANDOFF + 2, {"active": True}),
        (17, {"released": 1}),
        (45, {"pitch": float("nan")}),
        (30, {"bits": 12}),
        (74, {"src": 72}),
    ],
)
def test_rejects_stale_or_uncleared_commands(i, edit):
    ticks = trace()
    ticks[i] = replace(ticks[i], **edit)
    with pytest.raises(ValueError):
        validate(ticks, 193 * 3 * W * H)


def test_report_and_video_refer_to_same_frozen_variant():
    summary = json.loads(Path("reports/motion-fresh-demo.json").read_text())
    assert summary["jar_sha256"] == JAR
    assert summary["charts_input_sha256"] == digest(REPORT)
    data = json.loads(REPORT.read_text())
    for speed in (True, False):
        assert chart(data, speed).size == (1536, 864)
    assert int(summary["video"]["nb_read_frames"]) == N
    assert float(summary["video"]["duration"]) == N / FPS
    assert Tick(**summary["coincident_example"]).triple
    c = summary["count"]
    assert c["forward_jump_turn"] >= 1 and c["jump"] >= c["forward_jump_turn"]
    assert c["unreleased"] == c["stale_input"] == c["input_while_disarmed"] == 0
