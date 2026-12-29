"""No microphone, model downloads or desktop required."""

from __future__ import annotations

import queue
import threading
from pathlib import Path

import numpy as np
import pytest

from bench.playout import summary
from bench.playout_report import compare, measure
from shira.audio_worker import Audio
from shira.playout import MAX_HOLD_MS, Lead, cpu_budget


def packet(stamps=(120, 478, 540), sizes=(6144, 6144, 6144), hold=125):
    row = {
        "ms": list(stamps),
        "samples": list(sizes),
        "rate": 24000,
        "hint_ms": hold,
        "finished_ms": stamps[-1] + 0.8,
    }
    row.update(summary(row))
    return row


def test_start_time_obeys_previous_data_only():
    reserve = Lead()
    assert reserve.suggest(110, 256) == 0
    assert 0 < reserve.suggest(600, 256) <= MAX_HOLD_MS
    reserve.finish(850)
    assert reserve.suggest(122, 683) == 0
    reserve.finish(786)
    assert reserve.suggest(122, 683) == MAX_HOLD_MS
    for _ in range(500):
        reserve.finish(120)
    reserve.finish(float("nan"))
    assert len(reserve.history) == 6
    assert reserve.suggest(122, 683) == 0
    assert reserve.suggest(float("nan"), 256) == 0
    assert cpu_budget() >= 1


def test_bound_and_early_release():
    r = packet()
    assert r["min_buffer_ms"] == 102
    assert measure(r, False)["deficit_ms"] == 102
    assert measure(r, True) == {
        "start_ms": 245,
        "deficit_ms": 0.0,
        "cost_ms": 125,
        "gaps": 0,
    }
    tiny = packet(stamps=(441,), sizes=(160,), hold=300)
    assert measure(tiny, True)["cost_ms"] == pytest.approx(0.8)
    two = packet(stamps=(40, 70), sizes=(1600, 11000), hold=300)
    assert measure(two, True)["cost_ms"] == 30
    for k, v in (
        ("ms", [0, 100, 10]),
        ("rate", 13000),
        ("samples", [4096]),
        ("hint_ms", -1),
    ):
        with pytest.raises(ValueError):
            measure({**r, k: v}, True)


def test_continuous_times_conserve_pcm_and_gap_bound():
    rng = np.random.default_rng(872621)
    rows = []
    for _ in range(80):
        x = rng.integers(1, 12)
        row = packet(
            tuple(rng.uniform(5, 520, x).cumsum().tolist()),
            tuple(rng.integers(1200, 23333, x).tolist()),
            int(rng.integers(0, 301)),
        )
        rows.append(row)
        p = measure(row, True)
        assert p["cost_ms"] <= MAX_HOLD_MS
        assert p["deficit_ms"] == pytest.approx(
            max(0, row["min_buffer_ms"] - p["cost_ms"]), abs=0.0011
        )
    data = compare(
        {
            "rows": rows,
            "identity": "fixture",
            "load_ms": 20,
            "cancelled": {},
            "warm": {"rtf": []},
        }
    )
    assert data["raw"]["total_deficit_ms"] >= data["guarded"]["total_deficit_ms"]


def test_worker_cancels_without_waiting_for_reserve(tmp_path, monkeypatch):
    class Fake:
        sample_rate = 24000
        identity = "fixture"

        def __init__(self, base: Path, threads: int):
            assert base == tmp_path and 1 <= threads <= 2

        def stream(self, text, *, cancel, **_):
            yield np.ones(512, dtype="<i2")
            if text == "first":
                assert unblock.wait(2)
                assert cancel()
            yield np.ones(90, dtype="<i2")

    (tmp_path / "mel").mkdir()
    monkeypatch.setattr("shira.mel_sampler.DesktopVoice", Fake)
    monkeypatch.setattr(Lead, "suggest", lambda *_: MAX_HOLD_MS)
    events = queue.Queue()
    unblock = threading.Event()
    worker = Audio(tmp_path, tmp_path, events.put)

    def next_event(name):
        event = events.get(timeout=4)
        assert event["event"] == name, event
        return event

    try:
        worker.request({"cmd": "warm"})
        assert next_event("speaker")["identity"] == "fixture"
        worker.request({"cmd": "speak", "text": "first", "token": 12})
        assert next_event("pcm")["reserve_ms"] == MAX_HOLD_MS
        worker.request({"cmd": "cancel", "token": 13})
        worker.request({"cmd": "speak", "text": "next", "token": 13})
        unblock.set()
        assert next_event("pcm")["token"] == 13
        assert next_event("pcm")["reserve_ms"] == 0
        assert next_event("finished")["token"] == 13
        assert events.empty()
    finally:
        unblock.set()
        worker.close()
    assert not any(t.is_alive() for t in worker.threads)


def test_automatic_delivery_uses_real_session_events():
    from bench.playout import CASES, STIMULI, delivery
    from shira.affect import Affect

    controller = Affect(Path("models"), clock=lambda: 0.0)
    assert controller.model is not None
    assert set(STIMULI) == {s[0] for s in CASES}
    rows = [
        delivery(controller, name, style, i) for i, (name, style, _) in enumerate(CASES)
    ]
    assert len({r["expression"]["intent"] for r in rows}) >= 6
    assert max(r["rate"] for r in rows) > min(r["rate"] for r in rows)
    assert delivery(None, "hello", "neutral", 0) == {"style": "neutral"}
    assert all(-1 <= r["expression"]["tone"] <= 1 for r in rows)
