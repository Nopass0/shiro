"""Memory is consent-bound and separate from lexical recognition and actions."""

import base64
import queue
import threading
from pathlib import Path

import numpy as np
import pytest

from bench.known_signal_lab import recordings
from shira.audio_worker import Audio
from shira.familiar import Lane, Memory
from shira.known_sound import Head, Signature, Stream, enroll

MODEL = Path("models/known_audio.npz")


def obj(n, action, slot=0, source="desktop", generation=7):
    return {
        "cmd": "familiar",
        "generation": generation,
        "nonce": n,
        "source": source,
        "slot": slot,
        "action": action,
    }


def test_manual_isolated_query():
    a, b, c = recordings()
    ref = enroll(a)
    assert 0 < ref.size < 120_000
    clone = Signature.from_codes(ref.codes)
    assert clone.codes.nbytes == 1920
    assert all(
        np.array_equal(u, v) for u, v in zip(ref.features, clone.features, strict=True)
    )
    stream = Stream(clone, Head(MODEL))

    def feed(clip):
        return [s for x in clip.reshape(-1, 512) if (s := stream.step(x)) is not None]

    assert max(feed(b)) < stream.model.cut
    assert max(feed(c)) >= stream.model.cut
    assert stream.history.nbytes < 10000 and stream.buffer.nbytes < 10000
    assert enroll(np.zeros_like(a)) is None
    assert enroll(np.full_like(a, 32767)) is None
    with pytest.raises(ValueError):
        Signature.from_codes(np.zeros((48, 40), "u1"))
    with pytest.raises(ValueError):
        enroll(a.astype("f"))


def test_record_only_after_explicit_request_and_ignore_own_speech():
    demo, other, query = recordings()
    heard = []
    bank = Memory(MODEL, heard.append)
    job = (7, 1, 1, "desktop", "record")
    bank.allowed = job
    for x in demo.reshape(-1, 512):
        bank.step(job, x, False)
    assert not heard and not any(bank.saved)
    bank.start(job)
    bank.step(job, demo[:512], True)
    assert heard[-1]["kind"] == "playback" and not any(bank.saved)
    bank.start(job)
    for x in demo.reshape(-1, 512):
        bank.step(job, x, False)
    assert heard[-1]["kind"] == "stored" and bank.learn is None and not bank.job
    assert heard[-1]["saved"] == [False, True, False]
    job = (7, 2, 1, "mic", "listen")
    bank.start(job)
    for x in demo.reshape(-1, 512):
        bank.step(job, x, True)
    for x in other.reshape(-1, 512):
        bank.step(job, x, False)
    assert heard[-1]["kind"] == "listen"
    for _ in range(3):
        for x in query.reshape(-1, 512):
            bank.step(job, x, False)
    assert [e["kind"] for e in heard].count("match") == 1
    assert bank.job is None and bank.monitor is None
    assert all(
        set(item)
        <= {"event", "nonce", "generation", "kind", "slot", "source", "saved", "frames"}
        for item in heard
    )
    bank.close()
    assert not any(bank.saved)


def test_generation_actions_control_and_forget_while_muted():
    results = queue.Queue()
    lane = Lane(MODEL, results.put_nowait)
    try:
        for packet in [
            obj(1, "record", 3),
            obj(1, "listen", True),
            obj(1, "record", source="no"),
            obj(True, "record"),
            obj(2, "record", generation=10),
            obj(1, "move"),
        ]:
            lane.control(packet, 7)
        assert lane.thread is None
        lane.control(obj(8, "record"), 7)
        assert results.get(timeout=4)["kind"] == "record"
        lane.control(obj(7, "record", 1), 7)
        demo = recordings()[0]
        for x in demo.reshape(-1, 512):
            lane.packet("mic", x, False)
        assert lane.memory.fill == 0 and results.empty()
        for i, x in enumerate(demo.reshape(-1, 512)):
            lane.packet("desktop", x, False)
            if i % 8 == 7:
                assert results.get(timeout=4)["kind"] == (
                    "record" if i < 79 else "stored"
                )
        assert lane.memory.saved[0] is not None
        lane.control(obj(9, "listen"), 7)
        assert results.get(timeout=4)["kind"] == "listen"
        lane.reset()
        assert lane.current is None and not lane.feeding
        lane.control(obj(10, "forget", generation=0), 0)
        assert results.get(timeout=4)["saved"] == [False] * 3
        lane.control(obj(11, "listen", generation=8), 8)
        assert results.get(timeout=4)["kind"] == "empty"
    finally:
        lane.close()
        assert not lane.thread.is_alive()


def test_no_commit_on_cancel_during_fft(monkeypatch):
    arrived = threading.Event()
    release = threading.Event()
    results = queue.Queue()
    lane = Lane(MODEL, results.put_nowait)

    def delayed(pcm):
        arrived.set()
        assert release.wait(5)
        return enroll(pcm)

    monkeypatch.setattr("shira.familiar.enroll", delayed)
    try:
        lane.control(obj(9, "record"), 7)
        assert results.get(timeout=4)["kind"] == "record"
        for i, x in enumerate(recordings()[0].reshape(-1, 512)):
            lane.packet("desktop", x, False)
            if i % 8 == 7 and i < 79:
                assert results.get(timeout=4)["kind"] == "record"
        assert arrived.wait(5)
        lane.control(obj(10, "stop"), 7)
        release.set()
        event = results.get(timeout=5)
        assert (
            event["kind"] == "idle" and event["nonce"] == 10 and not any(event["saved"])
        )
    finally:
        release.set()
        lane.close()


def test_worker_accepts_only_current_source():
    class Feed:
        def __init__(self):
            self.ring = {"desktop": []}

        def packet(self, x, ref, source, playing):
            assert source == "desktop"
            self.ring["desktop"].append(x)

    out = queue.Queue()
    worker = Audio.__new__(Audio)
    worker.front = Feed()
    worker.listen_id = 7
    worker.models = MODEL.parent
    worker.emit = out.put_nowait
    worker.request(obj(2, "record"))
    try:
        assert out.get(timeout=5)["kind"] == "record"
        frame = {
            "cmd": "frame",
            "source": "desktop",
            "playing": True,
            "generation": 6,
            "pcm": base64.b64encode(np.zeros(512, "<i2").tobytes()).decode(),
        }
        worker.request(frame)
        assert out.empty()
        worker.request({**frame, "generation": 7})
        assert out.get(timeout=5)["kind"] == "playback"
    finally:
        worker.familiar.close()


def test_snapshot_after_commit_and_reject_stale_overwrite():
    events = queue.Queue()
    lane = Lane(MODEL, events.put_nowait)
    try:
        lane.control(obj(1, "record"), 7)
        assert events.get(timeout=4)["kind"] == "record"
        for i, x in enumerate(recordings()[0].reshape(-1, 512)):
            lane.packet("desktop", x, False)
            if i % 8 == 7:
                assert events.get(timeout=4)["kind"] == (
                    "stored" if i == 79 else "record"
                )
        old = lane.memory.saved[0]
        assert old is not None
        lane.reset(50, 3)
        snapshot = events.get(timeout=4)
        assert snapshot == {
            "event": "familiar",
            "kind": "snapshot",
            "generation": 50,
            "nonce": 3,
            "saved": [True, False, False],
        }
        lane.control(obj(3, "forget", generation=50), 50)
        assert lane.memory.saved[0] is old
        lane.control(obj(4, "record", generation=50), 50)
        event = events.get(timeout=4)
        assert event["kind"] == "occupied" and event["saved"][0]
        assert (
            not lane.feeding
            and lane.memory.saved[0] is old
            and lane.memory.learn is None
        )
        lane.control(obj(5, "forget", generation=50), 50)
        assert not any(events.get(timeout=4)["saved"])
        lane.reset(0, 6)
        assert events.get(timeout=4) == {
            "event": "familiar",
            "kind": "snapshot",
            "generation": 0,
            "nonce": 6,
            "saved": [False] * 3,
        }
    finally:
        lane.close()


def test_setup_while_fft_in_progress(monkeypatch):
    started = threading.Event()
    unblock = threading.Event()

    def delayed(signal):
        started.set()
        assert unblock.wait(5)
        return enroll(signal)

    monkeypatch.setattr("shira.familiar.enroll", delayed)
    received = queue.Queue()
    lane = Lane(MODEL, received.put_nowait)
    try:
        lane.control(obj(1, "record"), 7)
        assert received.get(timeout=4)["kind"] == "record"
        for i, x in enumerate(recordings()[0].reshape(-1, 512)):
            lane.packet("desktop", x, False)
            if i % 8 == 7 and i < 79:
                assert received.get(timeout=4)["kind"] == "record"
        assert started.wait(4)
        lane.reset(0, 2)
        snapshot = received.get(timeout=4)
        assert (
            snapshot["kind"] == "snapshot"
            and snapshot["nonce"] == 2
            and not any(snapshot["saved"])
        )
        unblock.set()
        lane.control(obj(3, "listen", generation=8), 8)
        assert received.get(timeout=4)["kind"] == "empty"
        assert not any(lane.memory.saved)
    finally:
        unblock.set()
        lane.close()
