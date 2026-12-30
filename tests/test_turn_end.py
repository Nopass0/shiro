"""Causal endpoint tests. No audio device, model download, or user data."""

import queue
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from bench.turn_end_score import rank, score, summary
from shira.audio_worker import Audio
from shira.hearing import Listener
from shira.turn_end import BEACONS, Endpoint, isolated, quick_stop

RACE = BEACONS + 31
ONE = np.full(512, 1500, "<i2")
ZERO = np.zeros_like(ONE)


class FakeOnnx:
    def __init__(self, ids=(1, 2, 3, 4), weight=11):
        self.ids = ids
        self.weight = weight
        self.seen = []

    def run(self, _, feed):
        self.seen.append((feed["signal"].copy(), feed["state"]))
        scores = np.zeros((1, 10, 35), dtype="f")
        for i, j in enumerate(self.ids):
            scores[0, i, j] = self.weight
        scores[0, len(self.ids) :, 34] = 10.0
        return scores, feed["state"] + 1


def listener(*args):
    net = Listener.__new__(Listener)
    net.asr = FakeOnnx(*args)
    net.symbols = {1: "с", 2: "т", 3: "о", 4: "п", 5: "й", 6: "л", 33: " "}
    net.reset()
    net.frames = 2
    net.turn_scores = [np.ones((10, 35), dtype="f")]
    return net


def test_probe_never_commits_an_artificial_block_or_changes_main_logits():
    net = listener()
    state = net.state
    history = net.turn_scores
    pcm = np.full(4799, 300, "<i2")
    assert quick_stop(net, pcm)
    assert np.all(pcm == 300)
    assert net.state is state and not state.any()
    assert net.frames == 2 and net.prev == 34 and not net.buffer
    assert net.turn_scores is history and len(history) == 1 and np.all(history[0] == 1)
    assert net.asr.seen[0][0].shape == (1, 2400, 1)
    net.asr.ids = (1, 2, 3, 6)
    assert net.recognize(np.zeros(4800, "<i2")) == "стол"
    assert len(history) == 2 and np.all(net.state == 1)


@pytest.mark.parametrize(
    "seq,weight,ok",
    [
        ((1, 2, 3, 4), 11, True),
        ((1, 2, 3, 5), 11, True),
        ((1, 2, 3, 6), 11, False),
        ((1, 2, 3, 4), 4, False),
        ((), 11, False),
        ((1, 2, 3, 4, 33, 6), 11, False),
        ((1, 2, 3, 4), float("inf"), False),
    ],
)
def test_probe_is_one_high_confidence_word(seq, weight, ok):
    assert quick_stop(listener(seq, weight), ZERO) is ok


def test_unsuitable_blocks_rejected():
    for bad in (np.zeros(4800, "<i2"), np.zeros(255, "f"), ZERO[None, :]):
        with pytest.raises(ValueError):
            isolated(listener(), bad)
    with pytest.raises(ValueError):
        isolated(listener(), ZERO, 3)


def front():
    return SimpleNamespace(
        serial=9,
        active=True,
        duration=1,
        echo_ttl=0,
        trigger=0,
        ring={"mic": [ONE] * 14},
        last_prob=0.99,
        wave=ZERO.copy(),
    )


def feed(f, target, begin=1, end=16, race=RACE, gen=1):
    for frame in range(begin, end):
        f.duration = frame
        f.wave = np.full(((14 + frame - 1) * 512) % 4800, frame, "<i2")
        f.last_prob = 0.05 if frame > 5 else 0.99
        f.ring["mic"].append(ONE if frame <= 5 else ZERO)
        job = target.capture(f, race, gen)
        if job:
            yield job


def test_only_one_hit_per_active_short_turn_and_no_aliases():
    f = front()
    jobs = list(feed(f, Endpoint()))
    assert len(jobs) == 1
    name, serial, (race, generation, blocks, tail) = jobs[0]
    assert (name, serial, race, generation, blocks) == ("peek", 9, RACE, 1, 2)
    assert len(tail) == 640
    assert not np.shares_memory(tail, f.wave)


@pytest.mark.parametrize(
    "change", ["serial", "mic", "race", "simulation", "echo", "trigger", "inactive"]
)
def test_stale_partial_and_echo_suppressed(change):
    f = front()
    ep = Endpoint()
    assert not list(feed(f, ep, end=6))
    if change == "serial":
        f.serial += 1
    if change == "echo":
        f.echo_ttl = 4
    if change == "trigger":
        f.trigger = 1
    if change == "inactive":
        f.active = False
    race = 7 if change == "simulation" else RACE + int(change == "race")
    assert not list(feed(f, ep, begin=6, race=race, gen=2 if change == "mic" else 1))


def init():
    audio = Audio.__new__(Audio)
    audio.endpoint = Endpoint()
    audio.listen_id = 1
    audio.race = RACE
    audio.early_stop = True
    audio.min_id = 9
    audio.support = False
    audio.pause_lock = threading.RLock()
    audio.asr = queue.Queue(2)
    audio.front = front()
    audio.out = []
    audio.emit = audio.out.append
    return audio


def test_optional_hint_never_displaces_a_pending_job():
    audio = init()
    audio.asr.put("a")
    audio.asr.put("b")
    for frame in range(1, 17):
        audio.front.duration = frame
        audio.front.wave = np.zeros(((14 + frame - 1) * 512) % 4800, "<i2")
        audio.front.ring["mic"].append(ZERO if frame >= 5 else ONE)
        audio.front.last_prob = 0.1 if frame >= 5 else 0.99
        audio.try_endpoint()
    assert list(audio.asr.queue) == ["a", "b"]
    assert not audio.out


def test_no_early_brake_for_obsolete_generation_or_during_reset(monkeypatch):
    audio = init()
    job = next(feed(audio.front, audio.endpoint))
    dec = SimpleNamespace(serial=9, race=RACE, net=listener())
    audio.speculative_stop(dec, job)
    assert audio.out == [
        {"event": "race_brake", "id": 9, "race": RACE, "generation": 1}
    ]
    audio.out.clear()
    audio.early_stop = False
    audio.speculative_stop(dec, job)
    audio.early_stop = True
    audio.race += 1
    audio.speculative_stop(dec, job)
    audio.race = RACE
    dec.net.frames = 3
    audio.speculative_stop(dec, job)
    dec.net.frames = 2
    assert len(dec.net.asr.seen) == 1

    def cancel(*args):
        audio.listen_id += 1
        return True

    monkeypatch.setattr("shira.audio_worker.quick_stop", cancel)
    audio.speculative_stop(dec, job)
    assert not audio.out


def test_sweep_prioritizes_no_wrong_speculations_over_speed():
    cfg = {"rule": 5, "mode": "one", "last": 0.82, "floor": 0}
    probe = {
        "on": [5],
        "t": 320,
        "ms": 40,
        "votes": [[True, 0.89, 0.6], [False, 0.0, 0.0]],
    }
    pos = {"target": True, "probes": [probe], "base": 630}
    neg = {"target": False, "probes": [probe], "base": 640}
    bad = summary([pos, neg], cfg)
    good = summary([pos, neg], dict(cfg, last=0.95))
    assert rank(good) > rank(bad)
    assert bad["raw"]["extra_false"] == 0 and bad["raw"]["probe_false"] == 1
    result = score([pos, dict(pos, base=None)], cfg, 28)
    assert result["hits"] == 2 and result["within450"] == 2
    assert result["saved_total"] == 282


def test_waits_two_real_packets_and_rejects_return_of_speech():
    for continued in (False, True):
        f = front()
        ep = Endpoint()
        assert not list(feed(f, ep, end=8))
        assert ep.candidate == 7
        results = []
        for duration in (8, 9):
            f.duration = duration
            f.wave = np.concatenate([f.wave, ZERO])
            f.ring["mic"].append(ONE if continued else ZERO)
            f.last_prob = 0.9 if continued else 0.1
            if ep.capture(f, RACE, 1):
                results.append(duration)
        assert results == ([] if continued else [9])
        assert not list(feed(f, ep, begin=10))


@pytest.mark.parametrize("case", ["playback", "new_block", "loud", "voice", "nan"])
def test_only_validated_prefix_can_reach_asr(case):
    f, ep = front(), Endpoint()
    assert not list(feed(f, ep, end=8))
    assert ep.candidate == 7
    original = f.wave.copy()
    for frame in (8, 9):
        f.duration = frame
        f.echo_ttl = 3
        f.ring["mic"].append(ONE if case == "loud" else ZERO)
        f.wave = np.concatenate([f.wave, np.full(512, 17, "<i2")])
        if case == "new_block":
            f.wave = f.wave[:10]
        f.last_prob = {"voice": 0.40, "nan": np.nan}.get(case, 0.03)
        job = ep.capture(f, RACE, 1)
        if frame == 8 or case != "playback":
            assert job is None
        else:
            assert np.array_equal(job[2][-1], original)
            assert not np.shares_memory(f.wave, job[2][-1])
    assert ep.ticket is None and not ep.prefix
