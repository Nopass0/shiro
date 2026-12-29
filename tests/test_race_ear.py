"""Correctness, use of pre-roll, and the boundary of the simulated race."""

import itertools
import queue
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from shira.audio_worker import Audio
from shira.duplex import Decoder
from shira.hearing import Listener
from shira.race_ear import ALPHABET, BLANK, NAMES, OTHER, RaceEar, ctc, evidence, intent
from shira.race_gate import verify
from shira.race_prefix import marginal


def near(text, s=-21):
    a = np.full((len(text) * 2 + 6, 35), s, np.float32)
    a[:, BLANK] = 0
    for i, ch in enumerate(text):
        j = 2 * i + 3
        a[j, BLANK] = -19
        a[j, ALPHABET.index(ch)] = 0
    return a


def collapse(path):
    return "".join(ALPHABET[k] for k, _ in itertools.groupby(path) if k != BLANK)


def test_short_paths_repeat_and_blank():
    names = tuple(
        "".join(s) for k in range(4) for s in itertools.product("аб", repeat=k)
    )
    for n in range(1, 7):
        x = np.random.default_rng(152 + n).normal(size=(n, 3))
        p = np.exp(x)
        p /= p.sum(axis=1, keepdims=True)
        idx = [0, 1, BLANK]
        logp = np.full((n, 35), -np.inf)
        logp[:, idx] = np.log(p)
        exact = {s: 0.0 for s in names}
        for path in itertools.product(idx, repeat=n):
            key = collapse(path)
            if key in exact:
                exact[key] += np.exp(logp[np.arange(n), path]).prod()
        np.testing.assert_allclose(
            np.exp(marginal(logp, names, ALPHABET)), list(exact.values()), rtol=2.0e-6
        )
        # The original padded graph is specified only for nonempty phrases.
        np.testing.assert_allclose(
            np.exp(ctc(logp, names[1:])), list(exact.values())[1:], rtol=2.0e-6
        )


def test_repeat_does_not_advance_without_a_blank():
    p = np.full((3, 35), -np.inf)
    p[:, 0] = 0
    names = ("а", "аа", "б")
    assert np.exp(marginal(p, names, ALPHABET)).tolist() == [1.0, 0.0, 0.0]
    p[1, [0, 34]] = [-np.inf, 0]
    assert np.exp(marginal(p, names, ALPHABET)).tolist() == [0.0, 1.0, 0.0]


def test_all_words_match_in_both_algorithms():
    for group in (NAMES, OTHER):
        for n in (10, 20, 45, 80, 120):
            x = np.random.default_rng(287 + n).normal(-8, 2, (n, 35)).astype(np.float32)
            np.testing.assert_allclose(
                marginal(x, group, ALPHABET), ctc(x, group), rtol=5e-6, atol=4e-4
            )
    for q in NAMES:
        p = near(q)
        first = evidence(q, p, shared=False)
        second = evidence(q, p)
        assert first[:2] == second[:2] == (intent(q), q)
        np.testing.assert_allclose(first[2], second[2], rtol=2e-5, atol=2e-5)


def test_uncertainty_and_prohibitions():
    m = RaceEar(Path("models/race_ear.npz"))
    p = near("смени цвет")
    assert verify(m, "смени цвет", p) is None
    p[3 + 2 * 6, ALPHABET.index("с")] = -0.07
    assert verify(m, "смени цвет", p) == 9
    for q in (
        "нет не трогай",
        "не меняй цвет",
        "стой",
        "стоп",
        "не смени цвет",
        "    ",
        "отмена",
        "пауза",
        "нельзя",
    ):
        assert m.suggest(q, p) is None
    assert not m.suggest("чередуй", np.zeros((126, 35)))
    assert not m.suggest("чередуй", np.zeros((3, 35)))
    assert not m.suggest("чередуй", np.zeros((16, 34)))
    assert not m.suggest("чередуй", np.full((40, 35), np.nan))
    assert verify(m, "смени цвет", np.full((40, 35), np.nan)) == 9
    assert marginal(np.full((135, 35), -3.0), NAMES, ALPHABET) is None


def test_lost_negative_prefix_and_conflicting_evidence():
    m = RaceEar(Path("models/race_ear.npz"))
    cmd = "чередуй цвета"
    assert verify(m, cmd, None) == 9
    assert verify(m, "как успехи", None) is None
    assert verify(m, cmd, near(cmd)) is None
    assert verify(m, cmd, near("не " + cmd)) == 9
    lost = near("не " + cmd)
    # Greedy CTC drops every initial character. A path through 'не '
    # remains very nearly as plausible as the affirmative command.
    lost[[3, 5, 7], BLANK] = 0.3
    assert collapse(lost.argmax(axis=1)) == cmd
    assert verify(m, cmd, lost) == 9
    fake = SimpleNamespace(suggest=lambda *_: {"text": cmd, "class": 7})
    for pre in ("н ", "ни ", "нет ", "без ", "не ", "е "):
        assert verify(fake, pre + cmd, near(cmd)) == 9


def test_command_and_statement_share_an_acoustic_suffix():
    m = RaceEar(Path("models/race_ear.npz"))
    for command, sentence in [
        ("чередуй цвета", "чередую цвета"),
        ("смени цвет", "сменив цвет"),
        ("поменяй ворота", "поменял ворота"),
        ("оставь этот цвет", "оставив этот цвет"),
    ]:
        assert verify(m, command, near(command)) is None
        assert verify(m, command, near(sentence)) == 9
        scores = near(sentence)
        np.testing.assert_allclose(
            ctc(scores, (command, sentence)),
            marginal(scores[::-1], (command[::-1], sentence[::-1]), ALPHABET),
            rtol=3e-6,
            atol=4e-5,
        )


def test_cannot_load_corrupt_head(tmp_path):
    with np.load("models/race_ear.npz", allow_pickle=False) as data:
        original = dict(data)
    for field, value in (
        ("scale", np.zeros(16, np.float32)),
        ("bias", np.array([np.nan], np.float32)),
        ("w", np.zeros((12, 15), np.float32)),
        ("read", np.ones(12, np.float64)),
        ("threshold", np.array([0.0, -1.0], np.float32)),
    ):
        np.savez(tmp_path / "bad", **{**original, field: value})
        with pytest.raises(ValueError):
            RaceEar(tmp_path / "bad.npz")


def test_listener_storage_is_opt_in_and_is_erased():
    listener = Listener.__new__(Listener)
    pred = np.zeros((1, 10, 35), np.float32)
    pred[:, :, 34] = 1.0
    listener.asr = SimpleNamespace(run=lambda *a: (pred, listener.state))
    listener.reset()
    pcm = np.zeros(4800, "<i2")
    listener.recognize(pcm)
    assert listener.turn_scores is None
    listener.reset()
    listener.turn_scores = []
    for _ in range(12):
        listener.recognize(pcm)
    assert sum(a.nbytes for a in listener.turn_scores) == 16800
    listener.recognize(pcm)
    assert listener.turn_scores is None
    listener.reset()
    assert not listener.frames and listener.turn_scores is None


def test_decoder_stale_packets_stop_and_session(monkeypatch):
    class Fake:
        def reset(self):
            self.buffer = ""
            self.frames = 0
            self.quiet = 50
            self.turn_scores = None

        def recognize(self, pcm):
            if self.turn_scores is not None:
                self.turn_scores.append(near("смени цвет"))
            self.frames += 1
            self.buffer = "смени цвет"
            return self.buffer

    events = []
    calls = []
    monkeypatch.setattr("shira.race_gate.verify", lambda *a: calls.append(1) or 9)
    d = Decoder(Fake(), events.append, object())
    for serial, session, k in [
        (3, None, 0),
        (4, 7, 0),
        (5, 0, 0),
        (6, 8, 1),
        (7, 2, 12),
    ]:
        d.consume(("start", serial, session))
        d.consume(("part", serial - 1, None))
        d.consume(("finish", serial, (k, False)))
    heard = [e for e in events if e["event"] == "heard"]
    assert [e["id"] for e in heard] == [3, 4, 5, 7]
    assert [e.get("race") for e in heard] == [None, 7, None, 2]
    assert [e.get("race_vote") for e in heard] == [None, 9, None, 9]
    assert len(calls) == 2
    assert any(e["event"] == "stop" and e["id"] == 6 for e in events)
    assert not d.net.turn_scores


def test_first_frame_waits_for_decoder_and_superseded_setup_is_dropped(
    monkeypatch, tmp_path
):
    class Probe:
        def __init__(self, *args, **kwargs):
            started.set()
            if not resume.wait(5.0):
                raise RuntimeError("timeout")

        def reset(self):
            self.turn_scores = None

    class Front:
        def __init__(self, *args):
            self.serial = 0
            self.scene_epoch = 0

        def cancel(self):
            self.serial += 1
            self.scene_epoch += 1
            worker.queue_asr(("reset", self.serial, None))

    started, resume = threading.Event(), threading.Event()
    monkeypatch.setattr("shira.audio_worker.Listener", Probe)
    monkeypatch.setattr("shira.audio_worker.Front", Front)
    events = queue.Queue()
    worker = Audio(tmp_path, tmp_path, events.put)
    try:
        worker.request({"cmd": "setup", "generation": 1})
        assert started.wait(5)
        assert events.empty()
        worker.request({"cmd": "race", "serial": 23, "generation": 1})
        assert worker.race == 23
        worker.request({"cmd": "setup", "generation": 2})
        worker.request({"cmd": "race", "serial": 24, "generation": 1})
        assert worker.race == 0
        resume.set()
        assert events.get(timeout=5) == {"event": "ready", "generation": 2}
        worker.request({"cmd": "input_reset"})
        worker.request({"cmd": "setup", "generation": 0})
        assert events.get(timeout=5) == {"event": "ready", "generation": 0}
    finally:
        resume.set()
        worker.close()


def test_only_scored_literals_get_motor_authority():
    class Fake:
        def reset(self):
            self.buffer = ""
            self.frames = 0
            self.quiet = 50
            self.turn_scores = None

        def recognize(self, pcm):
            if self.turn_scores is not None:
                self.turn_scores.append(
                    np.array_split(near("чередуй цвета"), 3)[self.frames]
                )
            self.frames += 1
            self.buffer = "чередуй цвета"
            return self.buffer

    for ear, expected in [(object(), 7), (None, None)]:
        events = []
        d = Decoder(Fake(), events.append, ear)
        d.consume(("start", 1, 66))
        d.consume(("finish", 1, (0, False)))
        heard = next(e for e in events if e["event"] == "heard")
        assert heard["race"] == 66
        assert heard.get("race_vote") == expected
