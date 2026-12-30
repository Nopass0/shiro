"""One-shot private field dictation. Queue mismatches must never route text."""

from __future__ import annotations

import hashlib
import queue
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bench.slot_examples import groups, rows
from bench.slot_report import PIN, WEIGHT
from shira.audio_worker import Audio
from shira.duplex import Decoder
from shira.race_ear import ALPHABET, BLANK
from shira.slot_ear import Readback, display, evidence, exact, fields

WEIGHTS = Path("models/slot_ear.npz")
KEYS = ("имя", "город")


def letters(text):
    codes = [i for c in text for i in (ALPHABET.index(c), BLANK)]
    codes.extend([BLANK] * (-len(codes) % 10))
    out = np.full((len(codes), 35), -50, np.float32)
    out[np.arange(len(codes)), codes] = 0.0
    return out


def test_corpus_disjoint():
    prior = set()
    for part, expected in PIN.items():
        vals = {z.casefold().replace("ё", "е") for g in groups(part) for z in g}
        assert not prior.intersection(vals)
        prior.update(vals)
        items = rows(part)
        assert hashlib.sha256(repr(items).encode()).hexdigest() == expected
        assert all((t["voice"] == "dmitri") == (part == "test") for t in items)


def test_weights_and_exact_spans():
    assert hashlib.sha256(WEIGHTS.read_bytes()).hexdigest() == WEIGHT
    q = "имя ника город рязань"
    assert exact(q, KEYS) == ("ника", "рязань")
    assert exact("проеКт октябрь срок завтра", ["проект", "срок"]) is None
    assert exact("тема письмо время семь утра", ["тема", "время"]) == (
        "письмо",
        "семь утра",
    )
    assert exact("кодовое слово зелёный свет", ["кодовое_слово"]) == ("зелёный свет",)
    y = evidence(q, KEYS, letters(q))
    assert not y.repaired and y.features.shape == (63,)
    assert display(y.values, y.keys) == ["Ника", "Рязань"]
    net = Readback(WEIGHTS)
    score = net.predict(y.features)
    assert 0 <= score <= 1
    np.testing.assert_allclose(
        net.predict(np.stack([y.features] * 3)), [score] * 3, atol=1e-6
    )
    z = "именика город рязань"
    a = evidence(z, KEYS, letters(z))
    assert a.repaired and a.values == ("ника", "рязань")
    assert not evidence(z, KEYS, letters(q))
    assert not evidence(z, KEYS, np.ones((45, 35)))
    assert not evidence(z, KEYS, np.full((270, 35), np.nan))
    assert not evidence(z, KEYS, np.zeros((271, 35)))


@pytest.mark.parametrize(
    "labels",
    [
        [],
        [""],
        ["имя", "имя"],
        ["темы", "темы"],
        ["x"],
        ["тест1"],
        ["имя\n"],
        ["пароль"],
        [None],
        ["имя"] * 9,
        "имя",
    ],
)
def test_unsupported_labels(labels):
    assert not fields(labels)


@pytest.mark.parametrize(
    "q",
    [
        "стоп",
        "вместо имя анна город пенза",
        "имя анна город пенза нет я передумал",
        "продолжай",
        "имя алиса имя мария",
        "город рязань имя ника",
        "имя не мария город тула",
        "имя мария город нажми кнопку",
        "имя открыть город пароль",
        "имя никита город",
        "имя яна затем город омск",
        "имя ирина или анна город омск",
        "имя игорь город рязань отправь",
        "имя анна город омск город тверь",
        "имя анна город омск не надо",
    ],
)
def test_negative_speech(q):
    assert exact(q, KEYS) is None
    assert evidence(q, KEYS, letters(q)) is None


def test_one_shot_mode_resets_and_never_crosses_to_chat():
    obj = SimpleNamespace(
        listen_id=9,
        race=0,
        support=False,
        row=False,
        pause_lock=threading.RLock(),
        asr=queue.Queue(6),
        front=SimpleNamespace(active=False),
    )
    activate = {"cmd": "form", "nonce": 35, "fields": list(KEYS), "generation": 9}
    Audio.request(obj, activate)
    assert obj.form == ("form", 35, KEYS)
    Audio.queue_asr(obj, ("start", 2, None))
    assert obj.form is None
    Audio.queue_asr(obj, ("start", 3, None))
    assert obj.asr.get_nowait() == ("start", 2, ("form", 35, KEYS))
    assert obj.asr.get_nowait() == ("start", 3, None)
    single = {**activate, "nonce": 36, "fields": ["имя"], "single": True}
    Audio.request(obj, single)
    assert obj.form == ("single", 36, ("имя",))
    Audio.queue_asr(obj, ("start", 4, None))
    assert obj.asr.get_nowait() == ("start", 4, ("single", 36, ("имя",)))
    assert obj.form is None
    for wrong in ({"fields": list(KEYS)}, {"single": 1}, {"fields": ["проект"]}):
        Audio.request(obj, {**single, **wrong})
        assert obj.form is None
    for k in ("race", "support", "row"):
        setattr(obj, k, 1)
        Audio.request(obj, activate)
        assert obj.form is None
        setattr(obj, k, 0)
    obj.front.active = True
    Audio.request(obj, activate)
    assert obj.form is None
    obj.front.active = False
    Audio.request(obj, dict(activate, generation=7))
    assert obj.form is None


class Dummy:
    def __init__(self, q):
        self.q = q

    def reset(self):
        self.frames = 0
        self.quiet = 24
        self.turn_scores = None
        self.buffer = ""

    def recognize(self, x):
        self.buffer = self.q
        self.frames += 1
        return self.q


def test_decoder_no_general_hypothesis_even_on_failure():
    for q in ("имя мария город пенза", "запомни имя нина", "открой браузер", ""):
        events = []
        dec = Decoder(Dummy(q), events.append)
        dec.consume(("start", 15, ("form", 55, KEYS)))
        dec.consume(("part", 15, None))
        dec.consume(("finish", 15, (0, False)))
        assert events == [{"event": "dictated", "id": 15, "nonce": 55}]
        assert dec.form is None and dec.net.turn_scores is None
    events = []
    dec = Decoder(Dummy("стоп"), events.append)
    dec.consume(("start", 17, ("form", 56, KEYS)))
    dec.consume(("part", 17, None))
    dec.consume(("finish", 17, (0, False)))
    assert any(e["event"] == "stop" for e in events)
    assert all(e["event"] in ("stop", "ended") for e in events)
