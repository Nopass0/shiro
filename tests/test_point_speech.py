"""Checks use only invented words and CTC paths, never a microphone."""

import base64
import hashlib
import queue
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bench.point_speech_data import audit, items
from bench.point_speech_fit import SPLITS
from shira.audio_worker import Audio
from shira.camera import Camera
from shira.duplex import Decoder
from shira.one_value import BLANK, IDS
from shira.point_speech import (
    PointSpeech,
    choose,
    decode,
    encode,
    label,
    reply,
    request,
    shortlist,
)
from shira.spoken_screen import TARGET, candidates, glyphs, rank


def blocks(s):
    seq = [i for c in s for i in (IDS[c], BLANK)]
    seq.extend([BLANK] * (-len(seq) % 10))
    x = np.full((len(seq), 35), -16.0, np.float32)
    x[np.arange(len(seq)), seq] = 0.0
    return list(x.reshape(-1, 10, 35))


def test_partitions():
    audit()
    for part, expected in SPLITS.items():
        assert hashlib.sha256(repr(items(part)).encode()).hexdigest() == expected


def test_private_queries():
    assert request("где отчёт") == ("где", "отчет")
    assert not request("Где отчёт?")
    assert label("  Режим   Рисования ") == "режим рисования"
    for payload in (
        "не надо",
        "ещё отчёт",
        "нажми левой",
        "открой окно",
        "покажи меню",
        "пароль",
        "отмени это",
        "найди меню",
        "слово или текст",
        "  меню",
        "с номером 123",
        "привет\n",
        "mеню",
        "стоп",
    ):
        assert not request("найди " + payload)
    for s, expected in (
        ("K реестру", "к реестру"),
        ("постаbka", "поставка"),
        ("ATM", "atm"),
    ):
        assert glyphs(s) == expected
    assert not label(glyphs("ATM"))


def test_bounded_message():
    text = "найди приоритет"
    x = blocks(text)
    payload = encode(text, x)
    assert payload
    assert np.allclose(decode(text, payload), np.concatenate(x))
    assert decode("покажи приоритет", payload) is None
    assert decode(text, payload + "\x00") is None
    assert not encode(text, x * 5)
    assert not encode(text, [])
    assert not encode(text, [np.zeros((10, 35), dtype="i")])
    assert not encode(text, [np.full((10, 35), np.nan)])
    assert not encode(text, [np.ones((10, 35))])
    assert not encode(text, [np.full((10, 35), -20)])
    assert decode(text, base64.b64encode(bytes(1400)).decode()) is None
    assert decode(text, True) is None
    assert decode(text, "a" * 17000) is None


def test_spoken_duplicate_and_no_actions():
    state = {
        "mean": np.zeros(43),
        "scale": np.ones(43),
        "0.weight": np.zeros((1, 43)),
        "0.bias": np.array([-5.0]),
    }
    state["0.weight"][0, 5] = 12.0
    net = SimpleNamespace(
        pick=lambda s, x, words: choose(shortlist(s, x, words), state, 0.75)
    )
    text = "найди отчет"
    x = np.concatenate(blocks(text))
    single = [(0.1, 0.1, 0.3, 0.2, "отчет", 0.92)]
    duplicate = [(0.1, 0.4, 0.3, 0.5, "отчёт", 0.93)]
    near = [(0.1, 0.6, 0.3, 0.7, "отчеты", 0.95)]
    a = candidates(single + near)
    matched = rank(net, text, x, a)
    assert matched["found"] and matched["bbox"] == [0.1, 0.1, 0.3, 0.2]
    assert matched["label"] == TARGET and "отчет" not in str(matched)
    assert not matched["unique"] and not matched["safe"] and matched["hint"]
    assert not rank(net, text, x, candidates(single + duplicate + near))["found"]
    assert not rank(net, text, x, candidates(near))["found"]
    assert not rank(net, text, x, single * 49)["found"]
    assert not rank(net, text, x, [(*single[0][:5], 0.71)])["found"]
    assert len(candidates(single + single + near)) == 2


def test_empty_or_tampered_model(tmp_path):
    path = tmp_path / "broken.npz"
    np.savez(path, threshold=0.01)
    with pytest.raises(ValueError):
        PointSpeech(path)


def test_private_decoder_never_reaches_questions_or_actions():
    class Input:
        def reset(self):
            self.frames = 5
            self.quiet = 23
            self.buffer = ""
            self.turn_scores = None

        def recognize(self, x):
            self.frames += 1
            self.buffer = word
            self.turn_scores = blocks(word)
            return word

    for word in ("покажи отчет", "приблизь", "открой приложение", "нажми слово"):
        out = []
        d = Decoder(Input(), out.append)
        d.consume(("start", 3, ("point", 42, ())))
        assert d.net.score_limit == 18
        d.consume(("part", 3, None))
        d.consume(("finish", 3, (0, False)))
        assert len(out) == 1 and d.net.turn_scores is None
        result = out[0]
        assert result == reply(3, 42, word, blocks(word), False)
        assert result["event"] == "pointed" and "text" not in result
        assert ("data" in result) == (word == "покажи отчет")
        assert ("guide" in result) == (word == "приблизь")
        assert "raw" not in reply(3, 42, word, blocks(word), True)


def test_scoped_to_audio_setup_and_mic_mode():
    source = Audio.__new__(Audio)
    source.asr = queue.Queue()
    source.listen_id = 7
    source.race = 0
    source.support = False
    source.front = SimpleNamespace(active=False)
    source.pause_lock = threading.RLock()
    source.pause = SimpleNamespace(clear=lambda: None)
    req = {"cmd": "support", "generation": 7, "chat": False, "pointer": 839}
    source.request(req)
    for serial in (1, 2):
        source.queue_asr(("start", serial, None))
        assert source.asr.get_nowait() == ("start", serial, ("point", 839, ()))
    source.request(dict(req, generation=6, pointer=109))
    assert source.pointer == 839
    for param in ({"chat": True}, {"row": True}, {"pointer": False}, {"pointer": -4}):
        source.request({**req, **param})
        assert source.pointer == 0


def test_worker_no_fallback(monkeypatch):
    w = Camera(Path(".local"), Path("models"))
    text = "где слово"
    event = reply(54, 42, text, blocks(text), False)
    packet = {
        "cmd": "camera",
        "op": "watch",
        "seq": 3,
        "stream": 42,
        "target": TARGET,
        "hint": True,
        "width": 256,
        "height": 180,
        "rgb": base64.b64encode(bytes(256 * 180 * 3)).decode(),
        "spoken": {k: event[k] for k in ("raw", "data")},
    }
    for override in (
        {"hint": False},
        {"stream": True},
        {"target": "слово"},
        {"spoken": None},
        {"spoken": {"raw": "где письмо", "data": event["data"]}},
        {"choose_row": True},
    ):
        with pytest.raises(ValueError):
            w.inspect({**packet, **override})

    class Index:
        complete = True
        caption = "слово"

        def __call__(self, frame, cancel):
            return [(0.06, 0.12, 0.3, 0.26, self.caption, 0.95)]

        def clear(self):
            pass

    index = Index()
    monkeypatch.setattr(w.watcher, "index", index)
    net = SimpleNamespace(pick=lambda *args: (0, 0.91))
    monkeypatch.setattr(w.watcher, "spoken", net)
    predicted = w.inspect(packet)
    assert predicted["found"] and predicted["source"] == "spoken-label"
    assert w.watcher.last is None and "слово" not in str(predicted)
    index.caption = "Пароль"
    assert w.inspect(packet)["protected"] and w.watcher.stream is None
    index.caption = "Слово"
    index.complete = False
    assert not w.inspect(packet)["found"]


def test_spoken_layout_balanced_by_query():
    from bench.point_speech_fit import displays

    seen = {}
    for n, _, mode, labels, answer in displays("dev", paired=True):
        if mode == "present":
            assert labels.count(labels[answer]) == 1
            seen[n] = list(labels), answer
        elif mode in ("duplicate", "absent"):
            orig, target = seen[n]
            assert answer == -1 and len(orig) == len(labels)
            assert sum(a != b for a, b in zip(orig, labels, strict=True)) == 1
            assert labels.count(orig[target]) == (2 if mode == "duplicate" else 0)
    assert len(seen) == 240 and len({len(r[0]) for r in seen.values()}) > 12


def test_unrelated_caption_count_cannot_change_any_feature_or_score():
    raw = "где корзина"
    x = np.concatenate(blocks(raw))
    words = ["корзина", "коробка", "размер страницы"]
    short = shortlist(raw, x, words)
    assert short is not None and short.features.shape == (2, 43)
    for size in (3, 4, 8, 12, 13, 14, 15, 16, 23, 45, 48):
        more = shortlist(raw, x, words + ["местоположение"] * (size - 3))
        assert more is not None and more.names == short.names
        assert np.array_equal(more.features, short.features)
    model = PointSpeech(Path("models/point_speech.npz"))
    original = model.pick(raw, x, words)
    assert original == model.pick(raw, x, words + ["местоположение"] * 30)
