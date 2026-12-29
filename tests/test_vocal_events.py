"""The optional public sound head, without access to microphones or user files."""

from __future__ import annotations

import queue
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from shira.audio_worker import Audio
from shira.duplex import Front
from shira.events import SPEECH, WARN, SoundScene, Tags, choose, features, listen_for
from shira.sound_tags import KEY, NEVER, combine
from shira.worker import Local


@pytest.mark.parametrize(
    "q,code",
    [
        ("Сообщи, когда кто-то закашляется", 42),
        ("Скажи, когда будет кашель", 42),
        ("Сообщи, когда кто-то засмеётся", 13),
        ("Сообщи, когда кто-то шмыгнет носом", 45),
        ("Скажи, если услышишь свист", 35),
        ("Дай знать, если кто-то чихнёт", 44),
        ("Сообщи мне, если кто-нибудь вздохнёт", 23),
        ("Дай знать, когда кто-нибудь прочистит горло", 43),
    ],
)
def test_watch(q, code):
    assert code in listen_for(q)


def test_optional_head_and_hash(tmp_path):
    assert Tags.optional(tmp_path) is None
    (tmp_path / KEY).write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        Tags.optional(tmp_path)
    tags = Tags.optional(Path("models"))
    assert tags.w["project_weight"].shape == (48, 1545)
    x = np.random.default_rng(42).uniform(size=(3, 1545)).astype("f")
    p = tags.posterior(x)
    assert p.shape == (3, 17)
    assert np.allclose(p.sum(1), 1)
    np.testing.assert_allclose(
        p, np.stack([tags.posterior(row) for row in x]), atol=1.0e-5
    )
    for key, value in tags.w.items():
        copy = value.copy()
        copy.flat[0] = np.nan
        with pytest.raises(ValueError):
            Tags({**tags.w, key: copy})


def test_open_sounds_and_rejection():
    tags = Tags.optional(Path("models"))
    y = np.zeros(521, "f")
    y[44] = 0.42
    p = np.zeros(17, "f")
    p[5] = 0.98
    for k in WARN | {349, 350, 302, 389, 383}:
        assert k in NEVER
        assert tags.proposal(y, p, (k, 0.40, "general")) is None
    for k in (132, 378, 485, 353):
        assert tags.proposal(y, p, (k, 0.55, "general")) is None
    y[0] = 0.99
    v = tags.proposal(y, p, (0, 0.99, "general"))
    assert not tags.accept(v, tags.rule)
    assert tags.refine((0, 0.99, "general"), v) == (0, 0.99, "general")
    for k in (15, 16):
        assert tags.proposal(y, np.eye(17, dtype="f")[k], (0, 0.9, "general")) is None
    y.fill(0)
    y[294] = 0.92
    assert tags.proposal(y, np.eye(17, dtype="f")[12], (294, 0.92, "general")) is None


def test_causal_correction_never_promotes_a_warning_or_alters_it():
    rule = Tags.optional(Path("models")).rule
    p = np.eye(17, dtype="f")[3]
    t = (3, 0.92, 0.1, 0.6, 0.12)
    current = (43, 0.72, "general")
    for code in NEVER | SPEECH:
        event = (code, 0.4, "general")
        x = (event, p, t, event)
        y = (current, p, t, current)
        assert combine(x, y, SPEECH, rule) == event
    y = ((42, 0.95, "general"), np.eye(17, dtype="f")[2], None, current)
    k, conf, origin = combine((current, p, t, current), y, SPEECH, rule)
    assert k == 43 and conf < 0.2 and origin == "uncertain"


def test_general_model_remains_usable_without_specialist():
    z = np.zeros(521, "f")
    z[317] = 0.82
    h = np.zeros(1024, "f")
    w = {"matrix": np.zeros((11, 1545), "f"), "offset": np.zeros(11, "f")}
    assert np.isfinite(features(z, h)).all()
    assert choose(z, h, w) == choose(z, h, w, None)
    assert choose(z, h, w)[0] == 317
    scene = SoundScene.__new__(SoundScene)
    scene.history = {k: deque(maxlen=4) for k in ("mic", "desktop")}
    scene.names = [""] * 521
    scene.tags = None
    scene.w = w
    for _ in range(6):
        r = scene.observe(z, h, "mic")
        assert r["alarm"] and not r["silent"]
    assert len(scene.history["mic"]) == 4 and not scene.history["desktop"]
    scene.reset()
    assert all(not v for v in scene.history.values())


def test_desktop_own_speech_not_in_next_window():
    front = Front.__new__(Front)
    front.frames = {"desktop": 0}
    front.ring = {"desktop": deque(maxlen=31)}
    captured = []
    front.ambient = lambda _, x: captured.append(x)
    loud = np.full(512, 12500, dtype="<i2")
    quiet = np.zeros(512, dtype="<i2")
    for _ in range(31):
        front.packet(loud, source="desktop", playing=True)
    for _ in range(10):
        front.packet(quiet, source="desktop", playing=False)
    assert not captured
    for _ in range(10):
        front.packet(loud, source="desktop", playing=False)
    assert len(captured) == 1 and not captured[0][:-5120].any()


def test_scene_clears_gaps_and_stale_generations(monkeypatch):
    a = Audio.__new__(Audio)
    a.front = SimpleNamespace(
        frames={"mic": 31, "desktop": 31}, scene_epoch=4, serial=3
    )
    a.scene = queue.Queue(10)
    a.listen_id, a.closed, a.models, a.base = 9, False, None, None
    observed = []
    a.emit = observed.append

    class Mock:
        def __init__(self, *args):
            self.history = {"mic": [], "desktop": []}

        def analyze(self, x, source):
            self.history[source].append(x)
            return {"length": len(self.history[source]), "source": source}

    monkeypatch.setattr("shira.audio_worker.SoundScene", Mock)
    a.queue_event("mic", 1)
    a.front.scene_epoch += 1
    a.queue_event("mic", 2)
    a.queue_event("desktop", 3)
    a.front.frames["mic"] += 10
    a.front.frames["desktop"] += 20
    a.front.serial += 1
    a.queue_event("mic", 4)
    a.queue_event("desktop", 5)
    a.scene.put_nowait(None)
    a.classify()
    assert [v["length"] for v in observed] == [1, 1, 2, 1]


def test_one_shot_notice_has_no_action_or_input():
    events = []
    app = Local.__new__(Local)
    app.inputs = {"mic"}
    app.emit = events.append
    app.observations = deque(maxlen=6)
    app.affect = SimpleNamespace(ingest=lambda **kw: None)
    reply = app.observation("скажи если услышишь смех")
    assert reply["route"] == "sound" and app.watch
    e = {"code": 13, "source": "mic", "label": "смех", "confidence": 0.88}
    app.ambient(dict(e, source="desktop"))
    app.ambient(dict(e, confidence=0.18, silent=True))
    assert app.watch
    app.ambient(e)
    app.ambient(e)
    assert app.watch is None
    assert [s["event"] for s in events].count("alert") == 1
    assert not any("action" in s or "target" in s for s in events)
