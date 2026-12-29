"""The gesture profile can be tested offline without any reference WAV files."""

from __future__ import annotations

import queue
import threading
from pathlib import Path

import numpy as np
import pytest

from bench.voice_gestures_eval import BASE, check
from shira.audio_worker import Audio
from shira.mel_gestures import COMMANDS, FIELDS, KINDS, Gestures, _percussion
from shira.mel_sampler import DesktopVoice

SOURCE = "44069a7bec1383d13f0e3549b41d104f5b9a0f48f3d1a4f0a5e70b922e5196a5"
PROFILE = Path("models/voice_gestures.npz")


@pytest.fixture
def model():
    return Gestures.load(PROFILE, SOURCE)


def test_only_parameters_and_normalizers(model, tmp_path):
    assert model is not None
    assert Gestures.load(tmp_path / "missing.npz", SOURCE) is None
    assert Gestures.load(PROFILE, "0" * 64) is None
    with np.load(PROFILE, allow_pickle=False) as z:
        assert set(z.files) == set(FIELDS) | {"version", "source", "kinds"}
        assert tuple(z["kinds"].tolist()) == KINDS
    assert (
        sum(x.size for k, x in model.params.items() if k.endswith(("_weight", "_bias")))
        == 59960
    )
    for key, value in (
        ("mu", np.nan),
        ("sigma", 0),
        ("frames", 241),
        ("i_weight", np.inf),
    ):
        bad = model.params[key].copy()
        bad.flat[0] = value
        with pytest.raises(ValueError):
            Gestures(SOURCE, {**model.params, key: bad})


def test_vocal_commands_have_finite_and_controllable_clocks(model):
    for name in COMMANDS:
        normal = model.render(name, [0] * 4)
        slow = model.render(name, [-1] * 4, 0.82, 31)
        fast = model.render(name, [1] * 4, 1.2, 31)
        assert 14 <= len(fast) < len(normal) < len(slow) <= 305
        assert normal.shape[1] == 100
        assert (
            np.isfinite(normal).all()
            and np.isfinite(fast).all()
            and np.isfinite(slow).all()
        )
        np.testing.assert_array_equal(fast, model.render(name, [1] * 4, 1.2, 31))
        same = model.render(name, [1] * 4, 1.2, 32)
        assert not np.array_equal(fast, same)
    with pytest.raises(ValueError, match="unknown"):
        model.render("gasp! потом", [0] * 4)
    for variant in (None, 1.0, -1, 1 << 64):
        with pytest.raises(ValueError, match="variant"):
            model.render("ahem", [0] * 4, variant=variant)
    for ctrl in ([0], [0, 0, 0, float("inf")]):
        with pytest.raises(ValueError, match="controls"):
            model.render("sigh", ctrl)


def test_percussion_preserves_attack_count():
    mel = np.full((80, 100), -7.0, "f")
    mel[[2, 11, 36, 52, 68, 78]] = 3.5
    for n in range(64, 102):
        for bend in (-0.031, 0, 0.031):
            y = _percussion(mel, n, bend)
            assert len(y) == n and np.count_nonzero(y[:, 0] > 0) == 6


def test_worker_separates_speech_gestures_and_generation(tmp_path, monkeypatch):
    log = queue.Queue()
    release = threading.Event()

    class Response:
        gestures = True
        identity = SOURCE
        sample_rate = 24000

        def __init__(self, base, threads):
            assert base == tmp_path

        def gesture(self, name, *, variant, cancel, **opts):
            assert variant == 44 and name == "whistle" and opts["tone"] == -0.2
            yield np.ones(513, "<i2")
            assert release.wait(3)
            assert cancel()
            yield np.ones(77, "<i2")

        def stream(self, text, **opts):
            # The exact command in ordinary text must still be spoken.
            assert text == "whistle"
            yield np.ones(340, "<i2")

    monkeypatch.setattr("shira.mel_sampler.DesktopVoice", Response)
    (tmp_path / "mel").mkdir()
    worker = Audio(tmp_path, tmp_path, log.put)

    def event(kind):
        packet = log.get(timeout=5)
        assert packet["event"] == kind, packet
        return packet

    try:
        worker.request(
            {
                "cmd": "speak",
                "token": 44,
                "text": "свист",
                "tone": -0.2,
                "gesture": "whistle",
            }
        )
        assert event("speaker")["rate"] == 24000
        assert event("pcm")["token"] == 44
        worker.request({"cmd": "cancel", "token": 45})
        worker.request({"cmd": "speak", "token": 45, "text": "whistle"})
        release.set()
        assert event("pcm")["token"] == 45
        assert event("finished")["token"] == 45
        worker.request({"cmd": "speak", "token": 46, "text": "bad", "gesture": True})
        assert event("error")["reason"] == "ValueError"
        assert log.empty()
    finally:
        release.set()
        worker.close()


@pytest.mark.skipif(
    not (BASE / "mel/vocos.onnx").is_file(), reason="needs local cl15 graphs"
)
def test_gesture_streaming_and_identity(model):
    voice = DesktopVoice(BASE, threads=1, calibrated=False, reactions=False)
    with pytest.raises(ValueError, match="profile"):
        list(voice.gesture("ack"))
    assert voice.identity == SOURCE
    voice.gestures = model
    for rate in (0.82, 1.2):
        assert check(voice, "clicks", {"rate": rate, "variant": 109})["attacks"] == 2
    a = check(voice, "whistle", {})
    b = check(voice, "whistle_low", {})
    assert a["ridge_hz"] > b["ridge_hz"]
    for settings in ({}, {"rate": 0.82, "variant": 2}, {"rate": 1.2, "variant": 51}):
        assert check(voice, "warble", settings)["turns"] >= 2
    done = False
    it = voice.gesture("whistle", cancel=lambda: done)
    assert len(next(it)) > 0
    done = True
    assert not list(it)
    assert not list(voice.gesture("chuckle", cancel=lambda: True))


@pytest.mark.parametrize(
    "question",
    [
        "Ши́ро, а можешь, пожалуйста, свистнуть мне как птичка?",
        "Широ, посвисти по-птичьи.",
        "А ты сможешь свистнуть как соловей, пожалуйста?",
        "Shiro, теперь свистни трелью!",
        "Свистни с трелью.",
        "Можешь посвистеть птичьей трелью?",
    ],
)
def test_warble_direct_request(question):
    from shira.vocal import vocal_request

    assert vocal_request(question) == ("cue", ("warble", "Свист трелью"))


def test_warble_does_not_swallow_other_sounds_or_work():
    from shira.vocal import vocal_request

    for text in (
        "Как свистнуть трелью?",
        "Не свисти по-птичьи.",
        "Можешь свистнуть трелью и открыть окно?",
        "Отыщи фразу «свистни трелью».",
    ):
        assert vocal_request(text) == (None, None)
    for text, command in (
        ("Свистни с переливом", "swoop"),
        ("Свистни пониже", "whistle_low"),
        ("Свистни", "whistle"),
        ("Сделай трель губами", "trill"),
    ):
        assert vocal_request(text)[1][0] == command
