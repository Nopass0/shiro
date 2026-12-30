"""Prosody for partial answers without buffering the next fragment."""

import queue
import threading
from pathlib import Path

import numpy as np
import pytest

from bench.voice_clock import BASE
from bench.voice_emphasis import active
from shira.audio_worker import Audio
from shira.mel_boundaries import Boundaries
from shira.mel_clusters import Clusters
from shira.mel_emphasis import SOURCE
from shira.mel_packet import BREAKS, TAIL, Ending, control, observation, terminal
from shira.speakable import boundary

MODELS = Path("models")
FIRST = "Я уже открыла соседнюю папку, "
SECOND = "чтобы найти нужную фотографию."


@pytest.fixture
def bridge(tmp_path, monkeypatch):
    incoming = queue.Queue()
    events = queue.Queue()
    release = threading.Event()

    class Voice:
        sample_rate = 24000
        identity = SOURCE
        gestures = True

        def __init__(self, base, threads):
            assert base == tmp_path

        def stream(self, text, *, cancel, **options):
            assert self.turn_pauses is True
            incoming.put(
                (text, options.get("prior_mark"), options.get("continues", False))
            )
            if text == "exception,":
                raise ValueError("broken")
            if text == "empty,":
                return
            yield np.ones(10, "<i2")
            if text == "wait,":
                assert release.wait(4)
                assert cancel()
                yield np.ones(7, "<i2")

        def gesture(self, name, **opts):
            assert "prior_mark" not in opts and "continues" not in opts
            yield np.ones(16, "<i2")

    monkeypatch.setattr("shira.mel_sampler.DesktopVoice", Voice)
    (tmp_path / "mel").mkdir()
    w = Audio(tmp_path, tmp_path, events.put)

    def next_event(kind):
        item = events.get(timeout=5)
        assert item["event"] == kind, item
        return item

    def speak(text, *, token=8, last=True, **kw):
        w.request(dict(cmd="speak", token=token, text=text, last=last, **kw))

    try:
        w.request({"cmd": "warm"})
        next_event("speaker")
        yield w, speak, incoming, next_event, events, release
    finally:
        release.set()
        w.close()


@pytest.mark.parametrize("punct", [",", ";", ":", ".", "!", "?", "…"])
def test_continuation_for_one_token_in_verified_order(bridge, punct):
    _, speak, incoming, receive, events, _ = bridge
    first = FIRST.rstrip(" ,") + punct + "  "
    speak(first, last=False)
    # The consumer must emit audio before the next text has even arrived.
    assert receive("pcm")["token"] == 8
    speak(SECOND)
    receive("pcm")
    receive("finished")
    speak(SECOND)
    receive("pcm")
    receive("finished")
    assert events.empty()
    assert incoming.get_nowait() == (first, None, True)
    assert incoming.get_nowait() == (SECOND, punct if punct in BREAKS else None, False)
    assert incoming.get_nowait() == (SECOND, None, False)


@pytest.mark.parametrize(
    "cause",
    ["new_token", "same_token_cancel", "gesture", "exception", "empty", "malformed"],
)
def test_no_prior_mark_leaks_across_a_break(bridge, cause):
    w, speak, incoming, receive, events, _ = bridge
    speak(FIRST, last=False)
    receive("pcm")
    assert incoming.get_nowait() == (FIRST, None, True)
    if cause == "same_token_cancel":
        w.request({"cmd": "cancel", "token": 8})
    elif cause == "gesture":
        speak("свист,", gesture="whistle", last=False)
        receive("pcm")
    elif cause == "malformed":
        with pytest.raises(ValueError):
            speak("", last=False)
    elif cause in ("exception", "empty"):
        speak(cause + ",", last=False)
        assert incoming.get(timeout=5) == (cause + ",", ",", True)
        if cause == "exception":
            assert receive("error")["part"] == "speech"
    token = 9 if cause == "new_token" else 8
    speak(SECOND, token=token)
    assert receive("pcm")["token"] == token
    receive("finished")
    assert events.empty()
    assert incoming.get_nowait() == (SECOND, None, False)


def test_cancel_drops_current_audio_queued_text_and_marker(bridge):
    w, speak, incoming, receive, events, release = bridge
    speak("wait,", last=False)
    receive("pcm")
    speak(FIRST, last=False)
    w.request({"cmd": "cancel", "token": 8})
    speak(SECOND)
    release.set()
    assert receive("pcm")["token"] == 8
    receive("finished")
    assert events.empty()
    assert incoming.get_nowait() == ("wait,", None, True)
    assert incoming.get_nowait() == (SECOND, None, False)
    assert incoming.empty()


@pytest.mark.skipif(
    not (BASE / "mel/flow.onnx").is_file(), reason="needs local cl15 runtime"
)
def test_acoustic_markers_use_verified_clauses_without_affecting_standalone_turns(
    monkeypatch,
):
    assert boundary(FIRST + SECOND) == len(FIRST)
    v = active(BASE, MODELS)
    v.clusters = Clusters.load(MODELS / "voice_clusters.npz", v.identity)
    v.boundaries = Boundaries.load(MODELS / "voice_boundaries.npz", v.identity)
    v.fast_cpu = False
    seen = []
    original = v.synth._condition

    def condition(text, kind, stop):
        cfg = v.synth.settings
        seen.append((text[-1], cfg["link_incoming"], cfg["link_outgoing"], cfg["cue"]))
        return original(text, kind, stop)

    monkeypatch.setattr(v.synth, "_condition", condition)

    def onset(t, **kwargs):
        stream = v.stream(t, **kwargs)
        try:
            return next(stream)
        finally:
            stream.close()

    a = onset(FIRST)
    assert seen[-1][:3] == (".", False, False)
    b = onset(FIRST, continues=True)
    assert seen[-1][:3] == (",", False, True)
    assert not np.array_equal(a, b)
    onset(SECOND, prior_mark=",")
    assert seen[-1] == (".", True, False, None)
    np.testing.assert_array_equal(onset(FIRST), a)
    assert seen[-1][:3] == (".", False, False)
    for kwargs in ({"mode": "angry"}, {"mode": "elated"}):
        onset(FIRST, continues=True, **kwargs)
        assert seen[-1][:3] == (".", False, False)
    for text in (FIRST.replace("папку", "п+апку"), FIRST.replace("папку", "па́пку")):
        np.testing.assert_array_equal(onset(text), onset(text, continues=True))
    v.numbers = True
    for t in ("Получается 55.", "Получается 53.", "Сейчас 42!"):
        np.testing.assert_array_equal(onset(t), onset(t, prior_mark=","))
    v.boundaries = None
    np.testing.assert_array_equal(onset(FIRST), onset(FIRST, continues=True))


def test_frozen_panels_use_only_verified_text_boundaries():
    from bench.voice_packet import CASES, TRANSFER, fragments

    assert len(CASES) == len(TRANSFER) == 24
    assert len(set(CASES.values()) | set(TRANSFER.values())) == 48
    for name, (style, text) in {**CASES, **TRANSFER}.items():
        parts = fragments(text)
        assert len(parts) in (2, 3) and "".join(parts) == text, name
        assert style and all(p.strip() for p in parts)


def test_legacy_voice_receives_no_extended_parameters(tmp_path, monkeypatch):
    calls = []
    events = queue.Queue()

    class LegacyVoice:
        def __init__(self, base, threads):
            assert base == tmp_path

        def stream(self, text, *, style, rate, cancel):
            assert not cancel()
            calls.append(text)
            yield np.ones(123, "<i2")

    monkeypatch.setattr("shira.audio_worker.Voice", LegacyVoice)
    worker = Audio(tmp_path, tmp_path, events.put)
    try:
        worker.request({"cmd": "speak", "token": 8, "text": FIRST, "last": False})
        assert events.get(timeout=5)["identity"] == "vits"
        assert events.get(timeout=5)["event"] == "pcm"
        worker.request({"cmd": "speak", "token": 8, "text": SECOND})
        assert events.get(timeout=5)["event"] == "pcm"
        assert events.get(timeout=5)["event"] == "finished"
        assert events.empty() and calls == [FIRST, SECOND]
    finally:
        worker.close()


@pytest.mark.parametrize("frequency", [153, 197, 246, 301, 383])
def test_synthesized_edge_is_bounded_and_drops_all_samples(frequency):
    signal = np.rint(
        8500 * np.sin(np.arange(33000) * (2 * np.pi * frequency / 24000))
    ).astype("<i2")
    samples = np.r_[signal, np.zeros(3000, "<i2")]
    ending = Ending()
    for pcm in [
        samples[:350],
        samples[350:24000],
        samples[24000:25000],
        samples[25000:],
    ]:
        ending.add(pcm)
        assert len(ending.samples) <= TAIL
    expected = observation(samples)
    assert expected is not None and ending.finish() == expected
    assert not ending.samples.size and ending.finish() is None
    assert abs(245 * 2 ** (expected[0] / 12) - frequency) < 1
    assert abs(expected[1] - 20 * np.log10(8500 / (32768 * np.sqrt(2)))) < 0.4


def test_unreliable_or_unrelated_marks_cannot_transfer_register():
    assert observation(np.zeros(24000, "<i2")) is None
    assert observation(np.arange(24000, dtype="<i2")) is None
    assert observation(np.arange(420, dtype="<i2")) is None
    assert terminal("Хорошо, ", "auto", None) == ","
    for t, mode in (
        ("Про́верю,", "auto"),
        ("Пров+ерю,", "auto"),
        ("Проверю,", "elated"),
        ("Проверю?", "auto"),
    ):
        assert terminal(t, mode, None) is None
    q = np.ones((120, 4), "f")
    q[:, 0] = 0.0
    a = control(q, outgoing=False, previous=(2.5, -20.0))
    b = control(q, outgoing=False, previous=(-5.5, -33.0))
    for head, low in zip(a, b, strict=True):
        assert head[0] > low[0]
        assert np.all(head[32:] == 0) and np.all(low[32:] == 0)
    for outgoing in [True, False]:
        for t in (None, (1.0, -25.0), (-30.0, -140.0), (float("nan"), 0.0)):
            pitch, level = control(q, outgoing=outgoing, previous=t)
            assert pitch.shape == level.shape == (len(q),)
            assert np.all(-2.61 <= pitch) and np.all(pitch <= 3.36)
            assert np.all(-3.16 <= level) and np.all(level <= 5.01)
