"""One-turn voice commands, calibrated emotional contours and fallback."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from bench.voice_clock import BASE
from bench.voice_emphasis import active, solve
from shira.affect import Affect
from shira.mel import letters
from shira.mel_emphasis import (
    MODES,
    SOURCE,
    WEIGHTS,
    automatic_mode,
    basis,
    contour,
    controls,
    nearest,
    soften_register,
    timing,
)
from shira.mel_sampler import interpretation
from shira.vocal import read_aloud


@pytest.mark.parametrize(
    "text,expected",
    (
        ("Ши́ро, скажи очень сердито: «Сколько можно!»", ("angry", "Сколько можно!")),
        ("Широ, повтори вОстОрженно, «Нашла!»", ("elated", "Нашла!")),
        ("Shiro, произнеси с восторгом: 'Мой дом!'", ("elated", "'Мой дом!'")),
        ("Скажи зло – я наста́иваю!", ("angry", "я наста́иваю!")),
        ("Пожалуйста, прочти сердитым голосом: „Ух ты!“.", ("angry", "Ух ты!")),
        ("Скажи гневно: да.\nНет!", ("angry", "да.\nНет!")),
        ("скажи со злостью мы будем ждать", ("angry", "мы будем ждать")),
        ("Скажи с радостью: Ш+иро!", ("elated", "Ш+иро!")),
        ("Объясни фразу «скажи гневно», пожалуйста.", None),
        ("Не говори злости.", None),
        ("Скажи радостное слово", None),
        ("скажи сердито", None),
        ("скажи с восторгом: «».", None),
        ("Скажи радостно…", None),
        ("Ты можешь повторить это громче?", None),
    ),
)
def test_read_aloud(text, expected):
    assert read_aloud(text) == expected


@pytest.mark.parametrize(
    "quoted",
    (
        "удали документ",
        "выбери первую кнопку",
        "найди на экране красный квадрат",
        "засмейся",
    ),
)
def test_request_contains_only_speech_even_with_attached_screen(quoted):
    from shira.worker import Local

    obj = SimpleNamespace(search=Mock(), boards=Mock(), actions=Mock())
    request = {"text": f"Широ, повтори очень сердито: «{quoted}»", "screen": {"id": 3}}
    reply = Local.ask(obj, request, lambda: False)
    assert reply == {
        "route": "voice",
        "voice_only": True,
        "read_aloud": "angry",
        "text": quoted,
        "status": "done",
    }
    obj.actions.cancel.assert_called_once()
    obj.actions.begin.assert_not_called()
    obj.search.begin.assert_not_called()
    obj.boards.begin.assert_not_called()
    request["text"] = "Скажи гневно: " + "а" * 1501
    assert "read_aloud" not in Local.ask(obj, request, lambda: False)
    request["text"] = "Скажи радостно: мой код подтверждения"
    assert "read_aloud" not in Local.ask(obj, request, lambda: False)


def test_automatic_uses_only_high_confidence_states():
    state = Affect(Path("models"), clock=lambda: 0.0)
    get = lambda result: automatic_mode("auto", result["expression"])
    assert get(state.ingest(activity="game", outcome="success")) == "elated"
    assert get(state.snapshot(90.0)) is None
    state.reset()
    state.feedback("playful")
    assert get(state.ingest(activity="puzzle", outcome="success")) == "elated"
    assert get(state.ingest(interrupted=True)) is None
    state.reset()
    state.feedback("serious")
    assert get(state.ingest(activity="game", outcome="success")) is None
    request = {"intent": "ликуя", "delivery": "bright", "tone": 0.9, "strength": 0.81}
    for kwargs in [
        {"delivery": "calm"},
        {"tone": -0.8},
        {"strength": 0.4},
        {"tone": np.inf},
        {"strength": True},
        {"nuance": False},
        {"intent": "с досадой"},
        {"intent": "внимательно"},
    ]:
        assert automatic_mode("auto", request | kwargs) is None
    request = {
        "intent": "сердито",
        "delivery": "annoyed",
        "tone": -0.88,
        "strength": 0.94,
    }
    assert automatic_mode("auto", request) == "angry"
    assert automatic_mode("auto", request | {"delivery": "calm"}) is None
    assert automatic_mode("auto", request | {"intent": "с досадой"}) is None
    assert automatic_mode("neutral", request) is None
    assert automatic_mode("elated", request) == "elated"


@pytest.mark.parametrize("mode", list(MODES))
def test_marked_delivery_bounded(mode):
    kind, v = interpretation("sad", -0.2, {"intent": "с интересом"}, mode)
    assert kind == MODES[mode]
    u, code = controls(kind, v)
    assert u.dtype == code.dtype == np.float32
    assert np.max(abs(u)) <= 2 and np.min(code) >= 0 and code.sum() <= 3.00001
    rng = np.random.default_rng(301)
    for n in (1, 2, 4, 35, 868):
        q = rng.uniform(-2.8, 2.8, (n, 4)).astype("f")
        phase = rng.uniform(size=n)
        dist = rng.normal(size=n) * 8
        target, gain, gate = contour(kind, q, phase, dist)
        assert target.dtype == np.float32
        assert np.max(abs(target[:, 0] - q[:, 0])) <= 0.87
        np.testing.assert_array_equal(target[:, 1:], q[:, 1:])
        muted = q[:, 1] <= -0.19
        np.testing.assert_array_equal(target[muted], q[muted])
        assert np.all(gate[muted] == 0) and np.all(np.isfinite(gain))


def test_stressed_distance_and_short_phrases():
    _, h = letters("м+ама м+ыла.")
    d = np.array([2, 4, 1, 2, 0, 1, 4, 1, 3, 1])
    # Centers at hops 4 and 12. Time is odd on the coarse clock.
    np.testing.assert_array_equal(nearest(h, d, 8), [-3, -1, 1, 3, -3, -1, 1, 3])
    a = timing("joy", "мама мыла.", h, d, 1.09)
    assert (a - d).tolist() == [0, 1, 0, 0, 0, 0, 1, 0, 0, 0]
    assert np.all(nearest(np.zeros_like(h), d, 10) > 100)
    y = np.full(60, 34)
    assert timing("joy", "а" * 60, np.ones((60, 12)), y, 1.09) is y


def test_fit_is_stable_and_deterministic():
    x = basis(np.linspace(0, 1, 509), np.linspace(-300, 300, 509) % 31 - 15)
    y = x @ WEIGHTS[1]
    z = y.copy()
    z[0] = 1.0e4
    w = np.ones(len(x))
    w[0] = 0.0
    beta = solve(x, z, w)
    np.testing.assert_array_equal(beta, solve(x, y, w))
    assert np.mean(abs(x @ beta - y)) < 0.1


@pytest.mark.skipif(
    not (BASE / "mel" / "flow.onnx").exists(), reason="needs local cl15 runtime"
)
def test_live_modes_are_ephemeral_and_interruptible():
    v = active(BASE, Path("models"))
    v.fast_cpu = False
    text = "Я нашла вторую часть картины!"

    def generate(mode, **kw):
        return np.concatenate(list(v.stream(text, mode=mode, seed=123, **kw)))

    neutral = generate("neutral")
    joy = generate("joy")
    strong = generate("elated")
    assert not np.array_equal(joy, strong)
    state = {"intent": "ликуя", "delivery": "bright", "tone": 0.8, "strength": 0.9}
    np.testing.assert_array_equal(strong, generate("auto", expression=state))
    assert v.synth.settings["automatic"] is None
    stop = []
    stream = v.stream(text, mode="angry", cancel=lambda: bool(stop))
    assert len(next(stream))
    assert v.synth.settings["marked"] == "angry"
    stop.append(True)
    assert not list(stream)
    np.testing.assert_array_equal(neutral, generate("neutral"))
    assert v.synth.settings["marked"] is None
    assert v.identity == SOURCE
    v.identity = "0" * 64
    np.testing.assert_array_equal(joy, generate("elated"))


def test_soft_register_tracks_phrase_and_preserves_fully_voiced_intervals():
    q = np.array(
        [
            [0.64, 1.1, 0.7, 0.0],
            [0.79, 1.1, 0.7, 0.0],
            [0.72, 1.1, 0.7, 0.0],
            [0.0, -0.28, 0.6, 0.0],
        ],
        dtype="f",
    )
    gate = np.array([1.0, 1.0, 1.0, 0.0], dtype="f")
    high = q.copy()
    high[:3, 0] += 0.33
    before = high.copy()
    y = soften_register(q, high, gate)
    assert y.dtype == np.float32
    np.testing.assert_array_equal(high, before)
    np.testing.assert_allclose(y[:3, 0], high[:3, 0] - 0.28, atol=1e-6)
    np.testing.assert_allclose(np.diff(y[:3, 0]), np.diff(high[:3, 0]), atol=1e-6)
    np.testing.assert_array_equal(y[:, 1:], high[:, 1:])
    np.testing.assert_array_equal(y[-1], high[-1])
    low = high.copy()
    low[:3, 0] -= 0.77
    np.testing.assert_array_equal(soften_register(q, low, gate), low)
    weak = q.copy()
    weak[2, 2] = 0.29
    np.testing.assert_array_equal(soften_register(weak, high, gate), high)
    np.testing.assert_array_equal(soften_register(q[:2], high[:2], gate[:2]), high[:2])
