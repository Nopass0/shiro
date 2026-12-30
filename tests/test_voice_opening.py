"""The optional aspiration must not replace a following word or an accent."""

from pathlib import Path

import numpy as np
import pytest

from bench.voice_opening import CHECK, CONTROLS, load_voice
from bench.voice_reactions_eval import Trace
from shira.mel_dialogue import pickup
from shira.mel_reactions import select, surprise_clock


def test_opening_clock_respects_accents_and_word_boundaries():
    assert select("О́й, я задумалась.", "calm") is None
    assert select("Ой, посмотр+и.", "calm") is None
    for _, text in CHECK:
        assert select(text, "calm") == "surprise"
    for _, kind, text in CONTROLS:
        assert (select(text, kind) != "surprise") or text.startswith("Ой!")
    spans = np.arange(12, 32, dtype="i8")
    for plain in ("ой, погоди.", "ой, правда?"):
        adjusted = surprise_clock(plain, spans, 1.09)
        np.testing.assert_array_equal(adjusted[:2], [14, 12])
        np.testing.assert_array_equal(adjusted[4:], spans[4:])
        assert 0 < adjusted[2] <= adjusted[3]
    for plain in ("ой! правда?", "ой. смотри."):
        assert surprise_clock(plain, spans, 1.09) is spans
    for plain in ("ой.", "ой, да", "ах, прости.", "мы ойкнули."):
        tiny = np.ones(len(plain), "i8")
        assert surprise_clock(plain, tiny, 1.09) is tiny
    np.testing.assert_array_equal(spans, np.arange(12, 32))


def test_pickup_inherits_register_and_stops_before_following_word():
    spans = np.array([14, 10, 6, 6, 12, 12])
    q = np.zeros((30, 4), "f")
    assert pickup(q, spans) is None
    q[:, 1:3] = 1
    low, taper, earlier, later = pickup(q, spans)
    q[18:, 0] = 0.46
    high, weight, a, b = pickup(q, spans)
    assert np.all(low[:12, 0] < high[:12, 0])
    np.testing.assert_array_equal(earlier, a)
    np.testing.assert_array_equal(later, b)
    np.testing.assert_array_equal(weight, taper)
    np.testing.assert_array_equal(high[13:], q[13:])
    assert not taper[13:].any()
    assert a.max() < 12 and 18 <= b.min()
    q[18:, 1] = 0
    assert pickup(q, spans) is None


BASE = Path("runs/mel90-base")


@pytest.mark.skipif(
    not (BASE / "mel/flow.onnx").is_file()
    or not Path("models/voice_reactions.npz").is_file(),
    reason="the voice opening test needs local cl15 inference graphs and profiles",
)
def test_spoken_opening_interruption_and_small_chunks():
    voice = load_voice(BASE, Path("models"))
    voice.fast_cpu = True
    trace = Trace(voice.synth)

    def test_case(*, initial, fluent, cue=True):
        voice.fluent = fluent
        voice.startup = initial
        trace.intro = None
        x = np.concatenate(
            list(
                voice.stream(
                    "Ой, а где мой карандаш?", "calm", expression={"reactions": cue}
                )
            )
        )
        return x.astype("i4"), trace.intro

    a, brief = test_case(initial=0, fluent=True)
    b, _ = test_case(initial=1.0, fluent=True)
    c, old = test_case(initial=0, fluent=False)
    assert np.max(np.abs(a - b)) <= 2
    assert brief.cut == 2 < old.cut
    assert len(brief.mel) < brief.speech_boundary
    assert old.speech_boundary == len(old.mel)
    assert 4 <= len(brief.mel) < len(old.mel)
    assert np.max(np.abs(a)) < 32000 and np.max(np.abs(c)) < 32000
    d, none = test_case(initial=0, fluent=False, cue=False)
    e, _ = test_case(initial=0, fluent=True, cue=False)
    assert none is None
    np.testing.assert_array_equal(d, e)
    stopped = False
    stream = voice.stream(
        "Ой, я совсем забыла напомнить.", "calm", cancel=lambda: stopped
    )
    assert len(next(stream)) > 0
    stopped = True
    assert list(stream) == []
