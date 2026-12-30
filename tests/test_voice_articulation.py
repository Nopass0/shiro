"""Offline tests for optional short-reply diagnostics and correction boundaries."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bench.voice_articulation import frication, make
from shira.articulation import ArticulatedFront, lead, margins, split_intro
from shira.mel import letters
from shira.mel_stream import StreamingSynth
from shira.ru_front import RussianFront


@pytest.mark.parametrize("prefix", ("от", "приот", "за", "вс", "при", "у"))
@pytest.mark.parametrize("ending", ("", "сь"))
def test_stem_stress(prefix, ending):
    spelling = prefix + "крою" + ending
    result = ArticulatedFront().stress(spelling)
    assert result == prefix + "кр+ою" + ending + "."
    assert result.replace("+", "") == spelling + "."


@pytest.mark.parametrize("s", ("откро+ю", "открою́", "О́ткрою", "закрою́сь", "пр+икрою"))
def test_manual_stress_wins(s):
    front = ArticulatedFront()
    expected = RussianFront().stress(s)
    assert expected.count("+") == 1
    assert front.stress(s) == expected


@pytest.mark.parametrize(
    "s",
    (
        "покрою",
        "выкрою",
        "раскрою",
        "я крою",
        "перекрою",
        "откроет",
        "открой",
        "закрыл",
        "закроем",
        "ещё",
        "Книга.xlsx, 24 строки.",
        "Я в Широ.",
    ),
)
def test_other_words_and_normalization_unchanged(s):
    assert ArticulatedFront().stress(s) == RussianFront().stress(s)


@pytest.mark.parametrize(
    "text", ("я тут.", "я жду!", "я скаж+у?", "я сплю", "я в+ижу.")
)
def test_only_boundary_slots_can_change(text):
    value = lead(text)
    assert value == ", " + text
    assert lead(value) == value
    ids = letters(value)[0]
    spans = np.full(len(ids), 8, np.int64)
    spans[:4] = [8, 7, 11, 1]
    original = spans.copy()
    result = margins(value, spans)
    assert result.dtype == original.dtype and not np.shares_memory(result, spans)
    assert result[:4].tolist() == [0, 4, 11, 3]
    np.testing.assert_array_equal(result[4:], spans[4:])
    np.testing.assert_array_equal(spans, original)
    np.testing.assert_array_equal(margins(value, result), result)
    spans[3] = 9
    assert margins(value, spans)[3] == 9


@pytest.mark.parametrize(
    "text",
    (
        "",
        "я",
        "я.",
        "я з.",
        "я, вижу.",
        "я рядом.",
        "я лечу?",
        "я могу.",
        "я нашла.",
        "я ем.",
        "+я живу.",
        "я жду ответа.",
        "я подождала.",
        "я тут. ты где?",
        "а я тут.",
        "нет",
        "очень хочу.",
        "я уже иду!",
        "слышишь меня?",
    ),
)
def test_out_of_scope_is_a_noop(text):
    spans = np.zeros(len(text.replace("+", "")), np.int64)
    assert lead(text) == text
    assert margins(text, spans) is spans


@pytest.mark.parametrize(
    "a",
    (
        np.ones(3, np.int64),
        np.ones(8, np.float32),
        np.ones((8, 1), np.int64),
        -np.ones(8, np.int64),
        [1] * 8,
    ),
)
def test_bad_spans_raise(a):
    with pytest.raises(ValueError):
        margins(lead("я тут."), a)


def test_encoder_and_prior_have_consistent_shapes_and_cancel():
    called = []

    def encode(_, feed):
        ids = feed["ids"]
        assert ids.shape == (1, 8)
        called.append("enc")
        # The comma is a conditioning token. Its original duration must be discarded.
        scores = np.log1p(np.array([[9, 1, 10, 0, 4, 5, 3, 5]], dtype="f4")) - 2
        return np.zeros((1, 8, 4), dtype="f4"), scores

    def prior(_, feed):
        index = feed["indices"][0]
        assert not (index == 0).any()
        assert len(index) % 2 == 0
        np.testing.assert_array_equal(index[:17], [1] * 4 + [2] * 10 + [3] * 3)
        assert feed["phase"].shape == (1, len(index), 8)
        called.append("prior")
        return "context", "prior"

    fake = SimpleNamespace(
        settings={"rate": 1.0, "articulation": True},
        enc=SimpleNamespace(run=encode),
        prior=SimpleNamespace(run=prior),
        controls=lambda mode: np.zeros((1, 4), dtype="f4"),
    )

    def observe(text, style, stop):
        return StreamingSynth._condition(fake, text, style, stop)

    assert observe("я тут.", "neutral", lambda: True) is None
    assert called == ["enc"]
    assert observe("я тут.", "neutral", lambda: False) == (34, "context", "prior")
    assert called == ["enc", "enc", "prior"]


def _noise():
    rng = np.random.default_rng(523)
    x = rng.standard_normal(9600)
    freq = np.fft.rfftfreq(len(x), 1 / 24000)
    spec = np.fft.rfft(x)
    spec[(freq < 4700) | (freq > 9300)] = 0
    return (0.08 * np.fft.irfft(spec)).astype(np.float32)


def test_short_noise_dip_is_distinct_from_voice_and_long_pause():
    noise = _noise()
    initial = noise.copy()
    smooth = frication(noise)
    np.testing.assert_array_equal(noise, initial)
    assert smooth["frication_gaps"] == 0
    assert smooth["frication_max_ms"] >= 350
    hole = slice(4200, 4920)  # 30 ms
    x = noise.copy()
    x[hole] = 0
    observed = frication(x)
    assert observed["frication_gaps"] == 1
    assert observed["frication_gap_db"] >= 12
    x[hole] = 0.1 * np.sin(2 * np.pi * 220 * np.arange(720) / 24000)
    assert frication(x)["frication_gaps"] == 0
    x[3900:6300] = 0
    assert frication(x)["frication_gaps"] == 0
    silent = frication(np.zeros(2400))
    assert silent["leading_ms"] is None
    assert silent["frication_ms"] == 0


@pytest.mark.parametrize("x", (np.zeros(1), np.zeros((500, 2)), np.full(500, np.nan)))
def test_invalid_audio(x):
    with pytest.raises(ValueError):
        frication(x)


@pytest.mark.skipif(
    not Path("runs/mel90-base/mel/flow.onnx").is_file(),
    reason="Local comparison graphs are optional in the source release",
)
def test_optional_real_stream_unchanged_outside_scope():
    root = Path("runs/mel90-base")
    original = make(root)
    adjusted = make(root, patched=True)
    prompt = "Слышишь меня?"

    def pcm(v):
        return np.concatenate(list(v.stream(prompt, mode="neutral", seed=731)))

    np.testing.assert_array_equal(pcm(original), pcm(adjusted))
    assert list(adjusted.stream("Я тут.", cancel=lambda: True)) == []
    snapshots = list(adjusted.stream("Я т+ут.", mode="calm", seed=305))
    assert snapshots and all(a.dtype == np.int16 for a in snapshots)
    assert np.max(np.abs(np.concatenate(snapshots))) > 1000


@pytest.mark.parametrize(
    "text, expected",
    (
        ("После звонка", "п+осле "),
        ("Звонок", "звон+ок."),
        ("Времени", "вр+емени."),
        ("Перетащите", "перетащ+ите."),
        ("По-моему", "по м+оему."),
        ("По-твоему", "по тв+оему."),
        ("По‑своему", "по св+оему."),
        ("От руки", "от рук+и."),
        ("Из руки", "из рук+и."),
        ("Как здорово!", "как зд+орово!"),
        ("Здорово, что ты здесь", "зд+орово, что ты здесь."),
    ),
)
def test_reading_stress(text, expected):
    assert ArticulatedFront().stress(text).startswith(expected)


@pytest.mark.parametrize(
    "text",
    (
        "Как здоро́во!",
        "По-моему́.",
        "По-твое́му.",
        "Здорово́, что ты здесь.",
        "После́ звонка.",
        "Зво́нок и вр+емени.",
        "Здорово, приятель.",
        "От р+уки.",
        "От ру́ки.",
        "Руки вверх!",
        "По моему мнению.",
        "Ши́ро открыла письмо.",
    ),
)
def test_manual_or_ambiguous_stress(text):
    assert ArticulatedFront().stress(text) == RussianFront().stress(text)


def test_split_first_statement_only():
    assert split_intro("я тут. как ты? всё хорош+о?") == (
        "я тут.",
        "как ты? всё хорош+о?",
    )
    assert split_intro("я сплю! ты где?") == ("я сплю!", "ты где?")
    assert split_intro("я сиж+у? ты где?") == ("я сиж+у?", "ты где?")
    for s in (
        "я жду.",
        "я тут, гот+ова.",
        "я здесь без тебя.",
        "+я здесь. д+альше.",
        "я одн+а. все ушл+и.",
    ):
        assert split_intro(s) == (s,)


@pytest.mark.skipif(
    not Path("runs/mel90-base/mel/flow.onnx").is_file(),
    reason="Local comparison graphs are optional in the source release",
)
def test_optional_live_intro_and_cancel():
    net = make("runs/mel90-base", patched=True)
    # Freeze block boundaries for this bitwise test. Otherwise a load spike
    # can switch queue lengths between the standalone and joined utterances,
    # changing matrix-kernel rounding by one PCM16 unit.
    net.fast_cpu = False
    a, b = "Я здесь.", "Давай ещё раз."
    x = np.concatenate(list(net.stream(a)))
    y = np.concatenate(list(net.stream(b)))
    stream = net.stream(f"{a} {b}")
    np.testing.assert_array_equal(np.concatenate(list(stream)), np.r_[x, y])
    halted = False
    stream = net.stream(f"{a} {b}", cancel=lambda: halted)
    assert len(next(stream))
    halted = True
    assert list(stream) == []


@pytest.mark.parametrize(
    "s,frames,expected",
    (
        ("а, б.", [6, 14, 8, 6, 9], [6, 9, 5, 6, 9]),
        ("а. б.", [6, 25, 17, 6, 9], [6, 18, 13, 6, 9]),
        ("а б.", [6, 18, 6, 9], [6, 13, 6, 9]),
        ("а ш.", [6, 1, 24, 9], [6, 1, 17, 9]),
        ("+а, б.", [6, 5, 2, 6, 9], [6, 5, 2, 6, 9]),
        ("а ш.", [6, 3, 14, 33], [6, 3, 14, 33]),
    ),
)
def test_softened_duration_tails(s, frames, expected):
    from shira.mel import durations

    d = np.log1p(np.asarray(frames, dtype="f")) - 2
    h = letters(s)[1]
    assert durations(d, h).tolist() == frames
    assert durations(d, h, text=s, phrasing=1).tolist() == expected
    half = durations(d, h, text=s, phrasing=0.5)
    assert sum(expected) <= int(half.sum()) <= sum(frames)


def test_bad_phrasing():
    from shira.mel import durations

    h = letters("ш.")[1]
    with pytest.raises(ValueError):
        durations(np.zeros(2), h, text="шш.", phrasing=0.65)
    with pytest.raises(ValueError):
        durations(np.zeros(2), h, text="ш.", phrasing=1.01)


@pytest.mark.parametrize("name", ("Shiro", "ShIro", "Shíro", "Shíro", "Ши́ро", "ШИРО"))
def test_name(name):
    assert ArticulatedFront().stress(name) == "ш+иро."


@pytest.mark.parametrize(
    "text, words",
    (
        ("Отчёт готов", ["гот+ов"]),
        ("А потом я закрыла окно.", ["пот+ом"]),
        ("Потом он покрылся потом.", ["пот+ом", "п+отом"]),
        ("У окна.", ["окн+а"]),
        ("В содержании письма.", ["письм+а"]),
        ("Из окна видны дома у берега.", ["окн+а", "б+ерега"]),
        ("Около острова.", ["+острова"]),
        ("В тексте письма.", ["письм+а"]),
        ("У о́кна.", ["+окна"]),
        ("У окн+а.", ["окн+а"]),
        ("Файл го́тов.", ["г+отов"]),
        ("На карте острова́.", ["остров+а"]),
    ),
)
def test_contextual_readings(text, words):
    result = ArticulatedFront().stress(text)
    for word in words:
        assert word in result


@pytest.mark.parametrize("text", ("ур+а, нашл+а!", "аг+а! нашл+а.", "ог+о? +это ты?"))
def test_exclamation_retains_release(text):
    frames = np.zeros(len(letters(text)[0]), np.int64)
    frames[:3] = [8, 9, 10]
    altered = margins(text, frames)
    assert altered[:5].tolist() == [8, 9, 10, 7, 2]
    assert not frames[3:].any()
    np.testing.assert_array_equal(margins(text, altered), altered)
    with pytest.raises(ValueError):
        margins(text, frames[:-1])
