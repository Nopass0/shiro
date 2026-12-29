"""Compatibility, stress and locality of the Russian endings profile."""

from pathlib import Path

import numpy as np
import pytest

from bench.voice_challenge import canonical
from bench.voice_diction_data import PROMPTS
from bench.voice_opening import load_voice
from bench.voice_release import cases
from bench.voice_release_data import CUES
from shira.mel_diction import Diction
from shira.mel_release import EDGES, VERSION, WORDS, Release, locate
from shira.mel_stress import lookup, normalize


def profile(tmp_path):
    path = tmp_path / "voice_release.npz"
    source = "a" * 64
    n = int(EDGES[-1])
    model = {
        "version": VERSION,
        "source": source,
        "words": WORDS,
        "delta": np.full((n, 256), 0.25, "f"),
        "centre": np.full((n, 256), 0.5, "f"),
        "frames": np.full(n, 9, "f"),
    }
    assert Release.load(path, source) is None
    np.savez(path, **model)
    assert Diction.load(path, source) is None
    assert Release.load(path, "b" * 64) is None
    actual = Release.load(path, source)
    assert actual is not None
    np.savez(path, **(model | {"words": tuple(reversed(WORDS))}))
    assert Release.load(path, source) is None
    for change in (
        {"frames": np.full(n, -1, "f")},
        {"frames": np.full(n, np.nan, "f")},
        {"centre": np.zeros((n, 255), "f")},
        {"delta": np.full((n, 256), np.inf, "f")},
    ):
        np.savez(path, **(model | change))
        with pytest.raises(ValueError, match="diction"):
            Release.load(path, source)
    return actual


def test_endings_preserve_primary_stress_and_punctuation(tmp_path):
    model = profile(tmp_path)
    text = "я ш+иро. с чег+о начнём?"
    plain = text.replace("+", "")
    n = len(plain)
    x = np.zeros((1, n, 256), "f")
    d = np.full(n, 3, "i8")
    y = model.encode(text, x)
    spans = model.timing(text, d, 1.09)
    assert np.all(x == 0) and np.all(d == 3)
    assert np.all(y[:, 2:6] != 0) and np.all(y[:, -5:-1] != 0)
    # Both nasal onset positions, the question mark and the word gap stay fixed.
    assert not y[:, 6:-5].any() and not y[:, -1].any()
    assert spans[-1] == 3 and spans[-2] >= 4 and spans[-3] >= 5
    for t in (
        "а где кра+я?",
        "шир+о.",
        "широк+о.",
        "откр+ытку для м+амы.",
        "мы начнём игр+у.",
        "он м+ожет разыск+ать.",
        "давай без сп+ешки и ш+ума.",
        "я ищ+у.",
    ):
        assert not list(locate(t))
        assert model.encode(t, x) is x and model.timing(t, d, 1.09) is d
    assert next(locate("у кр+ая."))[0] == "края"


def test_later_test_has_no_prompt_reuse():
    prompts = (
        list(PROMPTS) + [t for _, xs in CUES for t in xs] + [r[3] for r in cases()]
    )
    assert len(prompts) == len({canonical(t) for t in prompts})
    assert len(list(cases())) == 48
    assert (
        normalize("насчёт нижнего края.", np.empty(0, "u8")) == "насчёт нижнего кр+ая."
    )


BASE = Path("runs/mel90-base")
MODELS = Path("models")


@pytest.mark.skipif(
    not (BASE / "mel/flow.onnx").is_file()
    or not (MODELS / "voice_release.npz").is_file(),
    reason="local cl15 graphs and optional word weights required",
)
def test_spoken_correction_can_be_bypassed_and_interrupted():
    v = load_voice(BASE, MODELS)
    v.fast_cpu = False
    v.front.readings = lookup(MODELS / "voice_stress.bin")
    v.diction = Diction.load(MODELS / "voice_diction.npz", v.identity)
    learned = Release.load(MODELS / "voice_release.npz", v.identity)
    assert learned is not None

    def render(text, profile):
        v.word_release = profile
        return np.concatenate(list(v.stream(text, seed=9123)))

    for s in (
        "Вдали видны края.",
        "Я Шир+о.",
        "Я Ши́ро.",
        "Привет!",
        "Что будем иск+ать?",
        "С чего начнём игру?",
    ):
        np.testing.assert_array_equal(render(s, None), render(s, learned))
    before = render("Что искать?", None)
    after = render("Что искать?", learned)
    assert not np.array_equal(before, after)
    assert np.max(np.abs(after.astype("i4"))) < 32767
    stop = False
    stream = v.stream("Покажи мне эту открытку.", cancel=lambda: stop)
    assert len(next(stream))
    stop = True
    assert not list(stream)
