"""Consonant and vowel corrections are local, opt-in via matching weights."""

from pathlib import Path

import numpy as np
import pytest

from bench.voice_challenge import canonical
from bench.voice_diction import CHECK, KNOWN
from bench.voice_diction_data import PROMPTS
from bench.voice_opening import load_voice
from shira.mel_diction import ROWS, VERSION, WORDS, Diction, locate, spelling


def arrays():
    return {
        "version": VERSION,
        "source": "a" * 64,
        "words": WORDS,
        "delta": np.full((ROWS, 256), 0.1, "f"),
        "centre": np.full((ROWS, 256), 0.5, "f"),
        "frames": np.full(ROWS, 12, "f"),
    }


def test_diction_model_enforces_version_shape_and_finite_values(tmp_path):
    model = tmp_path / "diction.npz"
    source = "a" * 64
    assert Diction.load(model, source) is None
    values = arrays()
    np.savez(model, **values)
    assert Diction.load(model, source) is not None
    assert Diction.load(model, "b" * 64) is None
    for change in ({"version": "old"}, {"words": WORDS[::-1]}):
        np.savez(model, **(values | change))
        assert Diction.load(model, source) is None
    for change in (
        {"delta": values["delta"][:-1]},
        {"frames": np.full(ROWS, np.nan, "f")},
        {"frames": np.full(ROWS, 0.0, "f")},
        {"frames": np.full(ROWS, 64.0, "f")},
        {"centre": np.full((ROWS, 256), np.inf, "f")},
        {"delta": np.zeros((ROWS, 256), "d")},
    ):
        np.savez(model, **(values | change))
        with pytest.raises(ValueError, match="diction"):
            Diction.load(model, source)


def test_accent_scope_and_distinct_phrases():
    assert spelling("из посл+еднего п+исьма.") == "из посл+еднего письм+а."
    assert spelling("у л+евого б+ерега.") == "у л+евого б+ерега."
    assert spelling("от н+ижнего кра+я.") == "от н+ижнего кр+ая."
    assert spelling("ширин+у +окна.") == "ширин+у окн+а."
    assert spelling("мои п+исьма.") == "мои п+исьма."
    assert spelling("ферзь и ферз+я.") == "ф+ерзь и ферз+я."
    for text in (
        "мои маяки.",
        "этот маяк у дома.",
        "я сверю частоту.",
        "все отчёты.",
        "это часть отчёта за май.",
        "ферзя разменяли.",
        "подсверю.",
    ):
        assert not list(locate(text))
    all_prompts = list(PROMPTS) + [row[3] for row in KNOWN + CHECK]
    assert len({canonical(x) for x in all_prompts}) == len(all_prompts)


class Encoder:
    def run(self, _outputs, data):
        return np.full((1, data["ids"].shape[1], 256), 0.75, "f"), None


def test_residual_does_not_write_through_its_inputs(tmp_path):
    path = tmp_path / "diction.npz"
    np.savez(path, **arrays())
    d = Diction.load(path, "a" * 64)
    text = "св+ерю ф+ерзь и ма+як."
    n = len(text.replace("+", ""))
    x = np.zeros((1, n, 256), "f")
    spans = np.full(n, 4, "i8")
    y = d.encode(text, None, Encoder(), x)
    changed = d.timing(text, spans, 1.09)
    assert x.sum() == 0 and np.all(spans == 4)
    assert np.all(y[:, :5]) and np.all(y[:, 6:11]) and np.all(y[:, -6:-1])
    assert not y[:, 5].any() and not y[:, -1].any() and not y[:, 11:13].any()
    assert changed[5] == 4 == changed[-1]
    assert np.all(changed[:5] > 4)
    edge = "у л+евого кр+ая."
    v = np.full(len(edge.replace("+", "")), 12, "i8")
    out = d.timing(edge, v, 1.09)
    np.testing.assert_array_equal(out[-5:-1], [7, 6, 9, 12])
    assert np.all(v == 12)
    for untouched in ("далёкие кра+я.", "откр+ыть +окна.", "я здесь."):
        assert d.encode(untouched, None, None, x) is x
        assert d.timing(untouched, spans, 1.09) is spans


BASE = Path("runs/mel90-base")
PROFILE = Path("models/voice_diction.npz")


@pytest.mark.skipif(
    not (BASE / "mel/flow.onnx").is_file() or not PROFILE.is_file(),
    reason="local cl15 graphs and pronunciation model required",
)
def test_spoken_diction_preserves_marked_accents_and_interruption():
    voice = load_voice(BASE, PROFILE.parent)
    voice.fast_cpu = False  # Keep the same block schedule when CPU load changes.
    d = Diction.load(PROFILE, voice.identity)
    assert d is not None

    def render(text, model):
        voice.diction = model
        return np.concatenate(list(voice.stream(text, seed=67)))

    for text in (
        "Я тут.",
        "Это ма+як?",
        "Это ма́як?",
        "А ты сверишь контрольную сумму?",
        "Черновик отчёта за май.",
    ):
        np.testing.assert_array_equal(render(text, d), render(text, None))
    raw = render("Я нашла маяк.", None)
    adjusted = render("Я нашла маяк.", d)
    assert not np.array_equal(raw, adjusted)
    assert np.abs(adjusted.astype("i4")).max() < 32767
    stopped = False
    stream = voice.stream("Сверю версии отчёта.", cancel=lambda: stopped)
    assert len(next(stream)) > 0
    stopped = True
    assert not list(stream)
