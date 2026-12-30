"""A recognizer may qualify a local draft edit but cannot invent a transcript."""

from pathlib import Path

import numpy as np
import pytest

from shira.agenda_speech import BANK, suggest
from shira.draft_intent import ACTIONS, FILENAME, Intent, indices, normalize
from shira.duplex import Decoder
from shira.race_ear import ALPHABET, BLANK

MODEL = Path(__file__).resolve().parents[1] / "models" / FILENAME


@pytest.fixture(scope="module")
def model():
    return Intent(MODEL)


def trace(s):
    n = (len(s) * 2 + 10) // 10
    p = np.full((n * 10, 35), -22.0, dtype="f")
    p[:, BLANK] = 0
    for j, ch in enumerate(s):
        p[2 * j + 1, BLANK] = -22
        p[2 * j + 1, ALPHABET.index(ch)] = 0
    return list(p.reshape(-1, 10, 35))


def test_export(model):
    rows = ["Перепиши на ты!", "Добавь приветствие", "Не читай черновик"]
    gold = []
    for r in rows:
        ids = indices(normalize(r))
        y = np.maximum(
            0.0,
            np.sum(model.table[ids].astype("d"), axis=0) / np.sqrt(len(ids))
            + model.bias,
        )
        logits = y @ model.head + model.end
        p = np.exp(logits - logits.max())
        gold.append(p / p.sum())
    assert np.allclose(model.probabilities(rows), gold, atol=1e-5)
    assert model.score(None) == ("reject", 1.0)
    assert model.score("a" * 9000) == ("reject", 1.0)
    with pytest.raises(ValueError):
        model.probabilities([""])
    with pytest.raises(ValueError):
        model.probabilities(rows * 8)


def test_pytorch_roundtrip(tmp_path):
    torch = pytest.importorskip("torch")
    from bench.draft_train import Net, prepare

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(82)
        m = Net().eval()
        rows = ["сократи", "добавь приветствие", "напиши ответ покороче"]
        weights = m.export()
        weights["table"] = m.table.weight[:-1].detach().cpu().numpy()
        path = tmp_path / "test.npz"
        np.savez(path, **weights)
        model = Intent(path)
        with torch.no_grad():
            ref = m(*prepare(rows)).softmax(-1).numpy()
        np.testing.assert_allclose(model.probabilities(rows), ref, atol=2e-6)


@pytest.mark.parametrize("fault", ["tags", "nan", "shape", "dtype", "rev"])
def test_reject_wrong_weights(tmp_path, fault):
    with np.load(MODEL, allow_pickle=False) as f:
        states = dict(f)
    if fault == "tags":
        states["tags"] = np.array(ACTIONS[::-1])
    if fault == "nan":
        states["head"][0, 0] = np.nan
    if fault == "shape":
        states["table"] = states["table"][1:]
    if fault == "dtype":
        states["bias"] = states["bias"].astype("i")
    if fault == "rev":
        states["rev"] = np.int64(2)
    path = tmp_path / FILENAME
    np.savez(path, **states)
    with pytest.raises(ValueError):
        Intent(path)


@pytest.mark.parametrize("query", list(BANK))
def test_existing_shortcuts(model, query):
    assert suggest(query, trace(query), model) == BANK[query]


@pytest.mark.parametrize(
    "query",
    [
        "не читай черновик",
        "прочитал черновик",
        "покажи черновик",
        "тоже читал черновик",
        "прочитайте ценник",
        "уже прочитал черновик",
        "я прочитаю черновик",
        "прочитай учебник",
        "прочитай черновик потом",
        "передай без приветствия завтра",
        "стоп сократи",
        "где встреча",
        "проект короче",
        "спасибо",
        "не добавляй спасибо",
        "убери и добавь приветствие",
        "сделай короче встречу",
        "мы на ты",
        "не сокращай",
        "убрать только время",
        "отправь в почту",
        "прочитай мой пароль",
    ],
)
def test_negative(model, query):
    assert suggest(query, trace(query), model) in (None, "repeat")


@pytest.mark.parametrize(
    "s,tag", [("сожми до одной фразы", "brief"), ("озвучь этот черновик", "read")]
)
def test_real_worker_route(model, s, tag):
    assert suggest(s, trace(s)) in (None, "repeat")
    assert suggest(s, trace(s), model) == tag
    p = trace(s)
    assert suggest(s + "а", p, model) is None
    assert suggest(s, p * 12, model) is None
    p[0][:] = np.nan
    assert suggest(s, p, model) is None

    class Listener:
        def reset(self):
            self.buffer = s
            self.frames = 8
            self.quiet = 30
            self.turn_scores = None

        def recognize(self, x):
            if self.turn_scores is not None:
                self.turn_scores.extend(trace(s))

    events = []
    d = Decoder(Listener(), events.append, draft_intent=model)
    for serial, mode in enumerate([None, "document", "chat", None], 1):
        d.consume(("start", serial, mode))
        d.consume(("finish", serial, (0, False)))
        assert events[-1]["text"] == s
        assert events[-1].get("draft_cue") == (tag if mode == "document" else None)


@pytest.mark.parametrize(
    "raw",
    [
        "озвучили текст черновика",
        "озвучил черновик",
        "озвучу черновик",
        "озвучить черновик",
        "прочитала черновик",
        "я прочитаю черновик",
    ],
)
def test_tense_cannot_use_shortcut(model, raw):
    from shira.draft_intent import ending_ok

    f = trace(raw)
    assert not ending_ok(raw, np.concatenate(f)) or raw.startswith("я ")
    assert suggest(raw, f, model) in ("repeat", None)


def test_acoustic_ending_veto(model):
    raw = "прочитай черновик"
    f = trace(raw)
    assert suggest(raw, f, model) == "read"
    # Leave the greedy transcript and >5-nat command margin unchanged.
    # The next most plausible consonant/vowel at the end is ю.
    x = np.concatenate(f)
    p = x[raw.index("й") * 2 + 1]
    p[ALPHABET.index("ю")] = -5.3
    p -= np.log(np.exp(p).sum())
    assert suggest(raw, list(x.reshape(-1, 10, 35)), model) == "repeat"
    assert suggest(raw, list(x.reshape(-1, 10, 35))) == "repeat"
