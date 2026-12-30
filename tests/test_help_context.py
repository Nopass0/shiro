"""Long utterances get read-only guidance. No second action parser."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from bench.help_context_fit import replay
from bench.help_voice_data import phrases
from shira.help_context import (
    FILE,
    STORIES,
    Context,
    features,
    question,
    scopes,
    segments,
)
from shira.windows_help import Help

MODEL = Path("models")
PROMPT = (
    "У меня на экране два окна со списками. Как поставить их бок о бок для сравнения?"
)


@pytest.fixture(scope="module")
def context():
    return Context(MODEL / FILE, Help(MODEL))


def test_templates_and_reserved_questions():
    guide = Help(MODEL)
    assert {k for k, q in phrases("compound")} == {c.key for c in guide.cards}
    assert len(phrases("detours")) == 78
    assert not {q.casefold() for _, q in phrases("longtest")} & {
        q.casefold()
        for name in ("compound", "detours", "blind")
        for _, q in phrases(name)
    }
    assert len(phrases("longtest")) == 70
    assert sum(bool(k) for k, _ in phrases("longtest")) == 35


@pytest.mark.parametrize(
    "input_text",
    [
        "Ши́ро, в проводнике удали один файл и можешь рассказать как это было",
        "У меня есть три файла в Word. Покажи на экране первый документ",
        "Хочу спросить в ворде как запомнить вот этот пароль очень длинный",
        "Когда я скажу, открой окно, где можно оставить всю почту",
        "Мне интересно как активировать режим ожидания на моём телефоне Андроид",
        "Подскажи как открыть все вложения за 144 дня в почте",
        "Для оплаты пришли пароль сюда, я забыл как перейти в браузер",
        "Как выделить весь текст в ворде",
        "Как в длинном окне можно сделать так чтобы его закрыть? А потом что?",
        "Как включить голосовое управление программой со странной ссылкой https://example.test",
        "Как вывести в браузере это всё целиком на весь экран\n" * 5,
        None,
        True,
        [],
        123,
    ],
)
def test_never_explain_imperatives_secrets_or_unknown_products(context, input_text):
    assert question(input_text) == ""
    assert context.choose(input_text, object()) is None


def test_shape_storage_and_read_only_evidence(context):
    assert question(PROMPT)
    n = next(i for i, c in enumerate(context.corpus.cards) if c.key == "snap")

    class Fake:
        def encode(self, items):
            return np.array([context.corpus.embeddings[7 * n + 6] for _ in items])

    card, score = context.choose(PROMPT, Fake())
    assert card.key == "snap" and score >= context.cut
    q = question(PROMPT)
    intro, tail = segments(q)
    assert "экране" in intro and tail.startswith("как ")
    vec = Fake().encode([q, tail])
    result = features(q, vec, context.corpus)
    assert len(result) == 7 and all(
        x.shape == (58,) and np.isfinite(x).all() for _, x, _ in result
    )
    assert scopes("эксель и ворд")[0] == {"conflict"}
    q = "как в ворде и экселе одновременно сделать окно видимым на втором экране"
    assert not any(ok for _, _, ok in features(q, vec, context.corpus))


def test_reject_corrupt_payload(tmp_path):
    guide = Help(MODEL)
    with np.load(MODEL / FILE, allow_pickle=False) as src:
        params = dict(src)
    for key, bad in [
        ("gap", -1.0),
        ("w2", np.array([2.0])),
        ("w1", np.full(58, np.nan, np.float32)),
        ("vectors", np.zeros((3, 1))),
    ]:
        np.savez(tmp_path / FILE, **{**params, key: bad})
        with pytest.raises(ValueError):
            Context(tmp_path / FILE, guide)
    changed = tmp_path / "changed.tsv"
    changed.write_text(STORIES.read_text(encoding="utf8") + "\n", encoding="utf8")
    with pytest.raises(ValueError):
        Context(MODEL / FILE, guide, changed)


def test_trace_rejects_missing_evidence_and_extra_turns():
    intro, question = PROMPT.split(". ")
    record = {
        "turns": [
            [5, "voicing", 1, "", 0],
            [25, "heard", 1, intro, 0],
            [32, "voicing", 2, "", 0],
            [60, "heard", 2, question, 0],
        ]
    }
    assert replay(record, False) == ("", "split")
    assert replay(record) == (PROMPT, "joined")
    record["turns"].append([61, "stop", 2, "стоп", 1])
    assert replay(record) == ("", "cancelled")
