"""Technical help can answer but cannot authorize an action."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pytest

from bench.windows_help_fit import (
    CONTRAST,
    DEV,
    OUTSIDE,
    TABLE,
    challenges,
    lines,
    mixed,
)
from shira.answer_bank import AnswerBank, allowed
from shira.memory import Memory
from shira.reply_match import normalize, view
from shira.windows_help import FILE, SPOKEN, Help, narration, read, restrict


@pytest.fixture(scope="module")
def model():
    return Help(Path("models"))


def test_all_exact_questions_and_sources_are_available(model):
    docs = json.loads(Path("data/windows_help_sources.json").read_text("utf8"))
    assert len(model.cards) == 78
    for i, card in enumerate(model.cards):
        parsed = urlsplit(docs[card.source])
        assert (
            parsed.hostname in {"support.google.com", "support.microsoft.com"}
            and parsed.scheme == "https"
        )
        assert card.key.isalpha() and card.reply and "http" not in card.reply
        for j, q in enumerate(card.queries):
            assert allowed(q, personal=False)
            assert model.possible(q, q)
            result = model.choose(view(q), model.embeddings[4 * i + j], q)
            assert result == (card, 20.0)
    assert set(SPOKEN) <= {c.key for c in model.cards}
    for k in SPOKEN:
        assert ":" not in narration("help." + k)
        assert narration("lesson." + k) is None


def test_sources_and_question_partitions():
    train = mixed(read(TABLE))
    seen = {normalize(q) for _, q, _ in train}
    assert set(map(normalize, lines(CONTRAST))) <= seen
    assert not set(map(normalize, lines(OUTSIDE)[36:])) & seen
    for split in (
        DEV,
        Path("data/windows_help_test.tsv"),
        Path("data/windows_help_transfer.tsv"),
        Path("data/windows_help_check.tsv"),
    ):
        later = {normalize(q) for k, q in challenges(split)}
        assert not seen & later


@pytest.mark.parametrize(
    "query",
    [
        "Открой папку в проводнике",
        "Открой в браузере вкладку и как добавить сайт в закладки",
        "Как включить диктовку на телефоне",
        "Как добавить лист в Excel и Word",
        "Какой пароль для экрана блокировки",
        "Как открыть вкладку в Firefox",
        "Как переключить окно? И напечатай текст",
        "Где сменить раскладку в ubuntu",
        "Стоп",
    ],
)
def test_does_not_steal_an_action_or_other_app(query):
    assert not restrict(query)


@pytest.mark.parametrize(
    "query",
    [
        "Как найти письма без вложений в Gmail",
        "Как убрать отправителя из почты Gmail",
        "Как проверить размер почтового ящика Gmail",
        "Как отменить закрытие вкладки",
        "Как изменить название меню в проводнике",
        "Какие нужны наушники для диктовки на Windows",
        "Как сменить ограничение скорости загрузок браузера",
        "Как выключить историю в браузере",
        "Как поставить в браузере заметку к адресу сайта",
        "Как в ворде вставить ссылку на сноску",
    ],
)
def test_related_words_alone_cannot_trigger_a_reply(model, query):
    # Hold the vector at a perfectly matching example to stress the non-neural checks.
    q = normalize(query)
    assert model.choose(view(q), model.embeddings[0], query) is None
    assert not model.possible(q, query)


def test_modified_table_and_infinite_weights_do_not_load(tmp_path, model):
    source = tmp_path / "source.tsv"
    source.write_bytes(TABLE.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="do not match"):
        Help(Path("models"), source)
    with np.load(Path("models") / FILE, allow_pickle=False) as z:
        contents = dict(z)
    contents["w1"][0] = np.inf
    np.savez(tmp_path / FILE, **contents)
    with pytest.raises(ValueError, match="invalid help"):
        Help(tmp_path)


def test_private_lesson_priority_and_no_race_guide(tmp_path, model):
    class Encoder:
        def encode(self, texts):
            return np.stack([model.embeddings[0] for _ in texts])

    memory = Memory(tmp_path)
    try:
        bank = AnswerBank(Path("models"), Encoder(), memory)
        q = "Как заблокировать компьютер"
        m = bank.find(q)
        assert m and m.key == "help.lock" and m.source == "guide"
        assert bank.guide_question(q)
        assert not bank.guide_question("Заблокируй компьютер")
        key = bank.personal.teach(q, "Помни о сохранении документа.")
        assert bank.find(q, private=True).lesson_id == key
        assert bank.find(q).key == "help.lock"
        race = bank.find(q, race=[2, 1, 0, 0, 0, 31])
        assert race is None or race.source != "guide"
    finally:
        memory.close()


def test_copyable_commands_and_readable_spoken_shortcuts(model):
    import re

    for c in model.cards:
        spoken = narration("help." + c.key, c.reply) or c.reply
        assert len(spoken) <= 350
        assert not re.search(r"[A-Za-z+]", spoken), (c.key, spoken)
        assert narration("lesson." + c.key, c.reply) is None
    assert "Win+L" in model.cards[0].reply
    assert "э́ль" in narration("help.lock", model.cards[0].reply)
    assert "контро́л, шифт и" in narration("help.bookmarks", "Ctrl+Shift+O")


@pytest.mark.parametrize(
    ("key", "prompt"),
    [
        ("history", "Как мне очистить историю буфера обмена?"),
        ("freeze", "Как в Excel закрепить верхнюю строку при печати?"),
        ("switchdesk", "Как перенести приложение между рабочими столами?"),
        ("layout", "Как убрать раскладку с панели?"),
        ("tabclose", "Как закрепить вкладку в браузере?"),
        ("newdesk", "Как переименовать новый рабочий стол?"),
    ],
)
def test_intent_checks_distinguish_similar_operands(model, key, prompt):
    from shira.help_acoustic import supports
    from shira.help_intent import aligned

    card = next(c for c in model.cards if c.key == key)
    assert not aligned(card, prompt)
    assert not supports(card, prompt)
    q = normalize(prompt)
    # Even an embedding copied exactly from a valid prompt is not authority
    # to respond to another operation on the same object.
    v = model.embeddings[4 * model.cards.index(card)]
    got = model.choose(view(q), v, prompt)
    assert got is None or got[0].key != key
