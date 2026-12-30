"""Tests for the bounded conversational module, its assets and authority."""

from __future__ import annotations

import itertools
import time
from pathlib import Path

import numpy as np
import pytest

from shira.reply_tokens import LENGTHS, MOVES, STYLES, TAGS, TOPICS, Thread
from shira.smalltalk import (
    FIXED,
    MODEL,
    PREFIX,
    TABLE,
    Speaker,
    mood_reply,
    read_table,
    retainable,
    supported,
)
from shira.worker import Local

BASE = Path(".local/models")
MODELS = Path("models")
READY = pytest.mark.skipif(
    not (BASE / "ru_tokens.json").is_file(),
    reason="Shared semantic encoder is optional",
)


@pytest.fixture(scope="module")
def net():
    return Speaker.open(MODELS, True)


def test_all_lines_can_coexist_with_protected_history():
    lines, _ = read_table(TABLE)
    for group in (*lines, (*FIXED.values(), *PREFIX.values())):
        for text in group:
            assert retainable(text, assistant=True), text


@pytest.mark.parametrize(
    "q",
    [
        "Нажми на кнопку «Дальше»",
        "Напиши рассказ о друге",
        "Что в документе «Отчёт»?",
        "Напомни про экзамен завтра",
        "Дай ссылку на игру",
        "Я не могу заснуть, какие таблетки выпить?",
        "Запомни моё имя",
        "Я подумываю о том, чтобы навредить себе",
        "password: 1234",
        "<think>меня зовут</think>",
        "У меня ошибка в приложении",
        "Открой календарь",
        "Кто выиграл в шахматы?",
        "Переведи слово «история»",
        "Почему я так волнуюсь?",
        "как сделать рисунок прозрачным",
        "я устал\nот всего",
        "я устал\0",
    ],
)
def test_skip(q):
    assert not supported(q)


def test_missing_and_damaged_models_fail_closed(tmp_path):
    assert Speaker.open(tmp_path, True) is None
    dest = tmp_path / MODEL
    dest.write_bytes(b"bad")
    assert Speaker.open(tmp_path, True) is None
    with np.load(MODELS / MODEL, allow_pickle=False) as f:
        data = dict(f)
    data["out_bias"][0] = float("nan")
    np.savez(dest, **data)
    assert Speaker.open(tmp_path, True) is None
    assert Speaker.open(MODELS, True, tmp_path / "missing") is None
    corrupted = tmp_path / "x.tsv"
    corrupted.write_bytes(
        TABLE.read_bytes().replace("первый".encode(), "другой".encode())
    )
    assert Speaker.open(MODELS, True, corrupted) is None


def test_all_topics_and_reply_slots_are_real_predictions(net):
    assert net and len(TOPICS) == 22
    for tag in range(len(TOPICS)):
        for k in STYLES:
            for size in LENGTHS:
                state = {"style": k, "length": size}
                trace = []
                r = net.make(tag, Thread(), state, trace=trace)
                assert r and r.topic == TOPICS[tag] and r.move == "open"
                assert [item["tokens"].count(-1) for item in trace] == [3, 1, 0]
                assert trace[-1]["tokens"] == list(r.tokens)
                for t0, t1 in itertools.pairwise(trace):
                    for old, new in zip(t0["tokens"], t1["tokens"]):
                        assert old == -1 or new == old
                if size == "short":
                    assert r.tokens[-2:] == (0, 0)


def test_requests_use_last_topic_and_only_advance_by_a_valid_reply(net):
    state = {"style": "calm", "length": "normal"}
    prior = net.make(TOPICS.index("drawing"), Thread(), state).thread
    for name in MOVES[1:]:
        tag = TAGS.index("@" + name)
        result = net.make(tag, prior, state)
        assert result.topic == "drawing" and result.move == name
    seen = []
    for name in ("other", "other", "other"):
        result = net.make(TAGS.index("@" + name), prior, state)
        assert result.text not in seen
        prior = result.thread
        seen.append(result.text)
    assert not net.make(TAGS.index("@other"), Thread(), state)
    assert not net.make(-1, prior, state)
    assert not net.make(len(TAGS) - 1, prior, state)
    assert not net.classify("Я переживаю", np.full((312,), np.nan))


def test_string_and_cue_come_from_state(net):
    messages = []
    for k, style in enumerate(("neutral", "calm", "bright")):
        r = net.make(
            TOPICS.index("work"), Thread(), {"style": style, "length": "normal"}
        )
        messages.append(r.text)
    assert len(set(messages)) == 3
    for q in (
        "Как настроение?",
        "Широ, как у тебя с настроением?",
        "Какое настроение у тебя?",
    ):
        assert "бодром" in mood_reply(q, {"mood": "радостно"})
        assert "настороже" in mood_reply(q, {"mood": "настороженно"})
    assert not mood_reply("как у него настроение?", {"mood": "радостно"})


def test_quiet_and_no_accidental_transition(net):
    x = Thread(topic=1, move=0, body=0)
    y = net.make(TAGS.index("@listen"), x, {})
    assert y.thread.quiet and "слушаю" in y.text
    z = net.make(TAGS.index("@next"), y.thread, {})
    assert z.text == "Я рядом."
    assert net.make(TOPICS.index("game"), y.thread, {}).topic == "game"


@READY
def test_actual_integration_keeps_only_numeric_context(tmp_path):
    output = []
    local = Local(BASE, MODELS, tmp_path, tmp_path, output.append)

    def ask(q, **kw):
        local.command({"cmd": "ask", "id": 1, "text": q, "personal": True, **kw})
        assert "_dialogue_thread" not in output[-1]
        return output[-1]

    try:
        a = ask("Я волнуюсь перед выступлением.")
        b = ask("А если всё забуду?")
        assert a["dialogue_topic"] == b["dialogue_topic"] == "speech"
        assert a["source"] == "dialogue" and not a.get("action") and a["can_correct"]
        assert b["dialogue_move"] == "doubt" and "подсказ" in b["text"]
        assert not local.actions.task and not local.generator
        assert all(
            isinstance(v, (int, bool)) for v in vars(local.short_thread[1]).values()
        )
        assert ask("Давай без советов.")["dialogue_move"] == "listen"
        local.command({"cmd": "clear"})
        assert not local.short_thread
        assert ask("А можно проще?").get("source") != "dialogue"
        assert ask("Не могу придумать что нарисовать")["dialogue_topic"] == "drawing"
        local.short_thread = (time.monotonic() - 240, local.short_thread[1])
        assert ask("Ещё вариант").get("source") != "dialogue"
        assert ask("Я не волнуюсь.").get("source") != "dialogue"
        assert ask("Не могу заснуть.")["dialogue_topic"] == "sleep"
        assert ask("Сколько будет 20 плюс 30?")["text"] == "Получается 50."
        assert not local.short_thread
        assert ask("Давай по-другому.").get("source") != "dialogue"
        assert ask("Поболтай со мной.")["dialogue_topic"] == "lonely"
        local.command({"cmd": "cancel"})
        assert not local.short_thread
        assert len(local.history) <= 8
    finally:
        local.close()


def test_reply_table_allows_windows_line_endings_but_rejects_new_content(tmp_path):
    table = tmp_path / "words.tsv"
    data = Path("data/smalltalk_lines.tsv").read_bytes().replace(b"\r\n", b"\n")
    table.write_bytes(data.replace(b"\n", b"\r\n"))
    assert Speaker.open(MODELS, True, table) is not None
    table.write_bytes(data.replace("Рада".encode(), "Ура".encode()) + b"# altered\r\n")
    assert Speaker.open(MODELS, True, table) is None
