"""Guard the final visible span regardless of which of the three readers proposed it."""

from pathlib import Path

import pytest

from shira.doc_reader import DocumentReader, Finding, current
from shira.record_scope import Region, project


def hit(c, token, route="memo"):
    i = c.index(token)
    return Finding(i, i + len(token), route)


@pytest.mark.parametrize("route", ["record", "memo", "prose"])
@pytest.mark.parametrize(
    "edit",
    [
        "Встречу перенесли. Новая дата пока не назначена.",
        "Позже мы её отложили на среду.",
        "Начало сдвинули на четверть часа.",
        "Эту встречу отменили.",
        "Всё изменилось. Встречи не будет.",
        "Пока неизвестно, соберёмся ли мы.",
        "Поступило уточнение. Новое время 17:40.",
        "Перенёс встречу на завтра.",
    ],
)
def test_already_superseded(route, edit):
    doc = "Начало встречи в 14:15. " + edit
    assert (
        current(
            "Когда начнётся встреча?",
            doc,
            Region(0, len(doc)),
            hit(doc, "14:15", route),
        )
        is None
    )


def test_scope_and_offset():
    text = "Проект «Клён». Встреча в 15:30. Проект «Клён 2». Перенесли на потом."
    q = "Когда встреча проекта «Клён»?"
    e = hit(text, "15:30")
    assert current(q, text, project(q, text), e) is e
    assert current(q, text, Region(0, e.end - 1), e) is None
    q = "Во сколько начнётся встреча?"
    for line in (
        "Встречу перенесли на 15:30.",
        "Начало встречи в 15:30. Лекцию отменили.",
        "Оставили прежнее время. Начало встречи в 15:30.",
    ):
        e = hit(line, "15:30")
        assert current(q, line, Region(0, len(line)), e) == e


@pytest.mark.skipif(
    not Path(".local/models/ru_tokens.json").is_file(), reason="optional Russian model"
)
def test_secondary_reader_does_not_revive_revoked_record():
    from shira.semantic import Meaning

    base = Path(".local/models")
    reader = DocumentReader(base, Path("models"), Meaning(base))
    for c in (
        "Начало встречи в 14:15. Встречу перенесли. Новая дата пока не назначена.",
        "Встреча в 13:40. Новое время ещё не определили.",
    ):
        assert reader.predict("Когда начнётся встреча?", c) is None
