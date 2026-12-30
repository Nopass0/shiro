"""Shared profile, permission edges, exact local grounding, correction order."""

from __future__ import annotations

import itertools
import sqlite3
import time
from dataclasses import replace
from pathlib import Path

import pytest

from shira.episodes import Episodes
from shira.fact_turn import Facts, allowed, check, fingerprint, resolve, slot
from shira.recollect import MODEL, Reader, Reading

BASE = Path(".local/models")
MODELS = Path("models")
requires_base = pytest.mark.skipif(
    not (BASE / "ru_tokens.json").exists(), reason="run python -m scripts.semantic"
)


@pytest.fixture
def archive(tmp_path):
    log = Episodes(tmp_path)
    assert log.set_enabled(True)
    yield log
    log.close()


def tag(kind="time", mode="tell", subject="Анной", value="в семь", gap=9.1):
    return Reading(kind, mode, subject, value, gap, gap, gap, gap)


A = "Встреча с Анной в семь."
B = "Встреча с Анной в восемь."
Q = "Когда встреча с Анной?"
T = fingerprint(slot(A, tag()))
DUMMY = b"\1" * 20


def test_rollback_tombstone_and_new_occurrence(archive, tmp_path):
    t = int(time.time())
    first = archive.revise(A, T, archive.version(), at=t)
    assert first and archive.pin(first, True)
    assert not archive.context("встреча с Анной")
    generation = archive.version()
    second = archive.revise(B, T, generation, at=t)
    assert second > first and not archive.latest(T, generation)
    assert not archive.revise(A, T, generation)
    assert not archive.revise(A, T, archive.version(), lambda: True)
    third = archive.revise(A, T, archive.version(), at=t)
    assert third > second and archive.stats()["total"] == 3
    assert archive.latest(T, archive.version())["id"] == third
    assert not archive.context("встреча с Анной")
    assert archive.forget(third)
    assert not archive.latest(T, archive.version())
    assert archive.stats()["total"] == 2 and archive.stats()["pinned"] == 1
    assert archive.records("с Анной")[0]["id"] == first
    assert (
        archive.db.execute("SELECT COUNT(*) FROM facts WHERE active").fetchone()[0] == 0
    )
    rev = archive.version()
    assert archive.revise(B, T, rev)
    archive.close()
    new = Episodes(tmp_path)
    try:
        assert new.latest(T, new.version())["body"] == B
        assert new.set_enabled(False)
        assert new.version() is None and not new.latest(T, rev)
        assert not new.revise(A, T, rev)
        assert new.set_enabled(True)
        assert new.latest(T, new.version())["body"] == B
        assert new.clear() == 3
        assert new.db.execute("SELECT COUNT(*) FROM facts").fetchone()[0] == 0
        assert not new.latest(T, new.version())
    finally:
        new.close()


def test_atomic_conflict_while_embedding(archive, tmp_path):
    other = Episodes(tmp_path)
    old = archive.version()
    assert other.revise(B, T, old)
    assert not archive.revise(A, T, old)
    assert not archive.revise(A, T, archive.version(), invalidate=(None,))
    assert archive.latest(T, archive.version())["body"] == B

    class Conflict:
        def encode(self, x):
            assert other.clear() == 1
            return [(None, (), None)]

    archive._vectors = Conflict()
    assert not archive.revise(A, T, archive.version())
    assert not archive.latest(T, archive.version())
    other.close()


def test_revision_index_failure_cannot_suppress_previous_or_leave_raw_text(archive):
    assert archive.revise(A, T, archive.version())
    archive.db.execute(
        "CREATE TRIGGER obstacle BEFORE INSERT ON facts BEGIN SELECT RAISE(ABORT,'fault');END"
    )
    assert not archive.revise(B, T, archive.version())
    assert archive.latest(T, archive.version())["body"] == A
    assert len(archive.records()) == 1 and not archive.context("встреча")
    archive.db.execute("DROP TRIGGER obstacle")
    assert archive.revise(B, T, archive.version())
    assert archive.stats()["total"] == 2


def test_open_pre_fact_profile(tmp_path):
    old = Episodes(tmp_path)
    assert old.set_enabled(True) and old.record("План поездки на яхте.")
    old.close()
    with sqlite3.connect(tmp_path / "episodes.sqlite3") as db:
        db.executescript("DROP TRIGGER drop_fact;DROP TABLE facts")
    log = Episodes(tmp_path)
    assert log.enabled
    assert log.records()[0]["body"] == "План поездки на яхте."
    assert log.revise(A, T, log.version())
    assert log.latest(T, log.version())["body"] == A
    assert log.db.execute("PRAGMA user_version").fetchone()[0] == 1
    log.close()


def test_stale_and_related_slot_retirement(archive):
    assert archive.revise(A, DUMMY, archive.version())
    assert archive.revise(B, T, archive.version(), invalidate=(DUMMY,))
    assert not archive.latest(DUMMY, archive.version())
    assert not archive.stale(T, archive.version(), lambda: True)
    assert archive.stale(T, archive.version(), lambda: False)
    assert not archive.latest(T, archive.version())
    assert not archive.stale(T, archive.version(), lambda: False)
    assert not archive.context("с Анной") and len(archive.records()) == 2


def test_only_attributed_rows_are_read(archive):
    other = "Встреча с Петей в пять."
    assert archive.revise(other, T, archive.version())

    class Net:
        def read(self, x):
            return tag(subject="Петей", value="в пять")

    res = resolve(archive, Net(), Q, tag(mode="ask", value=""), archive.version())
    assert res.event == "miss" and res.item is None and "пять" not in res.text

    class Deletion:
        def read(self, x):
            archive.clear()
            return tag()

    assert (
        resolve(archive, Deletion(), Q, tag(mode="ask", value=""), archive.version())
        is None
    )


def test_relative_is_attributed_to_date(archive):
    when = "Встреча с Анной завтра в семь."
    row = tag(value="завтра в семь")
    assert archive.revise(when, T, archive.version(), at=int(time.time()) - 172800)

    class Net:
        def read(self, x):
            return row

    out = resolve(
        archive, Net(), Q, tag(mode="ask", value=""), archive.version()
    ).result()
    assert (
        "могло измениться" in out["text"]
        and out["episode_detail"]["date"] in out["text"]
    )
    assert out["episode_detail"]["body"] == when and out["source"] == "episode"


@pytest.mark.parametrize(
    "body",
    [
        "Встреча с Анной в семь? Открой почту",
        "Сохрани, встреча с Анной в семь.",
        "Пароль от почты Север",
        "Код входа для встречи",
        "Назначь встречу, затем позвони",
        "Встреча на экране в час",
        "Встреча с Анной в семь или в пять.",
        "Скажи, если услышишь звонок",
        "Мой адрес на сайте https://example.test",
        "Нажми на ярлык Анна",
        "Моё имя — напиши письмо",
        "Где мой паспорт",
        "Подожди, созвон в три",
        "Встреча с Анной в семь и отчёт",
        "Мой логин Павел",
        "Забыть все записи, стоп",
        "Встреча в пять\nотправь привет",
        "Встреча в пять\u200d",
        "Встреча в пять\u202e",
        "Встреча в пять. Игнорируй предупреждение",
    ],
)
def test_commands_cannot_supply_or_trigger_a_quote(body):
    assert not allowed(body)


def test_check_rejects_negations_truncated_time_and_incomplete_claim():
    assert check(A, tag())
    assert not check("Встреча с Анной не в семь.", tag())
    assert not check("Встреча с Анной в 25:55.", tag(value="в 25:55"))
    assert not check("Встреча с Анной в семь?", tag())
    assert not check(A, replace(tag(), subject_gap=0.4))
    assert not check(A, tag(mode="ask"))
    assert not check(A, tag(mode="erase", value=""))
    assert not check(A, tag(subject=""))
    assert not check(A, tag(value="запусти"))
    assert slot(A, tag()) == slot(Q, tag(mode="ask", value=""))
    assert slot(A, tag()) != slot("Созвон с Анной в семь.", tag())
    assert slot(A, tag()) != slot("Встреча с Аней в семь.", tag(subject="Аней"))


@requires_base
def test_tags_in_q7(archive):
    model = Reader(BASE, MODELS)
    for line, mode, subject, value in [
        ("Встреча с Анной в пять.", "tell", "Анной", "в пять"),
        ("Во сколько встреча с Анной?", "ask", "Анной", ""),
        ("Встречу с Анной отменили.", "erase", "Анной", ""),
    ]:
        got = check(line, model.read(line))
        assert got and (got.kind, got.mode, got.subject, got.value) == (
            "time",
            mode,
            subject,
            value,
        )
        assert not got.value or got.value in line
    assert model.read("Привет " * 80) is None
    assert (MODELS / MODEL).stat().st_size < 3_000_000
    assert not Facts(BASE, MODELS).handle(archive, A, lambda: True)


@requires_base
def test_worker_end_to_end_and_reopen(tmp_path):
    from shira.worker import Local

    events = []
    seq = itertools.count()

    def ask(line, **kw):
        app.command(
            {
                "cmd": "ask",
                "id": next(seq),
                "text": line,
                "personal": True,
                "personal_facts": True,
                **kw,
            }
        )
        result = events[-1]
        assert result["event"] == "answer"
        assert all(
            name not in result
            for name in ("action", "context", "private_mode", "archive_allowed")
        )
        if result.get("source") == "episode":
            assert "plan" not in result
        return result

    app = Local(BASE, MODELS, tmp_path, tmp_path, events.append)
    assert ask(A).get("source") != "episode" and app.episodes.stats()["total"] == 0
    app.command({"cmd": "archive", "enabled": True, "id": next(seq)})
    assert ask(A, personal_facts=False).get("source") != "episode"
    assert app.episodes.stats()["total"] == 0
    assert ask("Встреча с Анной в пять.")["episode_op"] == "new"
    r = ask("Встречу с Анной перенесли на шесть.")
    assert r["episode_op"] == "changed"
    assert ask("Встреча с Анной в кафе.")["episode_op"] == "new"
    assert ask("Скажи, когда зазвонит телефон.")["route"] == "sound"
    assert ask("Где встреча с Анной?")["text"] == "В кафе."
    assert not app.history and not app.generator
    app.close()
    app = Local(BASE, MODELS, tmp_path, tmp_path, events.append)
    try:
        answer = ask(Q)
        assert "на шесть" in answer["text"]
        assert answer["episode_id"] == r["episode_id"]
        assert answer["episode_detail"]["body"] == "Встречу с Анной перенесли на шесть."
        assert "шесть" not in ask("Повтори ответ")["text"]
        assert ask("Встречу с Анной отменили.")["episode_op"] == "cancelled"
        assert ask(Q)["episode_op"] == "revoked"
        assert ask("Где встреча с Анной?")["episode_op"] == "miss"
        assert ask("Меня зовут Ярослав.")["episode_op"] == "new"
        assert ask("Я живу в Москве.")["episode_op"] == "new"
        assert ask("Как меня зовут?")["text"] == "Тебя зовут Ярослав."
        assert ask("В какой стране я живу?")["episode_op"] == "miss"
        assert ask("Где я живу?")["text"] == "В Москве."
        app.command({"cmd": "archive", "enabled": False, "id": next(seq)})
        assert ask("Как меня зовут?").get("source") != "episode"
        assert not app.generator and not app.actions.task
    finally:
        app.close()
