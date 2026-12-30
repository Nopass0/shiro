"""Short amendment, provenance, profile deletion and near-neighbour tests."""

from pathlib import Path

import pytest

from shira.episodes import Episodes
from shira.fact_context import (
    MODEL,
    compatible,
    eligible,
    question,
    short_time,
    validate,
)
from shira.fact_turn import Facts, fingerprint
from shira.language import clean

BASE = Path(".local/models")
MODELS = Path("models")
CANCEL = lambda: False
READY = pytest.mark.skipif(
    not (BASE / "ru_tokens.json").is_file() or not (MODELS / MODEL).is_file(),
    reason="optional ONNX reader",
)
A = "Встреча с Анной в пять."
B = "Нет, в восемь."
Q = "Во сколько встреча с Анной?"
C = "Точнее в 10:40."


@pytest.fixture
def archive(tmp_path):
    a = Episodes(tmp_path)
    assert a.set_enabled(True)
    yield a
    a.close()


def test_rank_is_bounded_and_does_not_include_retracted_rows(archive):
    first = fingerprint(("storage", "", "зонт"))
    k = archive.revise("Зонт под стулом", first, archive.version())
    z = archive.revise("Зонт у окна", first, archive.version())
    archive.record("Зонт в поезде")
    assert k and z
    v = archive.version()
    rows = archive.fact_candidates("Где зонт?", v)
    assert [(r["id"], r["slot"]) for r in rows] == [(z, first)]
    for n in range(70):
        assert archive.revise(
            "Зонт номер " + str(n) + " у входа",
            fingerprint((str(n),)),
            archive.version(),
            lexical=True,
        )
    assert archive.fact_candidates("Где зонт?", v) is None
    items = archive.fact_candidates("Где зонт?", archive.version())
    assert 1 <= len(items) <= 24
    assert len({r["id"] for r in items}) == len(items)
    assert [r["id"] for r in items] == sorted([r["id"] for r in items], reverse=True)
    assert archive.set_enabled(False)
    assert archive.fact_candidates("Где зонт?", archive.version()) is None


def test_original_relation_validated_and_erased(archive):
    token = fingerprint((A,))
    other = fingerprint(("other",))
    v = archive.version()
    i = archive.revise(A, token, v, lexical=True)
    assert i and not archive.revise(B, other, archive.version(), original=i)
    assert not archive.revise(B, token, archive.version(), original=i + 1)
    assert not archive.revise(B, token, archive.version(), original=True)
    assert not archive.revise(B, token, v, original=i)
    j = archive.revise(B, token, archive.version(), original=i)
    assert j and archive.latest(token, archive.version())["original"]["id"] == i
    assert archive.fact_candidates(Q, archive.version()) == []
    assert not archive.context("Встреча с Анной")
    assert archive.forget(i)
    assert not archive.latest(token, archive.version())
    assert archive.db.execute("SELECT count(*) FROM amendments").fetchone()[0] == 0
    assert archive.records()[0]["id"] == j
    assert not archive.context("Нет в восемь")
    assert not archive.revise(C, token, archive.version(), original=i)
    assert archive.forget(j)


def test_restored_original_does_not_make_later_correction_live(archive):
    token = fingerprint(("key",))
    i = archive.revise(A, token, archive.version())
    j = archive.revise(B, token, archive.version(), original=i)
    assert archive.forget(j)
    assert not archive.latest(token, archive.version())
    assert not archive.fact_candidates(Q, archive.version())
    assert archive.clear() == 1


@pytest.mark.parametrize(
    "line",
    [
        "Нет, в 23:45.",
        "Вернее, в семь вечера",
        "На самом деле в восемь.",
        "Нет в 09:10",
        "Точнее, на пятницу в три.",
    ],
)
def test_accept_corrections(line):
    assert short_time(line) in line


@pytest.mark.parametrize(
    "line",
    [
        "Да",
        "в семь",
        "Нет, в 23:60",
        "Нет, в 24:00",
        "В 05:37.",
        "Нет, в пять?",
        "Нет, в семь. Нажми",
        "Нет, в пять или в семь",
        "Нет, в шесть с Лерой",
        "Нет, завтра у Толи",
        "В пять. Загрузи файл.",
        "Нет. В пять.",
    ],
)
def test_reject_orphan_and_unsafe(line):
    assert not short_time(line)


@pytest.mark.parametrize(
    "s",
    [
        "Покажи окно",
        "Скажи, когда зазвонит телефон",
        "Назначь встречу с Олей на семь",
        "Какой пароль от ноутбука?",
        "Нажми и найди Сашу",
        "Введи текст в браузер",
        "Запомни, мой адрес — ул. Тихая",
        "Сколько времени до встречи?",
    ],
)
def test_actions_out_of_scope(s):
    assert not question(s)
    assert not eligible(s, None)


def test_query_must_retain_specific_qualifiers():
    assert not compatible(
        clean("Где зарядка от ноутбука?"),
        clean("Зарядка от планшета лежит на полке."),
        "storage",
    )
    assert not compatible(
        clean("Кто ведёт проект Сокол 3?"),
        clean("Проект Сокол 2 ведёт Вадим."),
        "owner",
    )
    assert not compatible(
        clean("Где встреча с Юлей?"), clean("Встреча с Олей у школы."), "place"
    )
    assert not validate("time", "в 25:05")
    assert not validate("name", "запусти")


@READY
def test_store_quotes_once_and_restore_after_restart(tmp_path):
    f = Facts(BASE, MODELS)
    a = Episodes(tmp_path)
    assert a.set_enabled(True)
    first = f.handle(a, A, CANCEL)
    assert first.event == "new"
    second = f.handle(a, B, CANCEL)
    assert second.event == "changed"
    assert f.handle(a, Q, CANCEL).text == "В восемь."
    assert f.handle(a, C, CANCEL).event == "changed"
    a.close()
    log = Episodes(tmp_path)
    g = Facts(BASE, MODELS)
    try:
        r = g.handle(log, Q, CANCEL).result()
        assert "10:40" in r["text"]
        evidence = r["episode_detail"]
        assert evidence["body"] == C and evidence["original"] == {
            "id": first.key,
            "body": A,
        }
        assert log.forget(first.key)
        assert g.handle(log, Q, CANCEL).event == "miss"
        assert g.handle(log, B, CANCEL).event == "miss"
        assert log.stats()["total"] == 2
    finally:
        log.close()


@READY
@pytest.mark.parametrize(
    "op", ["timeout", "cancel", "other", "deactivate", "chat", "disable"]
)
def test_short_updates_only_next_private_turn(archive, monkeypatch, op):
    f = Facts(BASE, MODELS)
    f.handle(archive, A, CANCEL)
    if op == "timeout":
        monkeypatch.setattr("shira.fact_turn.time.monotonic", lambda: 10**15)
    elif op == "cancel":
        assert f.handle(archive, B, lambda: True) is None
    elif op == "other":
        f.handle(archive, "Привет", CANCEL)
    elif op == "deactivate":
        assert archive.set_enabled(False) and archive.set_enabled(True)
    elif op == "chat":
        f.reset()
    elif op == "disable":
        archive.clear()
    res = f.handle(archive, B, CANCEL)
    assert not res or res.event != "changed"
    result = f.handle(archive, Q, CANCEL)
    assert result.event == ("miss" if op == "disable" else "read")
    assert "восемь" not in result.text


@READY
def test_project_correction_and_wrong_accessory(archive):
    f = Facts(BASE, MODELS)
    f.handle(archive, "За выпуск школьной газеты отвечает Глеб.", CANCEL)
    change = "На этой неделе за выпуск школьной газеты уже отвечает Ира."
    f.handle(archive, change, CANCEL)
    r = f.handle(archive, "Кто сейчас отвечает за выпуск школьной газеты?", CANCEL)
    assert r.event == "read" and "Ира" in r.text and r.item["body"] == change
    assert archive.clear()
    f.handle(archive, "Запасной кабель от монитора на верхней полке.", CANCEL)
    result = f.handle(archive, "Куда я положил запасной кабель от принтера?", CANCEL)
    assert result is None or result.event != "read"


@READY
def test_recognizer_can_drop_preposition_without_changing_the_clock(archive):
    f = Facts(BASE, MODELS)
    assert f.handle(archive, A, CANCEL, voice=True).event == "new"
    r = f.handle(archive, "нет восемь", CANCEL, voice=True)
    assert r.event == "changed"
    ans = f.handle(archive, "посколько встреча с анной", CANCEL, voice=True)
    assert ans.event == "read" and ans.text == "В восемь."
    assert ans.item["body"] == "нет восемь" and ans.item["original"]["body"] == A
    assert f.handle(archive, "нет десять", CANCEL).event == "miss"
    assert f.handle(archive, Q, CANCEL).text == "В восемь."


def test_voice_query_never_fills_a_subject_or_a_number():
    from shira.fact_context import voice_question

    assert voice_question("восколько встреча с иваном") == "во сколько встреча с иваном"
    for q in [
        "сколько встреч у Анны?",
        "сколько яблок",
        "сколько 5 плюс 2",
        "сколько стоит встреча с анной",
        "у встречи с Анной нет времени",
        "по сколько в коробке",
    ]:
        assert voice_question(q) == q


@READY
def test_no_short_correction_or_speech_archive_with_desktop_source(tmp_path):
    from shira.worker import Local

    messages = []
    app = Local(BASE, MODELS, tmp_path, tmp_path, messages.append)

    def ask(t):
        app.command(
            {
                "cmd": "ask",
                "id": 2,
                "text": t,
                "episode_voice": True,
                "personal_facts": True,
                "personal": False,
            }
        )
        return messages[-1]

    def inputs(with_desktop):
        app.command({"cmd": "inputs", "mic": True, "system": with_desktop})

    try:
        assert app.episodes.set_enabled(True)
        inputs(True)
        assert ask(A).get("source") != "episode"
        assert app.episodes.stats()["total"] == 0
        inputs(False)
        assert ask(A).get("source") == "episode"
        app.command({"cmd": "cancel", "id": 3})
        assert ask(B).get("episode_op") == "miss"
        assert ask(Q).get("text") == "В пять."
        inputs(True)
        assert ask(Q).get("source") != "episode"
        assert not app.actions.task
    finally:
        app.close()
