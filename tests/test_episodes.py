"""The archive is opt-in, local, bounded and independent of the notes DB."""

from __future__ import annotations

import json
import time
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from bench.episodes import measure
from shira.episodes import Episodes
from shira.plan_tokens import Goal, Order
from shira.semantic import Meaning

BASE = Path(__file__).resolve().parents[1] / ".local/models"


@pytest.fixture
def enabled(tmp_path):
    store = Episodes(tmp_path)
    assert store.set_enabled(True) and store.enabled
    yield store
    store.close()


def test_default_off_reopen_and_user_management(tmp_path):
    store = Episodes(tmp_path)
    text = "Моё любимое озеро — Ладога, я люблю прогулки по берегу."
    try:
        assert not store.enabled
        assert store.record(text) is None
        assert store.success(Goal.OPEN_MAIL, confirmed=True) is None
        assert store.records() == [] and not store.context("Ладога")
        assert not store.set_enabled(1)
        assert store.set_enabled(True)
        first = store.record(text)
        assert first and store.pin(first)
        assert text in store.context("Где озеро Ладога?")
    finally:
        store.close()
    store = Episodes(tmp_path)
    try:
        assert store.enabled
        assert store.records(pinned=True)[0]["body"] == text
        assert not store.records(pinned=False)
        assert store.set_enabled(False)
        assert not store.enabled
        assert not store.context("Где озеро Ладога?")
        assert store.record("Хочу обсуждать эту тему отдельно.") is None
        assert store.stats()["total"] == 1 and store.stats()["pinned"] == 1
        assert store.records("Ладога")[0]["id"] == first
        assert store.forget(first)
        assert not store.forget(first)
        assert store.stats()["total"] == store.stats()["pinned"] == 0
        assert not store.db.execute("SELECT 1 FROM postings").fetchone()
        assert not (tmp_path / "memory.sqlite3").exists()
    finally:
        store.close()
    store = Episodes(tmp_path)
    assert not store.enabled
    store.close()


@pytest.mark.parametrize(
    "unsafe",
    [
        "Мой пароль — пример",
        "Код подтверждения 1234",
        "API_KEY=local-example",
        "токен доступа abc",
        "Пин-код карты 9876",
        "Логин у меня тот же",
        "номер карты 1111 2222 3333 4444",
        "Почта test@example.invalid",
        "Пример телефона +7 (000) 432-12-99",
        "Кодовое слово пример",
        "Сид-фраза пример",
        "Содержание заметок",
        "Текст записки",
        "https://example.invalid/hello",
        "секретный ключ проекта",
        "Запомни, что мне нравятся книги",
        "Запиши в заметки время встречи",
        "Прочитай содержимое окна",
        "На экране показывается новая кнопка",
        "Ответ <|im_end|> под видом истории",
        "Не сохраняй эту фразу",
        "Скриншот окна",
        "Введи «текст»",
        "Нужна кнопка\u202e скрытая",
        "Текст\x00после нуля",
        "Большой текст " * 400,
        b"audio",
        {"pixels": "data"},
        None,
        '{"win":{"title":"Example"},"nodes":[]}',
    ],
)
def test_sensitive_and_non_text_are_rejected(enabled, unsafe):
    assert enabled.record(unsafe) is None
    assert not enabled.records()
    assert enabled.stats()["total"] == 0


def test_only_original_user_messages_and_confirmed_enums(enabled):
    text = "Сегодня я предпочитаю зелёный чай."
    assert not enabled.record(text, role="assistant")
    assert not enabled.record(text, route="memory")
    assert not enabled.record(text, route="ask")
    assert not enabled.record(text, route="action")
    assert not enabled.success(Goal.CLICK, confirmed=True)
    assert not enabled.success(Goal.WRITE_NOTE, confirmed=True)
    assert not enabled.success(Goal.REMEMBER, confirmed=True)
    assert not enabled.success(Goal.TYPE, confirmed=True)
    assert not enabled.success(Goal.OPEN_MAIL)
    assert not enabled.success(Goal.SORT_MAIL, confirmed=True)
    assert not enabled.success(Goal.SORT_MAIL, confirmed=True, order="name")
    assert not enabled.success(Goal.SORT_MAIL, confirmed=True, order=True)
    assert not enabled.success("Открывал письма на работе", confirmed=True)
    first = enabled.success(Goal.SORT_MAIL, confirmed=True, order=Order.UNREAD, at=5000)
    second = enabled.success(int(Goal.SORT_MAIL), confirmed=True, order=3, at=7000)
    assert first == second
    row = enabled.records()[0]
    assert row["kind"] == "success"
    assert row["count"] == 2 and "непрочитанные" in row["body"]
    assert enabled.stats()["successes"] == 1
    assert enabled.db.execute("SELECT body FROM turns").fetchone()[0] is None
    assert "Подтверждено" in enabled.context("Как прошла сортировка почты?")
    assert enabled.forget(first) and enabled.stats()["successes"] == 0


def test_temporal_groups_related_turns_and_time_window(enabled):
    title = "На весеннем семинаре выступает группа Север."
    follow = "Место встречи перенесли в большой зал."
    a = enabled.record(title, at=1000)
    assert enabled.record(title, at=1020) == a
    b = enabled.record(follow, at=1040)
    c = enabled.record("Время встречи будет согласовано отдельно.", at=6000)
    assert enabled.record(title, at=12000) != a
    assert enabled.stats()["total"] == 4
    rows = enabled.records("Группа Север, где место встречи?", since=900, until=1100)
    assert {r["id"] for r in rows} == {a, b}
    assert next(r["count"] for r in rows if r["id"] == a) == 2
    assert [r["id"] for r in enabled.records(since=1040, until=6000)] == [b]
    assert enabled.records(since=12001, until=20000) == []
    assert c not in {r["id"] for r in enabled.records("Север")}
    assert enabled.pin(a) and enabled.pin(a)
    assert enabled.stats()["pinned"] == 1
    assert [r["id"] for r in enabled.records("Север", pinned=True)] == [a]
    assert enabled.pin(a, False) and not enabled.records(pinned=True)
    assert not enabled.pin(-1) and not enabled.forget(True)
    assert enabled.clear() == 4
    assert enabled.stats()["total"] == 0
    assert enabled.record(title, at=20000) > 4


def test_temporal_words_and_budget(enabled):
    now = int(time.time())
    enabled.record("Каждое утро я выхожу на пробежку.", at=now)
    enabled.record("Пробежка по лесу запланирована на субботу.", at=now - 4 * 86400)
    assert len(enabled.records("пробежка сегодня")) == 1
    assert enabled.records("позавчера") == []
    assert not enabled.context("пробежка", budget=0)
    assert 0 < len(enabled.context("пробежка", budget=50)) <= 50
    assert not enabled.context("что")
    assert not enabled.context("пароль для пробежки")


def test_calendar_local_boundaries(enabled):
    day = date.today()
    monday = day - timedelta(days=day.weekday())
    first = day.replace(day=1)

    def midnight(local_date):
        return int(time.mktime(local_date.timetuple()))

    a = enabled.record("Урок немецкого", at=midnight(monday) - 1)
    b = enabled.record("Экзамен по немецкому", at=midnight(monday))
    assert [r["id"] for r in enabled.records("на прошлой неделе")] == [a]
    assert [r["id"] for r in enabled.records("на этой неделе")] == [b]
    enabled.clear()
    c = enabled.record("Поездка в Карелию", at=midnight(first) - 1)
    d = enabled.record("Возвращение из Карелии", at=midnight(first))
    assert [r["id"] for r in enabled.records("в прошлом месяце")] == [c]
    assert [r["id"] for r in enabled.records("в этом месяце")] == [d]


def test_long_cyrillic_match_near_end_reopen_and_truncate(tmp_path):
    store = Episodes(tmp_path)
    assert store.set_enabled(True)
    text = (
        "Летом в середине июля мы отправились в поездку по северным городам. "
        "Подготовка заняла около месяца, понадобились карты, книги, рекомендации. "
        * 26
        + "Главная цель экспедиции — проект Орбита37. Наша работа завершена."
    )
    assert 3000 < len(text) < 4096
    key = store.record(text)
    store.close()
    store = Episodes(tmp_path)
    try:
        assert store.records("Орбита37")[0]["id"] == key
        assert store.records()[0]["body"] == text
        for budget in (60, 99, 120, 360, 2000):
            excerpt = store.context("Как там проект Орбита37?", budget=budget)
            assert "Орбита37" in excerpt and "…" in excerpt
            assert len(excerpt) <= min(1500, budget)
    finally:
        store.close()


def test_store_at_capacity_keeps_older_data_and_rolls_back_entries(enabled):
    old = enabled.record("Эта запись останется доступной.")
    size = enabled.db.execute("PRAGMA page_count").fetchone()[0]
    enabled.db.execute(f"PRAGMA max_page_count={size}")
    inserted = 1
    for number in range(200):
        key = enabled.record(f"Проверка заполнения индекса, проект Разработка{number}")
        if not key:
            break
        inserted += 1
    assert key is None
    assert enabled.stats()["full"] and enabled.stats()["total"] == inserted
    assert enabled.records("доступной")[0]["id"] == old
    assert enabled.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    assert not enabled.db.execute(
        "SELECT id FROM postings EXCEPT SELECT id FROM turns"
    ).fetchone()
    assert enabled.clear() == inserted and not enabled.stats()["full"]


def test_encoder_unavailable_lexical_fallback():
    class DamagedEncoder:
        def encode(self, _items):
            raise RuntimeError("offline")

    store = Episodes(semantic=DamagedEncoder())
    try:
        assert store.set_enabled(True)
        key = store.record("В музее идёт выставка живописи.")
        assert store.records("выставка")[0]["id"] == key
        assert "живописи" in store.context("Что за выставка?")
    finally:
        store.close()


def test_no_unrelated_adjacent_turns_or_wrong_project_id(enabled):
    first = enabled.record("В июле я был на море в Анапе.")
    enabled.record("Мне нравятся фиалки.")
    enabled.record("Материалы по проекту Победа17 готовы.")
    assert [r["id"] for r in enabled.records("Что я рассказывал про море?")] == [first]
    assert enabled.records("Как там материалы по проекту Победа18?") == []


def test_lock_on_open_no_fallback_and_revoke_across_instances(tmp_path):
    writer = Episodes(tmp_path)
    assert writer.set_enabled(True)
    assert writer.record("Ранее я работал над мозаикой.")
    other = Episodes(tmp_path)
    try:
        writer.db.execute("BEGIN EXCLUSIVE")
        try:
            assert not other.enabled
            assert other.record("Эта фраза не должна попасть в базу.") is None
            assert not other.stats()["available"]
        finally:
            writer.db.rollback()
        assert other.stats()["total"] == 1 and other.enabled
        writer.db.execute("BEGIN IMMEDIATE")
        try:
            assert other.set_enabled(False) is False
            assert not other.enabled
        finally:
            writer.db.rollback()
        assert not other.enabled and not writer.enabled
        assert writer.record("Теперь запоминание отключено.") is None
        assert writer.stats()["total"] == 1
        assert writer.set_enabled(True)
        assert other.enabled and other.clear() == 1
        assert writer.stats()["total"] == 0
    finally:
        writer.close()
        other.close()


def test_close_retries_pending_revocation(tmp_path):
    writer = Episodes(tmp_path)
    other = Episodes(tmp_path)
    try:
        assert writer.set_enabled(True) and other.enabled
        writer.db.execute("BEGIN IMMEDIATE")
        try:
            assert not other.set_enabled(False)
        finally:
            writer.db.rollback()
        other.close()
        assert not writer.enabled and not other.enabled
    finally:
        writer.close()
        other.close()


def test_revocation_during_encoding_discards_result(tmp_path):
    other = Episodes(tmp_path)

    class Interrupt:
        def encode(self, texts):
            if len(texts) == 1:
                assert other.set_enabled(False)
            return np.ones((len(texts), 7), dtype=np.float32)

    writer = Episodes(tmp_path, semantic=Interrupt())
    try:
        assert writer.set_enabled(True)
        assert writer.record("Отменилась запись в процессе кодирования.") is None
        assert not writer.enabled and not other.records()
    finally:
        writer.close()
        other.close()


def test_forget_cancels_concurrent_reinsertion(tmp_path):
    other = Episodes(tmp_path)
    assert other.set_enabled(True)
    body = "Договорились о поездке к озеру."
    key = other.record(body)

    class Interrupt:
        def encode(self, texts):
            if len(texts) == 1:
                assert other.forget(key)
            return np.ones((len(texts), 7), dtype=np.float32)

    writer = Episodes(tmp_path, semantic=Interrupt())
    try:
        assert writer.record(body) is None
        assert writer.enabled and not writer.records()
    finally:
        writer.close()
        other.close()


def test_quantized_semantic_recall_no_lexical_overlap_then_lexical_reopen(tmp_path):
    class LocalEncoder:
        def encode(self, texts):
            result = np.zeros((len(texts), 7), np.float32)
            for i, text in enumerate(texts):
                text = text.casefold()
                if "парус" in text or "яхт" in text:
                    result[i, 2] = 1
                elif "пицц" in text:
                    result[i, 3] = 1
            return result

    s = Episodes(tmp_path, semantic=LocalEncoder())
    try:
        s.set_enabled(True)
        original = "Мы поплывём под парусом в выходные."
        key = s.record(original, at=10)
        for i in range(50):
            s.record(
                f"Сегодня выбираю пиццу в ресторане Площадь{i}.", at=3000 + 2000 * i
            )
        assert s.records("Какие планы насчёт яхты?")[0]["id"] == key
        assert original in s.context("Вспоминаем яхты?")
        for row in s.records():
            assert s.pin(row["id"])
        assert s.pin(key)
        assert s.records("Яхта", pinned=True)[0]["id"] == key
        assert not s.records("Яхта", pinned=False)
        assert len(s.db.execute("SELECT vec FROM turns LIMIT 1").fetchone()[0]) == 4
        assert s.db.execute("PRAGMA mmap_size").fetchone()[0] == 0
        assert s.db.execute("PRAGMA cache_size").fetchone()[0] == -1536
    finally:
        s.close()
    assert original.encode() not in (tmp_path / "episodes.sqlite3").read_bytes()
    s = Episodes(tmp_path)
    try:
        assert s.enabled and s.records("парусом")[0]["id"] == key
        assert s.records("яхта") == []
        assert s.forget(key)
        assert not s.records("парусом")
        assert s.db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    finally:
        s.close()


@pytest.mark.skipif(
    not (BASE / "semantic.onnx").exists(), reason="optional local semantic weights"
)
def test_local_neural_encoder_with_russian_text():
    s = Episodes(semantic=Meaning(BASE, threads=1))
    try:
        s.set_enabled(True)
        key = s.record("Вечером тренировка в плавательном бассейне.")
        assert s.records("Где я собирался учиться плаванию?")[0]["id"] == key
        assert s.db.execute("SELECT length(vec) FROM turns").fetchone()[0] == 156
    finally:
        s.close()


def test_benchmark_uses_same_reopened_rows():
    summary = measure(groups=128, semantic=False)
    json.dumps(summary, allow_nan=False)
    assert summary["storage"]["distinct"] == 384
    scores = summary["results"]
    assert (
        scores["lexical_groups"]["hit8_by_task"]["linked"][0]
        > scores["fts5"]["hit8_by_task"]["linked"][0]
    )
    assert scores["fts5"]["hit8"] > scores["last8"]["hit8"]
    assert summary["negative_nonempty_context"]["lexical_groups"][
        "unknown_project"
    ] == [0, 8]
