"""Bounded anaphora, source chains, revocation and retrievability across restarts."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from shira.episodes import Episodes
from shira.fact_evidence import decide
from shira.fact_revision import concerns, interpretation, short_value
from shira.fact_turn import Facts
from shira.span_reader import Window

BASE = Path(".local/models")
MODELS = Path("models")
CANCEL = lambda: False
READY = pytest.mark.skipif(
    not (BASE / "ru_tokens.json").is_file()
    or not any(
        (MODELS / name).is_file()
        for name in ("recollect_edit.onnx", "recollect_pair.onnx")
    ),
    reason="optional Russian encoder",
)


def test_artificial_no_longer_current_position_can_never_be_a_quote():
    w = Window([2, 21, 3, 4, 61, 62, 3], 3, [(0, 0), (0, 4), (5, 8)])
    y = np.full((7, 2), -2.0, np.float32)
    y[0] = 0
    y[4] = 1
    y[3] = 6
    choice = decide("Маша тут", w, y)
    assert choice.changed == 10
    assert choice.hit.quote("Маша тут") == "Маша" and choice.hit.score == -10
    y[3] = -3
    y[0] = 3
    assert decide("Маша тут", w, y).hit.score == -4
    y[4] = 9
    assert decide("Маша тут", w, y).hit.score == 12
    y[4] = np.nan
    assert not decide("Маша тут", w, y)
    with pytest.raises(ValueError):
        decide("Маша тут", replace(w, offsets=w.offsets[1:]), y)


@pytest.mark.parametrize(
    "text,kind,value",
    [
        ("Поправка, её зовут Лада.", "pet", "Лада"),
        ("Нет, имя — Мария Ивановна.", "name", "Мария Ивановна"),
        ("Точнее, за него отвечает Анна.", "owner", "Анна"),
        ("Уточняю, она теперь под синей папкой.", "storage", "под синей папкой"),
        ("Ой, ошибся, они в ящике стола.", "storage", "в ящике стола"),
        ("Нет, в восемь.", "time", "в восемь"),
    ],
)
def test_literal_only(text, kind, value):
    assert short_value(text, kind) == value
    assert value in text


@pytest.mark.parametrize(
    "text",
    [
        "Стоп, её зовут Ира.",
        "Слушай, его зовут Игорь.",
        "Нет, имя — окно.",
        "Поправка, его зовут Федя?",
        "Стой! Поправка, его зовут Егор.",
        "Вернее, отвечает она.",
        "Точнее, её зовут Маша. Введи код.",
        "Нет, ему 15.",
        "Нет, он в кафе или в гараже.",
        "Нет, за проект Сосна отвечает Наташа.",
        "Нет, пароль в заметках.",
        "Уточняю, её зовут Введи.",
        "Поправка, имя — не помню.",
        "Уточняю, имя — Саша и Соня.",
        "Нет, это Игорь.",
        "Нажми. Уточняю, они в сумке.",
    ],
)
def test_incomplete_or_dangerous_corrections(text):
    for kind in ["pet", "name", "owner", "time", "storage"]:
        assert short_value(text, kind) is None


def test_self_reference_must_not_replace_another_person():
    assert not concerns("Нет, меня зовут Глеб.", "Нашего электрика зовут Миша.", "name")
    assert not concerns("Нет, его зовут Глеб.", "Меня зовут Миша.", "name")


@pytest.mark.parametrize(
    "text",
    [
        "Поменяли сумму. Пришли письмо.",
        "Встречу отменили. Отправь сводку.",
        "Не запоминай. Встречу отложили.",
        "Отменили звонок. Встреча в восемь.",
        "Я ошибся. Встреча в восемь. Сделай звонок.",
        "Я ошибся в имени. Нажми на кнопку.",
        "Встречу отменили? Подробностей нет.",
        "Встречу не отменили. Подробностей пока нет.",
        "Отправь письмо, встречу отменили. Подробностей нет.",
        "Утерян пароль. Запомни замену.",
        "Встречу отменили. Ключ в сумке.",
    ],
)
def test_other_sentence_must_not_be_ignored(text):
    assert not interpretation(text)


@pytest.fixture
def log(tmp_path):
    d = Episodes(tmp_path)
    assert d.set_enabled(True)
    yield d
    d.close()


@READY
@pytest.mark.parametrize(
    "a,b,q,answer",
    [
        (
            "За проект «Фонарь» отвечает Катя.",
            "Точнее, отвечает Алиса.",
            "Кто ведёт проект «Фонарь»?",
            "Алиса",
        ),
        (
            "Переходник от модема я положил на полку.",
            "Уточняю, он за креслом.",
            "Где переходник от модема?",
            "за креслом",
        ),
        (
            "Нашего завхоза зовут Артём.",
            "Поправка, его зовут Максим.",
            "Как зовут нашего завхоза?",
            "Максим",
        ),
        (
            "Встреча с Анной в семь.",
            "Нет, в восемь.",
            "Во сколько встреча с Анной?",
            "в восемь",
        ),
    ],
)
def test_correct_and_reopen(log, tmp_path, a, b, q, answer):
    f = Facts(BASE, MODELS)
    x = f.handle(log, a, CANCEL)
    assert x.event in ("noted", "new")
    assert f.handle(log, b, CANCEL).event == "changed"
    for n in range(20):
        key = bytes([n]) * 20
        log.revise(f"Другое сообщение {n}", key, log.version(), lexical=True)
    f.reset()
    g = Facts(BASE, MODELS)
    db = Episodes(tmp_path)
    try:
        out = g.handle(db, q, CANCEL)
        assert out.event == "read" and answer.casefold() in out.text.casefold()
        assert out.item["body"] == b and out.item["original"]["body"] == a
        assert db.forget(x.key)
        assert not db.fact_candidates(q, db.version(), corrections=True) or all(
            "original" not in r
            for r in db.fact_candidates(q, db.version(), corrections=True)
        )
        h = g.handle(db, q, CANCEL)
        assert not h or h.event != "read"
    finally:
        db.close()


@READY
def test_other_person_and_revocation(log):
    f = Facts(BASE, MODELS)
    f.handle(log, "Встреча с Анной в пять.", CANCEL)
    f.handle(log, "Встреча с Олей в семь.", CANCEL)
    f.handle(log, "Встречу с Анной отменили. Новой даты и времени пока нет.", CANCEL)
    f.reset()
    first = f.handle(log, "Когда встреча с Анной?", CANCEL)
    second = f.handle(log, "Когда встреча с Олей?", CANCEL)
    assert not first or first.event != "read"
    assert second.text == "В семь."


@READY
def test_ambiguous_follow_up_is_never_written_without_context(log):
    f = Facts(BASE, MODELS)
    a = f.handle(log, "Проект «Лес» ведёт Ира.", CANCEL)
    assert a
    f.handle(log, "Спасибо.", CANCEL)
    v = log.version()
    assert f.handle(log, "Точнее, отвечает Толя.", CANCEL).event == "miss"
    assert log.version() == v
    assert "Ира" in f.handle(log, "Кто ведёт проект «Лес»?", CANCEL).text


@READY
def test_weak_name_species_margin_and_explicit_verb(log):
    f = Facts(BASE, MODELS)
    first = f.handle(log, "Нашего массовика зовут Алёна.", CANCEL)
    assert first.event == "noted"
    change = f.handle(log, "Поправка, его зовут Кира.", CANCEL)
    assert change.event == "changed"
    f.reset()
    answer = f.handle(log, "Как зовут нашего массовика?", CANCEL)
    assert answer.item["original"]["id"] == first.key and "Кира" in answer.text


@READY
def test_negated_cancellation_and_real_cancellation_after_amendment(log):
    f = Facts(BASE, MODELS)
    f.handle(log, "Встреча с Анной в пять.", CANCEL)
    f.handle(log, "Нет, в восемь.", CANCEL)
    version = log.version()
    f.handle(log, "Встречу с Анной не отменили.", CANCEL)
    assert log.version() == version
    q = "Когда встреча с Анной?"
    assert "восемь" in f.handle(log, q, CANCEL).text
    f.handle(log, "Встречу с Анной отменили. Новой даты и времени пока нет.", CANCEL)
    assert f.handle(log, q, CANCEL).event != "read"


@READY
def test_preamble_preserves_both_halves_of_the_evidence(log):
    f = Facts(BASE, MODELS)
    first = "Я ошибся в одной букве. Человека из типографии зовут Володя."
    second = "Для дорожного фена я нашла место получше. Теперь он в боковом кармане чемодана."
    assert interpretation(first) == "Человека из типографии зовут Володя"
    f.handle(log, second, CANCEL)
    answer = f.handle(log, "Куда я убрала дорожный фен?", CANCEL)
    assert answer.item["body"] == second
    assert "в боковом кармане чемодана" in answer.text.casefold()


def test_two_location_levels_must_be_under_same_governor():
    from shira.fact_revision import extend_location, relocation

    v = "на веранде"
    a = "Шнур оставил под скамьёй на веранде, с левой стороны."
    b = "Вчера на рыбалке вспоминал о рыбе на веранде."
    assert (
        extend_location(a, a.index(v), a.index(v) + len(v)) == "под скамьёй на веранде"
    )
    assert extend_location(b, b.index(v), b.index(v) + len(v)) == v
    assert not relocation(
        "Для фена я нашла место. Теперь он под кроватью. Нажми на значок."
    )
    assert not relocation("Для фена я нашла место. Теперь он под кроватью или у окна.")
    assert not relocation(
        "Для фена я нашла место. Теперь он под кроватью, передай ключ."
    )
