"""Skill bindings are suggestions only. No browser, window handle or sender."""

import pytest

from shira.brief import Brief
from shira.plan_tokens import Goal, Order


@pytest.fixture(scope="module")
def brief():
    return Brief()


@pytest.mark.parametrize(
    ("text", "expect"),
    [
        (
            "Нажми на кнопку Вопросы, а затем прокрути список вниз.",
            [{"goal": "CLICK", "target": "Вопросы"}, {"goal": "SCROLL_DOWN"}],
        ),
        (
            "В почте найди мартовский отчёт, а затем пролистай вверх.",
            [
                {"goal": "MAIL_QUERY", "content": "мартовский отчёт"},
                {"goal": "SCROLL_UP"},
            ],
        ),
        (
            "Прокрути страницу вверх. Нажми ссылку «Архив смен».",
            [{"goal": "SCROLL_UP"}, {"goal": "CLICK", "target": "Архив смен"}],
        ),
        (
            "Поищи на странице «Пункт А, затем Б». Вернись назад в браузере.",
            [{"goal": "FIND", "content": "Пункт А, затем Б"}, {"goal": "BROWSE_BACK"}],
        ),
        (
            "Отсортируй письма по дате и прокрути список вниз.",
            [{"goal": "SORT_MAIL", "order": "DATE"}, {"goal": "SCROLL_DOWN"}],
        ),
        (
            "Отсортируй по отправителю. Открой вкладку Входящие сообщения.",
            [
                {"goal": "SORT_MAIL", "order": "SENDER"},
                {"goal": "CLICK", "target": "Входящие сообщения"},
            ],
        ),
        (
            "Найди в почте «Июнь», потом прокрути ниже, затем нажми кнопку Архив.",
            [
                {"goal": "MAIL_QUERY", "content": "Июнь"},
                {"goal": "SCROLL_DOWN"},
                {"goal": "CLICK", "target": "Архив"},
            ],
        ),
        (
            "Отсортируй почту, сначала непрочитанные.",
            [{"goal": "SORT_MAIL", "order": "UNREAD"}],
        ),
    ],
)
def test_screen_commands_preserve_authorized_literal_slots(brief, text, expect):
    out = brief.parse(text)
    assert out["kind"] == "screen" and out["status"] == "ready"
    assert out["params"] == {"screen": expect, "send": False}
    assert out["end"] == 0 and out["vars"] == {}
    assert out["steps"] == [item["goal"] for item in expect]
    for step in out["params"]["screen"]:
        assert step["goal"] in Goal.__members__
        if "order" in step:
            assert step["order"] in Order.__members__
        assert not {"action", "x", "y", "handle", "pid"} & step.keys()
    with pytest.raises(ValueError):
        brief.shift(text)


@pytest.mark.parametrize(
    "text",
    [
        "Нажми кнопку «Переслать».",
        "Выбери ссылку «Обновления» и опубликуй список.",
        "Прокрути страницу ниже, а потом нажми Подтвердить.",
        "Нажми кнопку А или Б.",
        "Нажми кнопку.",
        "Не нажимай на вкладку Вчера.",
        "Прокрути список.",
        "Листай вверх и вниз.",
        "Прокрути до даты заказа.",
        "Прокрути на три экрана вниз.",
        "Отсортируй письма по дате и отправителю.",
        "Упорядочь входящие, старые сначала.",
        "Введи цифры в неизвестное поле.",
        "В почте найди «Отпуск» или «Праздник».",
        "В браузере поищи в интернете прогноз.",
        "Нажми кнопку Скорость. Очисти историю.",
        "Сначала опубликуй, потом пролистай вниз.",
        "Открой настройки аккаунта.",
        "Листай ниже. Заверши работу компьютера.",
        "Нажми вкладку Прочее. Потом подели стоимость материалов на три.",
        "Прокрути вниз. " * 9,
    ],
)
def test_no_partial_or_risky_screen_plan(brief, text):
    out = brief.parse(text)
    assert out["status"] != "ready" and not out["steps"]
    assert not out["end"] and "screen" not in out["params"]
