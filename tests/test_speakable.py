"""Only checked tokens with following speech, no synthetic tail marker."""

from collections import deque
from pathlib import Path
from types import SimpleNamespace

import pytest

from shira.playout import voice_pools
from shira.speakable import boundary
from shira.worker import Local


def test_pool_budget():
    assert [voice_pools(i) for i in [1, 2, 3, 4, 8, 36]] == [
        (1, 1),
        (1, 1),
        (1, 2),
        (1, 2),
        (2, 2),
        (2, 2),
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Первая мысль закончена.",
        "Первая мысль закончена.    ",
        "Это было в далёком 2001 г. в Москве",
        "Расстояние на схеме всего 3 см. Что",
        "Кругом лежали снег, лёд, ветки",
        "Итоговая сумма в отчёте 123,45 руб. Срок",
        "Это просто удивительно, но",
        "Тут ровно четыре важных момента, нота первая",
        "Отправь пожелание «Доброе утро, а после обеда",
        "Номер этого заказа теперь 125, но я",
        "Ага. Ну",
        "Так. Да!",
        "Проверим ссылку https://example.com/path, а затем",
    ],
)
def test_no_premature_or_incomplete_boundary(text):
    assert boundary(text) == 0


def test_lookahead_and_single_connected_clause():
    prefix = "Будем держаться ближе к центру, "
    sample = prefix + "чтобы пройти дальше"
    assert boundary(sample) == len(prefix)
    assert not boundary(sample, initial=False)
    assert not boundary(prefix + "чтобы ")
    first = "Впереди два поворота. "
    assert boundary(first + "Один") == len(first)
    assert boundary(first + "Один", initial=False) == len(first)


def test_workers_stream_is_a_partition_of_verified_text():
    trace = []
    app = Local.__new__(Local)
    app.emit = trace.append
    app.history = deque(maxlen=8)
    app.faq, app.lookup = [], {}
    app.gguf = Path("unused")
    app.episodes = SimpleNamespace(context=lambda _q: "")
    result = (
        "Будем держаться ближе к центру, чтобы пройти дальше. "
        "Осторожно на повороте! Лучше свернуть заранее."
    )

    def generate(query, **kwargs):
        for k in range(len(result) + 1):
            kwargs["on_text"](result[:k])
        return result

    app.generator = SimpleNamespace(generate=generate, trace={}, clear=lambda: None)
    out = {"route": "chat", "status": "done"}
    app.talk(
        9, "Что я могу улучшить на поворотах?", out, {"length": "short"}, lambda: False
    )
    voice = [e for e in trace if e["event"] == "speech"]
    assert len(voice) > 1
    assert all(e["id"] == 9 and e["text"].strip() for e in voice)
    assert sum(e["last"] for e in voice) == 1 and voice[-1]["last"]
    assert "".join(e["text"] for e in voice) == out["text"] == result
