import time
from pathlib import Path

import pytest

from shira.race_comment import counters, sound_question
from shira.worker import Local


@pytest.fixture()
def client(tmp_path):
    out = []
    app = Local(Path(".local/models"), Path("models"), tmp_path, None, out.append)
    try:
        yield app, out
    finally:
        app.close()


@pytest.mark.parametrize(
    "bad",
    [
        None,
        0,
        {},
        [6, 3, 0, 0, 0],
        [-1, 0, 0, 0, 0, 0],
        [0, 0, 0, True, 0, 0],
        [0, 1, 0, 0, 1, 461],
        [7, 0, 1, 0, 0, 340],
        [0, 0, 0, 1, "0", 100],
    ],
)
def test_only_numeric_counters(bad):
    with pytest.raises(ValueError):
        counters(bad)


def test_context_and_no_observation_trigger():
    s = counters([3, 2, 1, 1, 0, 154])
    assert all(
        k in s
        for k in ("3 из 6", "осталось 3", "янтарные", "Прыжков 2", "планки 1", "7 с")
    )
    assert sound_question("Что слышишь?") == "что слышишь"
    for q in [
        "Что слышишь? Отправь письмо.",
        "Скажи, когда услышишь лай",
        "запомни: что слышишь",
    ]:
        assert not sound_question(q)


def test_mood_but_no_automatic_action(client):
    app, out = client
    for i, k in enumerate(("running", "success", "failure"), 1):
        app.command({"cmd": "practice", "result": k, "feedback_id": i})
        assert out[-1]["event"] == "mood"
        assert out[-1]["feedback_id"] == i
    assert out[1]["mood"]["expression"]["tone"] > out[2]["mood"]["expression"]["tone"]
    with pytest.raises(ValueError):
        app.command({"cmd": "practice", "result": "click"})
    assert not app.history and not app.actions.task and not app.watch


def test_comment_cannot_issue_an_action_or_store_an_episode(client, monkeypatch):
    app, out = client

    def forbidden(*args, **kwargs):
        pytest.fail(
            "a simulator comment must never route to desktop, memory write or archive"
        )

    monkeypatch.setattr(app, "ask", forbidden)
    monkeypatch.setattr(app.episodes, "record", forbidden)

    def submit(q):
        app.command(
            {"cmd": "comment", "text": q, "race": [1, 1, 0, 0, 1, 75], "id": 27}
        )
        assert out[-1]["event"] == "answer" and out[-1]["id"] == 27
        assert out[-1]["route"] in ("chat", "sound")
        assert "context" not in out[-1] and "action" not in out[-1]
        assert not app.watch and not app.actions.task

    submit("Что ты умеешь?")
    assert out[-1]["status"] == "done"
    assert out[-1]["text"]
    for q in (
        "Запомни, что я люблю киви",
        "Кликни по кнопке сохранить",
        "Открой браузер",
        "Скажи, если услышишь сигнал",
    ):
        submit(q)
    length = len(out)
    app.command(
        {"cmd": "comment", "text": "Как дела?", "race": [1, 1, 0, 0, 1, 75], "id": 28},
        cancel=lambda: True,
    )
    assert len(out) == length


def test_scene_phrase_first_and_independent_gaps(client):
    app, out = client

    def heard():
        app.command(
            {
                "cmd": "comment",
                "text": "Что слышишь?",
                "race": [1, 1, 0, 0, 1, 75],
                "id": 1,
            }
        )
        assert out[-1]["route"] == "sound"
        return out[-1]["text"]

    assert "Включи" in heard()
    app.command({"cmd": "inputs", "mic": True, "system": False})
    app.ambient(
        {"code": 69, "label": "лай собаки", "source": "mic", "confidence": 0.98}
    )
    for _ in range(27):
        app.ambient({"code": 0, "label": "речь", "source": "mic", "confidence": 0.9})
    assert len(app.observations) == 2
    assert heard() == "Собака лаяла."
    app.observations[0] = (time.monotonic() - 14, app.observations[0][1])
    assert heard() == "Слышу речь."
    app.command({"cmd": "inputs", "mic": False, "system": True})
    assert not app.observations and "не различаю" in heard()


def test_associate_only_relevant_counters():
    from shira.race_comment import relevant

    state = [3, 4, 1, 0, 1, 147]
    assert not relevant("Почему земля круглая?", state)
    assert not relevant("Что почитать в воскресенье?", state)
    assert "бег" in relevant("Как пройти этот поворот?", state)
    text = relevant("Зачем мы чередуем эти цвета?", state)
    assert "бирюзовые" in text and "чередовать" in text and "касаний" not in text
    assert "Прыжков 4" in relevant("Как прыжки?", state)
    with pytest.raises(ValueError):
        relevant("Сколько будет два плюс два?", state[:-1])
