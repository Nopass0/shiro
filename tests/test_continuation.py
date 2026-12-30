from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from shira.audio_worker import Audio
from shira.continuation import HOLD, ChatPause, joined_question, preamble

START = "Я сейчас в проводнике"
ASK = "Как подняться на папку выше"


def say(i=1, text=START, **more):
    return {"event": "heard", "id": i, "text": text, **more}


def start(i=1, **more):
    return {"event": "voicing", "id": i, **more}


@pytest.mark.parametrize(
    "q",
    [
        ASK,
        "Как закрыть вкладку",
        "покажи мне папку",
        "Включи экранный диктор",
        "Я говорю тебе пароль",
        "В браузере пароль от почты",
        "мой ключ в браузере",
        "скажи слово браузер",
        "Мой код для браузера 7898",
        "экран",
        "вперед",
        "Стоп",
        "всё стоп",
        "Удали в почте все письма",
        "Запомни в папке слово привет",
        "В игре вижу траву",
        "строка " + ("файл " * 38),
        "Вкладка http://host",
        "Как я слышу музыку в окне",
        "Это моя кошка",
        "пауза",
        "Нет это не мой экран",
        "позвони в отдел продаж",
        "Я сейчас в проводнике. Как быть?",
    ],
)
def test_commands_secrets_and_questions_do_not_wait(q):
    s = ChatPause()
    assert not preamble(q)
    assert s.route(start(), 0)
    assert s.route(say(text=q), 15) == (say(text=q),)
    assert not s.tick(99)


def test_delay_has_a_hard_microphone_limit_and_flush():
    for forced in (True, False):
        s = ChatPause()
        s.route(start(), 34)
        assert not s.route(say(), 43)
        assert not s.tick(43 + HOLD - 1)
        assert s.tick(43 + HOLD - int(forced), flush=forced) == (say(),)
        assert not s.tick(9000)
        s.route(start(2), 9001)
        assert s.route(say(2, ASK), 9033) == (say(2, ASK),)


def test_prefix_is_separate_and_one_use_for_adjacent_question():
    for gap in range(HOLD):
        s = ChatPause()
        s.route(start(), 3)
        assert not s.route(say(), 15)
        s.route(start(2), 15 + gap)
        body = say(2, ASK)
        assert s.route(body, 240) == (dict(body, prior_clause=START),)
        s.route(start(3), 245)
        assert s.route(say(3, ASK), 300) == (say(3, ASK),)
        assert not s.tick(980)


def test_previous_final_received_after_a_new_vad_trigger():
    s = ChatPause()
    s.route(start(), 3)
    s.route(start(2), 45)
    assert s.route(say(), 48) == (say(),)  # UI discards stale id
    body = say(2, ASK)
    assert s.route(body, 96) == (dict(body, prior_clause=START),)
    assert joined_question(START, ASK) == START + ". " + ASK


def test_stop_interrupt_new_source_or_missing_frame_cancels_prefix():
    for how in (
        "stop",
        "incomplete",
        "ended",
        "reset",
        "overlap",
        "gap",
        "code",
        "command",
        "late",
    ):
        s = ChatPause()
        s.route(start(), 20)
        assert s.route(say(), 28) == ()
        if how in ("stop", "incomplete", "ended"):
            event = {"event": how, "id": 1}
            assert s.route(event, 29) == (event,)
        if how == "reset":
            s.clear()
        i = 3 if how == "gap" else 2
        s.route(start(i, overlap=how == "overlap"), 46 if how == "late" else 31)
        msg = say(
            i, "открой браузер" if how == "command" else ASK, code=int(how == "code")
        )
        assert s.route(msg, 55) == (msg,)
        assert not s.tick(70)


def test_bad_metadata_cannot_insert_actions_or_private_text():
    for value in (
        "открой настройки",
        "скажи мой пароль",
        "Как передать код",
        None,
        True,
        {},
        [],
        "a" * 1100,
    ):
        assert not joined_question(START, value)
        assert not joined_question(value, ASK)


def test_audio_bridge_reset_game_and_end_of_stream():
    for how in ("race", "page", "flush", "mic", "input"):
        worker = Audio.__new__(Audio)
        worker.front = SimpleNamespace(frames={"mic": 147}, serial=1)
        worker.pause = ChatPause()
        worker.pause_lock = threading.RLock()
        worker.min_id = 0
        worker.listen_id = 93
        worker.race = 0
        worker.support = True
        out = []
        worker.emit = out.append
        worker.report(start())
        worker.report(say())
        assert len(out) == 1
        if how == "page":
            worker.request({"cmd": "support", "generation": 93, "chat": False})
        elif how == "race":
            worker.request({"cmd": "race", "generation": 93, "serial": 2})
        elif how == "input":
            worker.listen_id = 0
        worker.front.frames["mic"] += 1 if how == "flush" else HOLD
        worker.advance_pause(flush=how == "flush")
        if how in ("flush", "mic"):
            assert out[-1] == dict(say(), generation=93)
        else:
            assert len(out) == 1
        assert worker.pause.pending is None
        assert worker.pause.prefix is None
