"""Regression cases for contextual question handling in the offline app."""

import numpy as np
import pytest
from pathlib import Path
from shira.reply_tokens import TOPICS, TAGS, Thread
from shira.smalltalk import Speaker, supported
from shira.situations import GRAPH, combine, accept, Situations
from shira.worker import Local

BASE = Path(".local/models")
READY = pytest.mark.skipif(
    not (BASE / "ru_tokens.json").is_file(), reason="CPU Russian encoder is optional"
)
MODELS = Path("models")


def test_contextual_mixer_checks_shape_and_finite_values():
    z = np.zeros(len(TAGS) + 2, dtype="f")
    a = np.zeros(len(TAGS), dtype="f")
    assert not accept(combine(z, a, 0.0, -1), -1)
    assert combine(z[:4], a, 0.0, -1) is None
    assert combine(z, a, float("nan"), -1) is None
    z[-1] = np.nan
    assert combine(z, a, 0.0, -1) is None
    z[-1] = 1.0
    a[2] = np.inf
    assert combine(z, a, 0.0, -1) is None


def test_no_output_while_quiet_or_without_history():
    n = Speaker.open(MODELS, True)
    t = Thread(TOPICS.index("work"), 0, 0)
    for x in ("listen", "next", "next", "thanks"):
        r = n.make(TAGS.index("@" + x), t, {})
        assert r and r.thread.quiet
        t = r.thread
    assert n.make(TAGS.index("@why"), Thread(), {}) is None


def test_unsupported_text_remains_off_dialogue_path():
    assert not supported("Дай картинку с паролем")
    assert not supported("Что такое договор?")
    assert not supported("Составь таблицу по результатам")
    assert not supported("Нарисуй картинку в браузере")
    assert supported("Спасибо, что дала договорить.")
    assert supported("А почему ты так считаешь?")


@READY
def test_live_graph_reads_a_single_topic_and_stays_stateless(tmp_path):
    from shira.semantic import Meaning
    from shira.affect import masked

    encoder = Meaning(BASE)
    model = Situations.open(MODELS, encoder)
    assert model and model.history
    text = masked("Осталось два занятия, а что будем делать потом?")
    a = model.predict(text, -1)
    b = model.predict(text, TOPICS.index("exam"))
    assert np.max(np.abs(a - b)) > 0.02
    np.testing.assert_array_equal(model.predict(text, -1), a)
    assert model.predict(text, len(TOPICS)) is None
    assert model.predict("да " * 80, -1) is None
    assert model.predict(text, True) is None
    (tmp_path / GRAPH).write_bytes(b"not a model")
    assert Situations.open(tmp_path, encoder) is None


@READY
def test_narratives_never_enable_commands_or_drop_a_stop(tmp_path):
    events = []
    app = Local(BASE, MODELS, tmp_path, tmp_path, events.append)

    def ask(q):
        app.command(dict(id=len(events) + 1, cmd="ask", text=q, personal=True))
        return events[-1]

    try:
        r = ask("День начался хорошо, потом я устала и так хочется отдохнуть")
        assert r["source"] == "dialogue" and r["dialogue_topic"] == "tired"
        assert not app.actions.task
        assert ask("Я так устал, потом открой браузер")["status"] == "error"
        assert not app.actions.task
        assert ask("Не надо советовать")["status"] == "stopped"
        assert not app.actions.task
        for text, topic, move in [
            ("Я волнуюсь перед выступлением", "speech", "open"),
            ("А если я всё забуду?", "speech", "doubt"),
            ("Почему именно так?", "speech", "why"),
            ("Не могу придумать что нарисовать", "drawing", "open"),
            ("А можно что-то проще?", "drawing", "easier"),
            ("Предложи другой вариант", "drawing", "other"),
            ("Не могу заставить себя начать работу", "work", "open"),
            ("Давай без советов", "work", "listen"),
            ("Спасибо что выслушала", "work", "thanks"),
        ]:
            row = ask(text)
            assert row["route"] == "chat" and row["source"] == "dialogue"
            assert (row["dialogue_topic"], row["dialogue_move"]) == (topic, move)
            assert len(row["dialogue_tokens"]) == 5
            assert not app.actions.task
    finally:
        app.close()
