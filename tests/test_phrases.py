import time
from pathlib import Path
from dataclasses import replace
import numpy as np
import pytest
from shira.phrase_input import (
    Composer,
    Message,
    Ambiguous,
    ACTS,
    SUBJECTS,
    edit,
    times,
    surface,
    plain,
    can_start,
)
from shira.phrasing import LENGTH, WEIGHTS, Writer
from bench.phrase_pairs import frames, split
from bench.phrase_sessions import evaluate

ROOT = Path("models")
LATE = Message(ACTS.index("late"), 0, delay=15)
MEETING = Message(ACTS.index("moved"), SUBJECTS.index("meeting"), day=8, clock=915)


@pytest.fixture(scope="module")
def writer():
    with np.load(ROOT / WEIGHTS, allow_pickle=False) as w:
        return Writer(w)


@pytest.mark.parametrize(
    "m,expected",
    [
        (LATE, "Здравствуйте! Я задержусь на 15 минут."),
        (
            replace(LATE, hello=False, sorry=True, formal=False, brief=True, delay=21),
            "Прости. Опоздаю на 21 минуту.",
        ),
        (
            replace(MEETING, day=5, clock=1, topic=SUBJECTS.index("session")),
            "Здравствуйте! Сообщаю, что консультация перенесена на вторник в 00:01.",
        ),
        (
            Message(
                ACTS.index("propose"),
                SUBJECTS.index("call"),
                day=5,
                clock=60,
                brief=True,
                hello=False,
            ),
            "Созвонимся во вторник в 01:00?",
        ),
        (
            Message(ACTS.index("ready"), SUBJECTS.index("budget"), hello=False),
            "Смета готова.",
        ),
    ],
)
def test_output_on_one_and_three_passes(writer, m, expected):
    for steps in (1, 2, 3):
        words, score = writer.decode(m, steps)
        assert score > 0.9 and len(words) == LENGTH
        assert surface(m, words) == expected


def test_anchor_protection(writer):
    x, _ = writer.decode(MEETING)
    assert surface(MEETING, tuple(w for w in x if w != "$time")) is None
    assert surface(MEETING, ("$time",) + x[:-1]) is None
    assert (
        surface(MEETING, tuple("$received" if w == "$moved" else w for w in x)) is None
    )
    bad = replace(MEETING, clock=1440)
    with pytest.raises(ValueError):
        writer.decode(bad)
    assert not replace(LATE, delay=181).valid()
    assert not replace(MEETING, delay=5).valid()
    assert not replace(MEETING, topic=SUBJECTS.index("budget")).valid()
    assert not replace(MEETING, day=11).valid()


def test_schema_cannot_load_numeric_poison():
    with np.load(ROOT / WEIGHTS, allow_pickle=False) as w:
        d = dict(w)
    d["head"][0, 0] = np.inf
    with pytest.raises(ValueError):
        Writer(d)
    d["head"][0, 0] = 1
    d["vocab"][3] = "<action>"
    with pytest.raises(ValueError):
        Writer(d)


def test_group_split():
    cases = list(frames())
    bins = split(cases, True)
    seen = {p.vector(True) for p, b in zip(cases, bins) if not b}
    assert len(cases) == 19264 and (bins == 2).sum() == 2742
    assert not seen.intersection(p.vector(True) for p, b in zip(cases, bins) if b == 2)


@pytest.mark.parametrize(
    "q,n",
    [
        ("к шести вечера", 1080),
        ("в половине первого дня", 750),
        ("час пятнадцать дня", 795),
        ("без четверти восемь вечера", 1185),
        ("на полтретьего дня", 870),
        ("с полудня", 720),
        ("в семь тридцать утра", 450),
        ("в четверть пятого вечера", 975),
        ("в семь ноль пять", 425),
        ("в полночь", 0),
        ("без четверти двенадцать утра", 705),
        ("без четверти двенадцать ночи", 1425),
        ("с 23:59", 1439),
    ],
)
def test_time(q, n):
    assert times(plain(q), MEETING, MEETING.act)["clock"] == n


@pytest.mark.parametrize(
    "q",
    [
        "в 26:10",
        "в 12:78",
        "пятница или суббота",
        "в два или в три",
        "во вторник и в среду",
        "на завтра и послезавтра",
        "в 17:01:03",
        "в двадцать часов вечера",
        "не в субботу а в понедельник",
        "возможно во вторник или в среду",
        "в 11.15.2025",
    ],
)
def test_date_conflict(q):
    with pytest.raises(Ambiguous):
        times(plain(q), MEETING, MEETING.act)


@pytest.mark.parametrize(
    "q",
    [
        "привет",
        "сегодня хорошая погода",
        "Покажи сообщение",
        "Напомни про встречу",
        "Скажи Люде, я опоздаю",
        "Отправь сообщение, я опоздаю",
        "Открой заметки",
        "Набери слово «договор»",
        "Создай черновик «Проверка»",
        "Открой почту и напиши про встречу",
        "Как написать программу для встречи",
        "почему мы опаздываем",
        "Напиши «Секрет» в блокноте",
        "Как мне ответить на звонок в телефоне?",
    ],
)
def test_no_command_interception(q):
    s = plain(q)
    assert not can_start(s)
    assert edit(s, MEETING) is None


def test_bad_correction_preserves_plan():
    y = edit(plain("не на 35, а на 5 минут"), LATE)
    assert y.problem and y.plan == LATE
    assert edit(plain("не пятнадцать а двадцать"), LATE) == replace(LATE, delay=20)


def test_raw_slot_bounds():
    assert times("на полчаса", None, LATE.act)["delay"] == 30
    assert times("через час", None, LATE.act)["delay"] == 60
    with pytest.raises(Ambiguous):
        times("на 181 минуту", None, LATE.act)


@pytest.fixture(scope="module")
def encoder():
    from shira.semantic import Meaning

    if not Path(".local/models/semantic.onnx").is_file():
        pytest.skip("requires the shared encoder")
    return Meaning(Path(".local/models"))


def test_original_episodes(encoder):
    model = Composer.open(ROOT, encoder)
    assert model is not None
    result = evaluate(model, False)
    assert (
        result["chains"] == 20
        and result["block_correct"] == 10
        and result["other_correct"] == 30
    )


def test_drafts_cannot_reach_the_desktop(encoder, tmp_path):
    from shira.worker import Local

    out = []
    app = Local(
        Path(".local/models"), ROOT, tmp_path / "missing.gguf", tmp_path, out.append
    )
    try:
        for i, q in enumerate(
            [
                "Помоги ответить коллеге, я опоздаю на 15 минут",
                "Не пятнадцать, а десять",
                "Добавь извинение",
            ],
            1,
        ):
            app.command(dict(cmd="ask", text=q, id=i, personal=True))
            r = out[-1]
            assert r["event"] == "answer" and r["route"] == "wording" and r["is_draft"]
            assert "action" not in r and "plan" not in r and not r.get("can_correct")
            assert not app.history and app.actions.task is None and app.message_turn
        assert "10 минут" in r["text"]
        app.command(
            {
                "cmd": "ambient",
                "sound": {"source": "mic", "label": "room", "confidence": 0.01},
                "id": 4,
            }
        )
        assert app.message_turn and app.message_turn[1].delay == 10
        app.message_turn = (time.monotonic() - 121, app.message_turn[1])
        app.tick()
        assert app.message_turn is None
        app.command(
            dict(
                cmd="ask",
                text="Составь сообщение, что задержусь на 10 минут",
                id=5,
                personal=True,
            )
        )
        assert app.message_turn
        app.command(dict(cmd="clear", id=6))
        assert app.message_turn is None
        app.command(
            dict(
                cmd="ask",
                text="Составь сообщение, что задержусь на 10 минут",
                id=7,
                personal=True,
                demo=True,
            )
        )
        assert not app.message_turn and not out[-1].get("is_draft")
    finally:
        app.close()


def test_edit_must_apply_words_and_amount_together():
    q = plain(
        "Я застрял в пробке, чуть дольше, сделай лучше на тридцать пять и добавь извинение"
    )
    assert edit(q, LATE) == replace(LATE, delay=35, sorry=True)
    q = plain("Сделай в одну строчку покороче")
    assert edit(q, MEETING) == replace(MEETING, brief=True, hello=False)
    q = plain("В одну строку и в половине первого дня")
    assert edit(q, MEETING) == replace(MEETING, brief=True, hello=False, clock=750)


def test_part_of_day_and_delay_change():
    q = plain("Я ошибся на час, там пятнадцать сорок пять")
    assert edit(q, MEETING) == replace(MEETING, clock=945)
    q = plain("В пятницу не могу, давай на четверг")
    assert edit(q, MEETING) == replace(MEETING, day=7)


@pytest.mark.parametrize(
    "request_text",
    [
        "С приветствием, мы с ней на восемь",
        "Время давай завтрак в одиннадцать утра",
        "Измени на обед, лучше в пятнадцать",
        "Вместо среды лучше где-то после ужина",
    ],
)
def test_no_new_time_from_ambiguous_speech(request_text):
    s = plain(request_text)
    answer = edit(s, MEETING, learned=True)
    assert answer is None or (answer.problem and answer.plan == MEETING)


def test_active_gate(encoder):
    from shira.phrase_gate import Gate

    model = Composer.open(ROOT, encoder)
    assert model.gate is not None
    with np.load(ROOT / "phrase_gate.npz") as z:
        w = dict(z)
    q = plain("Подскажи, как мне ответить, что задержусь на десять минут?")
    label, score = model.gate.predict(q)
    assert isinstance(label, int) and 0 <= score <= 1
    assert model.gate.predict("")[0] == 0
    for patch in [
        dict(mode=np.array("missing")),
        dict(inp=w["inp"][:-1]),
        dict(center=np.full((2, 312), np.nan)),
    ]:
        with pytest.raises(ValueError):
            Gate({**w, **patch}, encoder)


def test_independent_written_sets_as_regression(encoder):
    model = Composer.open(ROOT, encoder)
    for name, n in [("outside", 20), ("oral", 14), ("last", 16)]:
        result = evaluate(model, False, path=Path(f"data/phrase_{name}.tsv"))
        assert result["chains"] == n and not result["errors"]
