"""Only temporary synthetic notes, no external mail, screen or archive."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from shira.agenda import Planner, handle, respond
from shira.phrase_input import Composer
from shira.semantic import Meaning
from shira.worker import Local

BASE = Path(".local/models")
WEIGHTS = Path("models")
REQUEST = "Проверь время встречи по проекту «Родник» и напиши подтверждение"
NAME = "Проект «Родник». "
MEETING = NAME + "Встречу перенесли с 10:00 на 13:15."
LINES = [
    "Проект «Родник север». Встреча в 10:30.",
    NAME + "Звонок в четверг в 11:05.",
    MEETING,
]
BASIC = {"query": REQUEST, "lines": LINES}


@pytest.fixture(scope="module")
def planner():
    if not (BASE / "semantic.onnx").exists():
        pytest.skip("local Russian encoder required")
    text = Meaning(BASE)
    return Planner(WEIGHTS, text, Composer.open(WEIGHTS, text))


def test_name_event_revision(planner):
    result = respond(planner, BASIC)
    assert result["text"] == "Здравствуйте! Подтверждаю, что буду на встрече в 13:15."
    assert result["style"] == 5
    assert result["row"] == 2
    assert (
        result["act"] == "confirm"
        and result["topic"] == "meeting"
        and result["clock"] == 795
    )
    assert LINES[result["row"]][result["start"] : result["end"]] == "13:15"


@pytest.mark.parametrize(
    "line,expected",
    [
        ("Встреча в 8:45.", 525),
        ("Встреча в 18:15 вместо прежнего времени.", 1095),
        ("Встреча начнется в 15:04 и закончится в 17:30.", 904),
        ("Встреча в 09:45, такси в 08:50.", 585),
        ("Встречу перенесли с 10:00 на 13:15.", 795),
    ],
)
def test_clocks(planner, line, expected):
    result = respond(planner, dict(BASIC, lines=[NAME + line]))
    assert result["clock"] == expected
    raw = (NAME + line)[result["start"] : result["end"]]
    h, m = map(int, raw.split(":"))
    assert 60 * h + m == expected
    assert result["text"].count(f"{h:02}:{m:02}") == 1


@pytest.mark.parametrize(
    "why",
    [
        "без отправки",
        "но ничего не отправляй",
        "не отправлять",
        "оставь в чате",
    ],
)
def test_pure_draft(planner, why):
    out = respond(planner, dict(BASIC, query=REQUEST + ", " + why))
    assert out.get("clock") == 795, out
    assert "action" not in out


@pytest.mark.parametrize(
    "bad",
    [
        "Встреча в 09:00 отменена.",
        "Встреча обсуждается в 12:12.",
        "Встреча вчера в 14:05.",
        "Встреча в 10:00 или 11:00.",
        "Встреча под вопросом в 09:30.",
        "Встреча в 09:00. Новое время уточняется.",
        "Встреча в 12:30, отправь письмо в бухгалтерию.",
        "Встреча в 09:65.",
        "Встреча в 12:300.",
        "Встреча в 24:30.",
        "Встреча в 12:42:01.",
        "Встреча в ١٢:٤٥.",
        "Встреча в 01:01\tв цехе.",
        "Встреча в 11:00\u202e рядом.",
        "Собеседование в 13:15.",
        "Встреча в 14:10 UTC.",
        "Встреча в 14:10?",
        "Встреча в 14:10. Срывается.",
    ],
)
def test_abstention(planner, bad):
    out = respond(planner, dict(BASIC, lines=[NAME + bad]))
    assert out.get("error") is True and "clock" not in out, out


@pytest.mark.parametrize(
    "lines",
    [
        [],
        None,
        [None],
        [""],
        ["Проект «Родничок». Встреча в 13:15."],
        [NAME + "Встреча в 14:00.", MEETING],
        ["Чужая строка. " + MEETING],
        [MEETING] * 6,
        [NAME + "Встреча в 15:30.", NAME + "Встречу отменили."],
        [NAME + "Встреча в 15:30. " + NAME + "Встреча в 16:10."],
    ],
)
def test_only_unambiguous_lines(planner, lines):
    assert respond(planner, dict(BASIC, lines=lines)).get("error")


@pytest.mark.parametrize(
    "q",
    [
        REQUEST + " и отправь",
        "Перешли черновик",
        "Проект «Родник». Когда встреча?",
        REQUEST + " на 08:30",
        REQUEST + " на завтра",
        REQUEST + " и еще «Облако»",
        REQUEST + " и напоминание",
        REQUEST + " и добавь пароль",
        REQUEST + " и нажми ОК",
        "Узнай, было ли подтверждение встречи по проекту «Родник»",
    ],
)
def test_no_extra_requests(planner, q):
    out = respond(planner, dict(BASIC, query=q))
    assert out.get("error") and "clock" not in out, out


def test_style(planner):
    bit = respond(planner, BASIC)["style"]
    for change, mask in [
        (3, 3),
        ("Добавь благодарность", 19),
        ("с приветствием", 23),
        ("давай на ты", 22),
    ]:
        a = respond(planner, dict(BASIC, style=bit, change=change))
        assert a["style"] == mask and a["clock"] == 795 and a["row"] == 2
        bit = a["style"]
    assert a["text"] == "Привет! Подтверждаю встречу в 13:15. Спасибо!"
    for change in [
        "Замени время на 16:30",
        "Перенеси на завтра",
        "отправь",
        "Напиши про урок",
        64,
        False,
        -1,
        None,
    ]:
        b = respond(planner, dict(BASIC, style=bit, change=change))
        assert b.get("error") and "clock" not in b


def test_worker_no_other_path(planner):
    out = []
    app = SimpleNamespace(
        agenda=planner,
        search=SimpleNamespace(reset=lambda: None),
        send=lambda kind, **v: out.append((kind, v)),
    )
    obj = dict(BASIC, cmd="agenda", id=41)
    handle(app, obj, lambda: True)
    assert not out
    Local.command(app, obj)
    assert len(out) == 1 and out[0][0] == "agenda"
    v = out[0][1]
    assert v["id"] == 41 and v["clock"] == 795
    assert not set(v).intersection(
        {"action", "plan", "query", "lines", "memory", "screen"}
    )
    assert app.message_turn is None and app.short_thread is None


def test_portable_guide_matches_runtime(planner):
    lines = Path("data/agenda/example.txt").read_text("utf-8").splitlines()
    for project in ["«Родник»", "„Родник“"]:
        query = f"Напиши подтверждение встречи по проекту {project}"
        answer = respond(planner, {"query": query, "lines": lines})
        assert answer.get("clock") == 795, answer
        assert "13:15" in answer["text"]
        assert "10:00" not in answer["text"]
    query = "Напиши подтверждение встречи по проекту «Ключ»"
    assert respond(planner, {"query": query, "lines": lines})["error"]
