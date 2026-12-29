import base64
import hashlib
import queue
from pathlib import Path

import pytest

from bench.office_web import records
from integrations.office.note import compose
from shira.desk_link import DeskLink
from shira.deskwork.office import read_document
from shira.office_request import MODEL, PROJECTS, SENDERS, Clarify, load, plan, source

ROOT = Path(__file__).resolve().parents[1]
SEED = 576983278
SPOKEN = (
    "учебная почта найди проект линия по бригадам сверь заказы и сумму "
    "открой сводку подготовь записку и черновик если сумма больше ста тысяч"
)
COMMAND = (
    "Учебная почта. Найди проект Линия по бригадам. Сверь заказы и сумму, "
    "открой сводку. Подготовь записку и черновик, если сумма больше 100 000."
)


@pytest.fixture(scope="module")
def weights():
    return load(ROOT / "models")


def test_formulas_agree_with_letter_generator(monkeypatch):
    assert (PROJECTS, SENDERS) == (records.PROJECTS, records.SENDERS)
    monkeypatch.setattr(records, "message", lambda *_: None)
    for seed in (0, 123, SEED, 419956091, 2**31 - 1):
        case = records.create_case(seed, None)
        project, sender, group = source(seed)
        assert (PROJECTS[project], SENDERS[sender]) == (case.project, case.sender)
        assert ("zone", "team")[group] == case.group


def test_transcript_no_punctuation(weights):
    typed = plan(COMMAND, SEED, weights)
    spoken = plan(SPOKEN, SEED, weights)
    for goal in (typed, spoken):
        assert 0.92 <= goal.pop("score") <= 1.0
        assert goal == {
            "seed": SEED,
            "project": 7,
            "sender": 2,
            "group": 1,
            "fields": 5,
            "inspect": True,
            "mail": True,
            "document": True,
            "condition": {"field": 4, "relation": "gt", "value": 100_000},
        }


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "Сумму и объём не надо, проверь заказы, без черновика и записки",
            (1, False, False, False),
        ),
        (
            "Сверь сумму и заказы. Не забудь отчёт и черновик ответа",
            (5, True, True, False),
        ),
        (
            "Разбери учебное письмо по проекту Парус, сверь объём и заказы по бригадам. Подготовь записку без черновика.",
            (3, False, False, True),
        ),
        (
            "Сверь сумму, не создавай черновик и не сохраняй записку.",
            (4, False, False, False),
        ),
        (
            "Покажи сводку, сверь все три показателя, подготовь черновик и записку",
            (7, True, True, True),
        ),
        ("Сверь сумму и не пиши ответ", (4, False, False, False)),
        (
            "Сверь объём и сумму, подготовь черновик, ничего не отправляй",
            (6, False, True, False),
        ),
    ],
)
def test_fields(weights, query, expected):
    result = plan(query, SEED, weights)
    assert (
        tuple(result[k] for k in ("fields", "inspect", "mail", "document")) == expected
    )


@pytest.mark.parametrize(
    ("clause", "field", "op", "n"),
    [
        ("сумма не больше 29 000 ₽", 4, "le", 29000),
        ("сумма ниже двухсот пятидесяти трех тысяч рублей", 4, "lt", 253000),
        ("сумма >= 1 300 002", 4, "ge", 1300002),
        ("объем равен восьмидесяти", 2, "eq", 80),
        ("заказов ровно ноль", 1, "eq", 0),
        ("количество заказов выше ста двадцати трех", 1, "gt", 123),
        ("число заказов не меньше 22", 1, "ge", 22),
    ],
)
def test_rule(weights, clause, field, op, n):
    task = "Сверь все три показателя, подготовь черновик, если " + clause
    assert plan(task, SEED, weights)["condition"] == {
        "field": field,
        "relation": op,
        "value": n,
    }


@pytest.mark.parametrize(
    "bad",
    [
        "Проверь мои реальные счета, сверь суммы",
        "Проверь сумму по проекту Гладиолус",
        "Проверь сумму по проекту Парус и Сирень",
        "Сверь сумму, перешли сообщение",
        "Сверь сумму, подготовь черновик и отправь его",
        "Сверь сумму за вчера и сегодня",
        "Сверь сумму, не сохраняй таблицу",
        "Извлеки сумму, запиши в C:\\файл",
        "Определи сумму, не учитывай сумму",
        "Сверь сумму в долларах",
        "Сверь сумму и сделай черновик, если сумма больше 1.42",
        "Сверь сумму и сделай черновик, если сумма больше 9 000 штук",
        "Сверь сумму и сделай черновик, если заказов больше 1",
        "Сверь сумму и сделай черновик, если сумма больше 1 или объём меньше 3",
        "Сверь сумму и сделай черновик, если сумма больше 1 тыс., иначе открой сводку",
        "Сверь сумму и сделай черновик если сумма больше сто 2",
        "Сверь сумму и сделай черновик если сумма больше три пять",
        "Сверь сумму и сделай черновик если сумма больше сто тысяч двадцать",
        "Сверь сумму и сделай черновик если сумма больше -110",
        "Сверь сумму и сделай черновик если сумма больше 10 00",
        "Сверь сумму\u202e",
        "Сверь сумму" * 100,
        "Подготовь черновик",
        "Сверь сумму, если просят",
    ],
)
def test_refusals(weights, bad):
    with pytest.raises(Clarify):
        plan(bad, SEED, weights)


def test_no_seed_override(weights):
    for seed in (True, -1, 2**31, "0"):
        with pytest.raises(Clarify):
            plan(COMMAND, seed, weights)


def test_bad_weights_not_used(tmp_path):
    (tmp_path / MODEL).write_bytes(bytes(120))
    with pytest.raises(ValueError, match="веса"):
        load(tmp_path)


def test_bridge_is_inert():
    queue_ = queue.SimpleQueue()
    bridge = DeskLink(ROOT / "models", queue_.put)
    msg = {
        "cmd": "deskwork",
        "op": "office_plan",
        "seq": 1,
        "text": COMMAND,
        "seed": SEED,
    }
    bridge.submit(msg)
    answer = queue_.get(timeout=3)
    assert answer["office_plan"]["fields"] == 5
    assert answer["seq"] == 1 and "text" not in answer
    assert bridge.work is None and bridge.policy is None
    assert "error" in bridge.request(
        msg | {"cmd": "open"}
    ) and "office_plan" not in bridge.request(msg | {"file": "x"})
    assert bridge.request(msg, cancel=lambda: True)["error"]
    assert bridge.request(msg | {"text": "Сверь сумму и отправь письмо"})["error"]
    bridge.work = True
    assert bridge.request(msg)["error"]
    bridge.work = None
    bridge.close()


ROWS = [["Вектор", "12", "85", "4900"], ["Ритм", "14", "54", "250"]]


@pytest.mark.parametrize("mask", range(1, 8))
def test_note_selected_fields_only(mask):
    packet = {"group": 1, "project": 7, "fields": mask, "rows": ROWS}
    data = compose(packet)
    raw = base64.b64decode(data["body"], validate=True)
    paragraphs, tables = read_document(raw)
    assert hashlib.sha256(raw).hexdigest() == data["sha256"]
    assert data["totals"] == [26, 139, 5150]
    assert paragraphs[0] == "Сверка по проекту «Линия»"
    assert len(tables) == 1 and len(tables[0]) == 4
    assert tables[0][-1] == [
        "Всего",
        *(n for j, n in enumerate(["26", "139", "5 150"]) if mask & (1 << j)),
    ]
    assert ("4 900" in str(tables)) == bool(mask & 4)
    assert ("85" in str(tables)) == bool(mask & 2)


@pytest.mark.parametrize(
    "change",
    [
        {"rows": ROWS[::-1]},
        {"rows": ROWS * 2},
        {"rows": []},
        {"rows": [["Ритм", "1", "04", "99"]]},
        {"rows": [["Ритм", "1", "2", "=2"]]},
        {"rows": [["Адрес", "1", "2", "99"]]},
        {"fields": False},
        {"fields": 0},
        {"fields": 8},
        {"group": 0},
        {"project": 8},
        {"file": "notes.docx"},
    ],
)
def test_bad_note_inputs(change):
    with pytest.raises(ValueError):
        compose({"group": 1, "project": 7, "fields": 5, "rows": ROWS} | change)


@pytest.mark.parametrize(
    ("phrase", "fields", "mail", "document", "inspect"),
    [
        ("сверь объем и сумму составь справку бес черновика", 6, False, True, False),
        ("пересчитай число заявок непиши ответ", 1, False, False, False),
        ("проверь сумму и несоздавай записку", 4, False, False, False),
        (
            "проверь число заказов неподготовленный ответ не нужен",
            1,
            False,
            False,
            False,
        ),
        ("сверь все показатели черновик ненужен", 7, False, False, False),
        ("сверь выручку неоткрывай сводку", 4, False, False, False),
    ],
)
def test_voice_negations(phrase, fields, mail, document, inspect, weights):
    result = plan("учебная почта " + phrase, SEED, weights)
    assert (
        result["fields"],
        result["mail"],
        result["document"],
        result["inspect"],
    ) == (fields, mail, document, inspect)


def test_whole_and_split_transcripts_agree(weights):
    import json

    records = json.loads((ROOT / "reports/office-request-turns-dev.json").read_bytes())
    pairs = json.loads((ROOT / "reports/office-request-audio.json").read_bytes())
    for sample, reference in zip(records["samples"], pairs["samples"], strict=True):
        pieces = [part["text"] for part in sample["events"] if part["event"] == "heard"]
        assert sample["sha256"] == reference["sha256"]
        current = plan(" ".join(pieces), 419956091, weights)
        current.pop("score")
        assert current == reference["expected"]


@pytest.mark.parametrize(
    "followup", ["отправь письмо", "вышли", "перешли его", "разошли клиентам"]
)
def test_second_turn_cannot_authorize_a_send(followup, weights):
    with pytest.raises(Clarify):
        plan("учебная почта проверь заказы " + followup, SEED, weights)


@pytest.mark.parametrize(
    ("phrase", "fields", "view", "mail", "note"),
    [
        ("Проверь объём и сумму. Никаких черновиков", 6, False, False, False),
        ("Сверь выручку. Ответ и записку уберите", 4, False, False, False),
        ("Сверь сумму. Никаких отчётов, черновиков и записок", 4, False, False, False),
        ("Нужны заказы. Объём и сумму пропусти", 1, False, False, False),
        ("Нужны заказы объём и сумму пропусти", 1, False, False, False),
        ("Никаких справок и черновиков проверь объём", 2, False, False, False),
        (
            "Проверь сумму и покажи отчёт. Справку сделай, ответ не нужен",
            4,
            True,
            False,
            True,
        ),
        ("Сверь сумму. Черновик сделай", 4, False, True, False),
        ("Покажи сводку. Исключи итоговую сумму. Сверь заказы", 1, True, False, False),
    ],
)
def test_explicit_scope(weights, phrase, fields, view, mail, note):
    result = plan("Учебная почта. " + phrase, SEED, weights)
    assert tuple(result[k] for k in ("fields", "inspect", "mail", "document")) == (
        fields,
        view,
        mail,
        note,
    )


@pytest.mark.parametrize(
    "instruction",
    [
        "Сверь объём. Сделай ответ. Никаких черновиков",
        "Проверь сумму. Никакой сводки не показывай",
        "Проверь сумму. Никаких черновиков и справку сделай",
        "Проверь сумму. Никаких черновиков и отчетов не надо",
        "Сверь сумму. Сумму исключи",
        "Сверь сумму. Заказы и объём не пропусти",
        "Проверь сумму. Ответ убери. Сделай черновик",
        "Проверь сумму. Не исключи ответ",
        "Сверь сумму. Никаких файлов",
        "Сверь сумму. Никаких черновиков и ответов",
        "Сверь заказы. Объём и сумму уберите. Отправь письмо",
    ],
)
def test_ambiguous_explicit_scope(weights, instruction):
    with pytest.raises(Clarify):
        plan(instruction, SEED, weights)
