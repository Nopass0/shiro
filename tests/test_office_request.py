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


@pytest.mark.parametrize(
    "instruction",
    [
        "сверь объем и покажи осчет составь ответ если объем ниже семисот восьмидесяти",
        "проверь количество заказов покажи т чет составь справку",
        "с вельсуму и заказы сделай справку без черновика",
        "напиши письмо на английском пересчитай сумму",
        "сверь объем открой фотографию",
        "пересчитай заявки затем покажи расписание",
        "сравни выручку и заказы напиши приглашение",
    ],
)
def test_unknown_office_object_blocks_entire_request(instruction):
    from shira.office_unbound import QUESTION

    bridge = DeskLink(ROOT / "models", lambda _: None)
    request = {
        "cmd": "deskwork",
        "op": "office_plan",
        "seq": 1,
        "seed": SEED,
        "text": "учебная почта " + instruction,
    }
    rejected = bridge.request(request)
    # Явно неподдерживаемую фотографию отсеивает более ранний
    # фильтр. У обоих отказов одинаковая семантика для клиента.
    from shira.office_request import UNSUPPORTED

    expected = UNSUPPORTED if "фотографию" in instruction else QUESTION
    assert rejected == {"event": "deskwork", "seq": 1, "error": expected}
    assert bridge.work is None
    assert len(QUESTION) < 240
    allowed = bridge.request(
        request | {"text": "учебная почта проверь сумму", "seq": 2}
    )
    assert allowed["error"] is None and allowed["office_plan"]["fields"] == 4
    assert allowed["seq"] == 2 and bridge.work is None


@pytest.mark.parametrize(
    "command",
    [
        "Посчитай литры отчетнее открывай справку составь",
        "Сверь объем ответне создавай",
        "Сверь заявки суммуни показывай",
        "Заявки и выружку покажи сводку",
        "Сверь сумму и маршруты сделай записку",
        "Проверь заказы и страховку подготовь ответ",
        "Сравни объем создай черновик и весточку сверь эту сумму",
    ],
)
def test_missing_negation_or_last_item_never_creates_a_plan(weights, command):
    from shira.office_unbound import QUESTION

    with pytest.raises(Clarify) as answer:
        plan("Учебная почта " + command, SEED, weights)
    assert str(answer.value) == QUESTION


def test_missing_or_modified_completeness_weights(tmp_path):
    from shira.office_request import GUARD

    (tmp_path / MODEL).write_bytes((ROOT / "models" / MODEL).read_bytes())
    with pytest.raises(FileNotFoundError):
        load(tmp_path)
    original = (ROOT / "models" / GUARD).read_bytes()
    for data in [original[:-1], bytes(65537), original + b"bad"]:
        (tmp_path / GUARD).write_bytes(data)
        with pytest.raises(ValueError, match="веса"):
            load(tmp_path)


def test_guard_disallows_nonfinite_probability(weights):
    import numpy as np

    from shira.office_unbound import QUESTION

    corrupt = {
        **weights,
        "guard": {**weights["guard"], "offset": np.array([np.nan], np.float32)},
    }
    with pytest.raises(Clarify, match=QUESTION.split(".")[0]):
        plan("учебная почта свесь заявки", SEED, corrupt)


def test_guard_matches_training_export(weights):
    import json

    import numpy as np

    from shira.office_request import GUARD_HASH
    from shira.office_unbound import MINIMUM, classes, probability

    report = json.loads((ROOT / "reports/office-unbound-train.json").read_bytes())
    assert report["weights_sha256"] == GUARD_HASH
    assert report["validation"]["chosen"]["threshold"] == MINIMUM
    assert report["parameters"] == sum(m.size for m in weights["guard"].values())
    samples = json.loads((ROOT / "reports/office-unbound.json").read_bytes())
    count = 0
    for split in ("check", "blind"):
        for trial in samples[split]["details"]:
            score = trial["heard_decision"]["probability"]
            if score is not None:
                assert np.isclose(
                    probability(classes(trial["heard"]), weights["guard"]),
                    score,
                    atol=1e-5,
                    rtol=0,
                )
                count += 1
    assert count > 50


def test_whole_field_expansion_is_used_before_completeness_veto(weights):
    query = (
        "учебная почта праверь все показатели и покажи обзор создай справку и черновик"
    )
    result = plan(query, SEED, weights)
    assert result["fields"] == 7 and all(
        result[k] for k in ("inspect", "mail", "document")
    )


def test_clarification_fixture_must_require_a_question():
    from bench.office_request_stream import source
    from shira.office_unbound import QUESTION

    records = [source(i) for i in range(5)]
    assert len({f["sha256"] for f in records}) == 5
    assert records[-1]["expected"] is None
    assert records[-1]["question"] == QUESTION
    assert records[0]["expected"]["mail"] is True
    with pytest.raises(ValueError):
        source(5)


def test_audit_clarification_defends_against_false_success():
    from bench.office_request_stream import audit, source

    reference = source(4)
    events = [
        {"event": "voicing", "ms": 400, "id": 2},
        {"event": "partial", "ms": 858, "id": 2, "text": "учебная почта"},
        {"event": "heard", "ms": 4700, "id": 2, "text": reference["transcript"]},
    ]
    proof = {
        "sha256": reference["sha256"],
        "pcm_samples": round(reference["seconds"] * 16000),
        "block_size": 512,
        "prefix_blocks": 8,
        "suffix_blocks": 36,
        "startup_ms": 3200,
        "stream_start_ms": 3430,
        "p95_delivery_skew_ms": 0,
        "max_delivery_skew_ms": 3,
        "sent_ms": 5450,
        "partials": 1,
        "events": events,
        "sound_events": 0,
        "last_heard_ms": 4700,
        "proposal_ms": 4800,
        "goal_matches": True,
        "proposal": None,
        "no_device": True,
        "question": reference["question"],
    }
    out = audit(proof, 4)
    assert out["goal"] is None and out["text"] == reference["transcript"]
    for change in (
        {"proposal": source(0)["expected"]},
        {"question": None},
        {"no_device": False},
        {"goal_matches": False},
        {"sha256": "0" * 64},
    ):
        with pytest.raises(ValueError):
            audit(proof | change, 4)
