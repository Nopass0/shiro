"""Boundaries and visual checks for a local, one-request office session."""

from types import SimpleNamespace

import numpy as np
import pytest

from bench.brief_cases import ordinary, public
from shira.brief import SHIFT_ENDS, Brief
from shira.shift import FINISH, Shift, initial, plan, report_rows
from shira.sight import Mark

DATE = "12 марта 10:45"
IMAGE = np.zeros((350, 720, 3), np.uint8)


def mark(x, y, text, width=74):
    return Mark(
        x,
        y,
        x + width,
        y + 16,
        text,
        0.98,
        (x + width // 2, y + 8),
        False,
        False,
        (0.0, 0.0, 0.0),
        "",
    )


class StaticView:
    """Record scans to detect unwanted reads after a stop."""

    def __init__(self):
        self.index = SimpleNamespace(clear=lambda: None, read_count=0)
        self.next = []
        self.calls = 0
        self.point = (250, 48)

    def scan(self, png):
        self.calls += 1
        self.nodes = self.next
        return IMAGE

    def choose(self, goal):
        return self.point


@pytest.fixture(scope="module")
def brief():
    return Brief()


@pytest.fixture()
def shift(brief):
    return Shift(sight=StaticView(), crosscheck=False, brief=brief)


def test_sandbox_suffix_does_not_change_what_was_requested(brief):
    total = 0
    for case in public():
        assert plan(brief, case["text"] + FINISH) == (case["values"], 46)
        total += 1
    assert total == 128
    cases = list(ordinary(1))
    assert {case["end"] for case in cases} == SHIFT_ENDS
    for case in cases:
        assert plan(brief, case["text"]) == (case["values"], case["end"])
        if case["end"] != 46:
            with pytest.raises(ValueError):
                plan(brief, case["text"] + FINISH)
    with pytest.raises(ValueError):
        initial(cases[0]["text"])
    assert initial(cases[-1]["text"] + FINISH) == cases[-1]["values"]


def test_stop_at_every_supported_boundary_before_scanning_again(shift):
    for case in ordinary(1):
        end = case["end"]
        assert shift(b"", case["text"])["action"] == "click"
        assert shift.end == end
        if end == 1:
            assert shift.vars == {}
        else:
            shift.stage = end - 1
            if end == 8:
                shift.vars["stamp"] = DATE
            assert shift(b"")["action"] == "click"
        assert shift.stage == end
        calls = shift.sight.calls
        for _ in range(2):
            assert shift(b"") == {"action": "stop"}
        assert shift.sight.calls == calls


def test_no_partial_permission_and_no_implicit_continuation(shift):
    assert shift(b"") == {"action": "stop"}
    missing = "Покажи последний согласованный реестр. Проект Роса."
    assert shift(b"", missing) == {"action": "stop"}
    assert shift(b"", clarification="Склад Север") == {"action": "stop"}
    assert shift.sight.calls == 0
    assert shift(b"", missing, clarification="Склад Север")["action"] == "click"
    assert shift.vars == {"sender": "Склад Север", "project": "Роса"}
    assert shift.end == 8
    assert shift(b"", "")["action"] == "stop"
    assert shift.sight.calls == 1 and not shift.vars and not shift.end


@pytest.mark.parametrize("end", [True, 0, -7, 11, 46.0, "46", 47])
def test_invalid_boundary_stops_without_a_click(shift, end):
    shift.brief = SimpleNamespace(shift=lambda *a, **kw: ({}, end))
    assert shift(b"", "тест")["action"] == "stop"
    assert shift.sight.calls == 0


def inbox(sender):
    return [
        mark(0, 40, "База учёта"),
        mark(90, 40, "МВ", 20),
        mark(120, 40, sender),
        mark(230, 40, "Скат сменный реестр", 140),
        mark(390, 40, "Согласовано", 92),
        mark(540, 40, DATE, 110),
    ]


def test_inbox_sidebar_does_not_qualify_another_sender_and_stop_after_scroll(shift):
    shift.vars = {"sender": "База учёта", "project": "Скат"}
    shift.stage, shift.end = 6, 8
    shift.sight.next = inbox("Порт Восток")
    assert shift(b"")["action"] == "scroll"
    assert shift.stage == 6 and "stamp" not in shift.vars
    shift.sight.next = inbox("База учёта")
    assert shift(b"") == {"action": "click", "x": 250, "y": 48}
    assert shift.stage == 8 and shift.vars["stamp"] == DATE
    scans = shift.sight.calls
    assert shift(b"")["action"] == "stop" and shift.sight.calls == scans


@pytest.mark.parametrize("point", [(10, 48), (230, 80), (680, 48)])
def test_ranker_cannot_click_the_sidebar_or_an_unrelated_row(shift, point):
    shift.vars = {"sender": "База учёта", "project": "Скат"}
    shift.stage, shift.end = 6, 8
    shift.sight.point = point
    shift.sight.next = inbox("База учёта")
    assert shift(b"")["action"] == "stop"
    assert shift.stage == 7 and "outside" in shift.reason


def copies(y=40, stamp=DATE):
    return [mark(20, y, "Скат"), mark(220, y, "База учёта"), mark(480, y, stamp, 110)]


def test_archive_requires_adjacent_project_sender_and_same_release(shift):
    shift.vars = {"sender": "База учёта", "project": "Скат", "stamp": DATE}
    shift.stage, shift.end = 13, 20
    for changed in [[mark(120, 40, "Ива")], [mark(310, 40, "Восток")]]:
        shift.sight.next = copies() + changed
        assert shift(b"")["action"] == "scroll" and shift.stage == 13
    shift.sight.next = copies(stamp="12 марта 10:46")
    assert shift(b"")["action"] == "scroll"
    shift.sight.next = copies(stamp="12 марта 1045")
    assert shift(b"")["action"] == "click" and shift.stage == 15


def test_ambiguous_copies_or_stalled_list_stop(shift):
    shift.vars = {"sender": "База учёта", "project": "Скат", "stamp": DATE}
    shift.stage, shift.end = 13, 20
    shift.sight.next = copies() + copies(90)
    assert shift(b"")["action"] == "stop" and "ambiguous" in shift.reason
    shift.reset()
    shift.vars = {"sender": "База учёта", "project": "Скат"}
    shift.stage, shift.end = 6, 8
    assert [shift(b"")["action"] for _ in range(3)] == ["scroll", "scroll", "stop"]
    assert shift.stage == 6


def summary(amount="4000"):
    return [
        mark(18, 10, "Сводная таблица", 145),
        mark(420, 50, "Сумма ₽", 80),
        mark(19, 94, "Плес"),
        mark(280, 94, "2017"),
        mark(443, 94, "2400", 57),
        mark(19, 134, "Луг"),
        mark(280, 134, "3100"),
        mark(444, 134, "1600", 56),
        mark(19, 174, "Итого"),
        mark(280, 174, "5117"),
        mark(445, 174, amount, 55),
    ]


def test_extracts_only_last_column_and_restores_leader_once(shift):
    calls = []

    def restore(net, gray, box, text):
        assert gray.ndim == 2
        calls.append((box, text))
        return "плёс"

    shift.dots = SimpleNamespace(restore=restore)
    shift.reader = SimpleNamespace(
        net=None, read=lambda gray, boxes: [("1600", 1.0), ("4000", 1.0)]
    )
    shift.vars = {"project": "Скат"}
    shift.nodes = summary()[:-3]
    assert shift.collect(IMAGE)["action"] == "scroll"
    assert shift.vars["leader"] == "Плёс"
    shift.nodes = summary()[:2] + summary()[5:]
    assert shift.collect(IMAGE) is None
    assert calls == [((19, 94, 93, 110), "Плес")]
    assert shift.vars["amount"] == "4000" and "4000" in shift.vars["answer"]


def test_recheck_must_reconcile_as_one_read_of_the_whole_column(shift):
    rows = report_rows(summary("9000"))
    assert [n.text for _, n in rows] == ["2400", "1600", "9000"]
    assert shift.total(IMAGE, rows) is None

    def retry(values, conf=1):
        def read(gray, boxes):
            assert gray.ndim == 2 and len(boxes) == 3
            return [(v, conf) for v in values]

        shift.reader = SimpleNamespace(read=read)
        return shift.total(IMAGE, rows)

    assert retry(["2400", "1600", "4000"]) == "4000"
    assert retry(["2400", "1600", "4000"], 0.5) is None
    assert retry(["7400", "2600", "9000"]) is None
    assert retry(["грн", "1600", "4000"]) is None
    assert retry(["2400", "1600"]) is None
    shift.repeats = 1
    assert retry(["2400", "1600", "4000"]) is None
    shift.reader = None
    shift.nodes = summary("9000")
    assert shift.collect(IMAGE)["action"] == "stop" and "amount" not in shift.vars


def test_short_request_stops_after_opening_only_the_assignment_in_chromium():
    import os

    if os.getenv("OFFICE_WEB_BROWSER") != "1":
        pytest.skip("optional isolated Chromium test")
    from bench.office_web.loop import run_agent

    local = Shift()
    short = next(row["text"] for row in ordinary(1) if row["end"] == 1)

    def just_open(png, request):
        return local(png, short if request is not None else None)

    result = run_agent(just_open, seed=173, max_steps=4)
    assert result["reason"] == "stop" and result["steps"] == 1
    assert result["actions"] == {"click": 1} and not result["issues"]
    assert not result["ok"] and not result["download_verified"]
    assert local.end == local.stage == 1


@pytest.mark.parametrize(
    "stamp",
    [
        "31 апреля 17:45",
        "0 марта 13:42",
        "30 февраля 10:35",
        "15 августа 25:13",
        "24 мая 08:65",
        "24 мая 14:70",
        "10 янв 06:12",
    ],
)
def test_invalid_calendar_or_clock_value_cannot_be_a_release(stamp):
    from shira.shift import release

    assert release(stamp) is None
    assert release("29 февраля, 23:59") == (29, "февраля", 23, 59)
    assert release("9мая 0103") == (9, "мая", 1, 3)


def test_date_correction_requires_agreement_on_original_pixels_without_target_text():
    from shira.shift import reread

    def fixed(text, conf=0.99):
        def read(gray, boxes):
            assert gray.ndim == 2 and len(boxes) == 1
            return [(text, conf)]

        return SimpleNamespace(read=read)

    indexed = mark(30, 60, "82 марта 1045")
    clean = fixed("12 марта 1045")
    corrected = reread(IMAGE, fixed(DATE), [indexed], 6, primary=clean)
    assert [m.text for m in corrected] == [DATE]
    assert not reread(IMAGE, fixed(DATE), [indexed], 6, primary=fixed("12 марта 1046"))
    assert not reread(IMAGE, fixed(DATE), [indexed], 6, primary=fixed(DATE, 0.60))
    valid = mark(30, 60, DATE)
    alternative = fixed("13 марта 10:45")
    assert reread(IMAGE, alternative, [valid], 13, primary=clean) == [valid]
    assert not reread(IMAGE, alternative, [valid], 13, primary=fixed("14 марта 1045"))


def test_only_separator_slots_can_contain_spurious_ocr_symbols():
    from shira.shift import confirms, release

    stamp = release(DATE)
    for text in ("12мартаь 10c45", "12 марта 10 45", "12 марта 10045", DATE):
        assert confirms(text, stamp)
    for text in ("12 марта 1054", "12 мая 10:45", "12 миарта 1045", "22 марта 1045"):
        assert not confirms(text, stamp)


def test_same_day_and_time_in_another_month_are_different_releases(shift):
    shift.vars = {"sender": "База учёта", "project": "Скат", "stamp": DATE}
    shift.stage, shift.end = 13, 20
    shift.sight.next = copies(stamp="12 мая 10:45")
    assert shift(b"")["action"] == "scroll" and shift.stage == 13
