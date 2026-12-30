"""Офлайн-проверки сквозного лабораторного маршрута без устройств и сетевых запросов."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from bench.office_unseen.actor import Actor, Item
from bench.office_unseen.fixtures import BREAKS, PROJECTS, SENDERS, Kiosk
from bench.office_unseen.native import Gate, labels, wants
from bench.office_unseen.products import (
    MAIL,
    put,
    request,
    verify_products,
    write_outputs,
)
from bench.office_unseen.readings import vote
from bench.office_unseen.tasks import SPEECH, TYPED
from bench.office_unseen.transport import ORIGIN, Closed, Desk, FrameChanged, digest
from integrations.office.counts import Item as Field
from integrations.office.envelope import attachment
from integrations.office.review import Step


def propose(actor, label):
    return actor.pick([Item(label, 0.998, 110, 260)])


def test_no_fixed_stage_order_or_repeated_action():
    a = SPEECH[0]
    p, s, g = a.names
    for first in ((PROJECTS[p], SENDERS[s]), (SENDERS[s], PROJECTS[p])):
        actor = Actor(None, a.goal())
        assert propose(actor, "Скачать").reason == "early"
        for text in [*first, BREAKS[g], "Вложения", "Согласовано", "Получить"]:
            press = propose(actor, text)
            assert press.kind != "stop" and not press.retry
            actor.accepted(press)
        assert propose(actor, "Выгрузить").reason == "closed"


def test_retry_once_after_a_new_observation():
    actor = Actor(None, SPEECH[0].goal())
    first = propose(actor, "Вложения")
    actor.accepted(first)
    again = actor.pick([Item("Вложения", 0.99, 702, 230)])
    assert again.retry and again.x != first.x
    actor.accepted(again)
    assert propose(actor, "Вложения").reason == "stalled"
    actor.accepted(propose(actor, "Согласовано"))
    assert propose(actor, "Вложения").reason == "replay"


@pytest.mark.parametrize(
    "items, reason",
    [
        (["Вложения", "вложения"], "ambiguous"),
        (["Вложения", "Впожения"], "ambiguous"),
        (["Вложения", "Вложния"], "ambiguous"),
        (["Согласовано", "Вложения"], "ambiguous"),
        (["Не согласовано"], "missing"),
        (["История", "Отозвано"], "missing"),
        (["Вложения", ""], "unreadable"),
    ],
)
def test_no_guessing(items, reason):
    actor = Actor(None, SPEECH[0].goal())
    reply = actor.pick([Item(v, 0.99, i, i) for i, v in enumerate(items)])
    assert (reply.kind, reply.reason) == ("stop", reason)
    assert actor.pick([Item("Вложения", 0.84, 1, 1)]).reason == "uncertain"


def test_guard_requires_exact_digits_checks_state_and_point():
    value = Field("Заказы", 6, True, False, 90, 50, 0.99)
    request = Step("click", 90, 50, "Заказы")
    gate = Gate({"Заказы": 6}, 1)
    assert gate.decide(request, [value]) == "click"
    moved = replace(value, x=70, y=370)
    assert gate.decide(replace(request, x=70, y=370), [moved]) == "retry"
    assert (
        gate.decide(Step("done", checked=1), [replace(moved, checked=True)]) == "done"
    )
    assert gate.decide(request, [value]) == "closed"
    for wrong, error in [
        (replace(value, x=80), "address"),
        (replace(value, number=60), "mismatch"),
        (replace(value, checked=True), "unexpected"),
        (replace(value, confidence=0.6), "mismatch"),
        (replace(value, label="Заказ"), "unreadable"),
    ]:
        gate = Gate({"Заказы": 6}, 1)
        assert gate.decide(request, [wrong]) == error
        assert gate.decide(request, [value]) == "closed"


def test_optical_vote_without_names_or_digits():
    for old, new in [("зап ас", "запас"), ("сунна", "сумма"), ("возераты", "возвраты")]:
        first = (old, 0.996)
        second = (new, 0.97)
        assert vote(first, [second] * 5 + [first] * 2) == second
        assert vote(first, [second] * 4 + [first] * 3) == first
        assert vote(first, [(new, 0.72)] * 7) == first
    for old, new in [("15", "16"), ("Сумма 8", "Сумма 3"), ("Заказ", "Доход")]:
        first = (old, 0.99)
        assert vote(first, [(new, 0.99)] * 7) == first


def test_fresh_frame_required_for_every_press():
    desk = Desk.__new__(Desk)
    desk.size = (1024, 768)
    desk.steps = desk.epoch = 0
    frames = iter((b"before", b"changed"))
    desk.screen = lambda: next(frames)
    desk.observe()
    with pytest.raises(FrameChanged):
        desk.click(17, 372)
    assert desk.steps == 0
    with pytest.raises(Closed):
        desk.click(17, 372)


@pytest.mark.parametrize(
    "url, method, kind",
    [
        (ORIGIN + "/e191", "GET", "Image"),
        (ORIGIN + "/post", "POST", "Document"),
        (ORIGIN + ".invalid/post", "GET", "Document"),
        ("https://outside.invalid/", "GET", "Document"),
    ],
)
def test_no_external_browser_navigation(url, method, kind):
    sent = []
    desk = Desk.__new__(Desk)
    desk.session = "mock"
    desk.pipe = SimpleNamespace(send=lambda *args: sent.append(args[0]))
    with pytest.raises(Closed):
        desk.serve(
            {
                "requestId": 1,
                "resourceType": kind,
                "request": {"method": method, "url": url},
            }
        )
    assert sent == ["Fetch.failRequest"]


def generated(root, case):
    kiosk = Kiosk(root, 8130, *case.names, case.total, case.fault)
    raw = attachment(kiosk.source.read_bytes())[1]
    put(root, "Вложение.csv", raw)
    columns = labels(request(raw))
    idx = sorted(columns[k]["index"] for k in wants(case.mask))
    return raw, idx


@pytest.mark.parametrize("case", [*SPEECH, *TYPED])
def test_table_condition_and_files_independent_of_observed_clicks(tmp_path, case):
    raw, idx = generated(tmp_path, case)
    previewed = []
    info = write_outputs(
        tmp_path, case.goal(), idx, raw, lambda d, r: previewed.append(r)
    )
    assert previewed == ([info["rows"]] if case.show else [])
    verify_products(tmp_path, case, raw, info)
    if case.condition == (4, "gt", 100000):
        assert info["drafted"] == (case.total > 100000)
    if info["drafted"]:
        target = tmp_path / "Результат" / MAIL
        target.write_bytes(b"To: outside.invalid\r\n" + target.read_bytes())
        # Даже при совпадении обновлённой контрольной суммы проверяется
        # отсутствие адресата в самом MIME.
        info["files"][MAIL] = digest(target.read_bytes())
        with pytest.raises(Closed, match="Небезопасный черновик"):
            verify_products(tmp_path, case, raw, info)


def test_changed_input_before_saving_even_after_preview(tmp_path):
    case = SPEECH[0]
    raw, idx = generated(tmp_path, case)

    def edit(_doc, _rows):
        (tmp_path / "Вложение.csv").write_bytes(raw + b" ")

    with pytest.raises(Closed):
        write_outputs(tmp_path, case.goal(), idx, raw, edit)
    assert not (tmp_path / "Результат").exists()
