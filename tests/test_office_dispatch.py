"""Испытания без открытия окон. Ввод операторов и рабочие файлы не нужны."""

from __future__ import annotations

import itertools
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from bench.office_dispatch import papers
from bench.office_dispatch.command import Goal, Halt, parse
from bench.office_dispatch.narrate import Narrator
from bench.office_dispatch.native import Card, Reviewer, amount, read_card
from bench.office_dispatch.policy import BINS, Controller, Observation
from bench.office_dispatch.portal import Search, scroll
from bench.office_dispatch.replay import audio
from bench.office_dispatch.session import FRESH, SCENES, VOCAL, A, stamp
from bench.office_dispatch.transport import PrivateWindow
from bench.office_dispatch.vision import Cell, choose_number
from bench.office_dispatch.voice import SAMPLES, samples
from bench.office_dispatch.web import DATA, START, Queue
from bench.office_unseen.transport import FrameChanged


def test_model():
    provenance = json.loads(Path("reports/office_dispatch_train.json").read_bytes())
    assert provenance["sha256"] == papers.sha(
        Path("models/office_dispatch.npz").read_bytes()
    )
    policy = Controller()
    assert sum(v.size for v in policy.parts) == 1595
    for seen, completed, visible, at_end in itertools.product(
        range(3), [False, True], [False, True], [False, True]
    ):
        q = Observation(
            "queue", seen=seen, complete=completed, visible=visible, bottom=at_end
        )
        op, _ = policy.predict(q)
        if seen >= 2 or not seen and (at_end or completed):
            assert op == "stop"
        elif at_end or completed:
            assert op == ("open" if visible else "up")
        else:
            assert op == "scan"
    for d, x in zip((-41, 0, 370), ("less", "same", "more"), strict=True):
        for aligned in (True, False):
            q = Observation("card", difference=d, aligned=aligned)
            assert policy.predict(q)[0] == ("next" if aligned else x)
            for k in ("cancelled", "ambiguous", "conflict", "attempts"):
                stop = replace(q, **{k: 2 if k == "attempts" else True})
                assert policy.predict(stop)[0] == "stop"


def test_decimal_consensus_keeps_conflicting_numbers_blocked():
    def read(tokens, caption="80"):
        return choose_number([(x, 0.97) for x in tokens], (caption, 0.99))

    assert read(["20,31", "20,31", "20.31", "20.31"]) == ("20.31", 0.97, False)
    assert read(["20,31", "20,31", "20.32", "20.31"])[0] == ""
    assert read(["20,31", "20,31", "2031", "20.31"])[0] == ""
    assert read(["80", "80", "80", "8"]) == ("80", 0.97, True)
    assert read(["80", "80", "80", "8"], "88")[0] == ""
    assert read(["80", "80", "80", "81"])[0] == ""
    assert read(["1003", "1003", "1003", "1008"])[0] == ""
    assert choose_number(
        [("1003", s) for s in (0.90, 0.66, 0.88, 0.80)], ("1003", 0.999)
    )[2]
    assert choose_number(
        [("9", 0.99), ("96", 0.97), ("96", 0.99), ("96", 0.99)], ("96", 0.93)
    )[2]
    assert (
        choose_number(
            [("9", 0.99), ("96", 0.97), ("96", 0.99), ("96", 0.99)], ("96", 0.41)
        )[0]
        == ""
    )


def test_goals():
    for trial in (*SCENES, *FRESH):
        if trial.target is None:
            continue
        prompt = next((v for k, _, v in SAMPLES if k == trial.prompt), trial.prompt)
        assert parse(prompt) == trial.target
        if trial.prompt in VOCAL:
            assert 3 * 16000 < len(samples(trial.prompt)) < 5 * 16000
    assert parse("Сверь возвраты по заявке девяносто. Сделай только сводку.") == Goal(
        "возвраты", 90, False
    )


@pytest.mark.parametrize(
    "prompt",
    [
        "НЕ сверяй возвраты по заявке 42, сделай сводку и черновик",
        "Проверь возвраты по заявке четыре два. Сделай сводку и черновик.",
        "Проверь возвраты по заявке 42.1 Сделай сводку и черновик.",
        "Разбери поставки по заявке 81. Отправь письмо.",
        "Проверь возвраты по заявке 42. Сделай сводку и черновик. Удали оригинал!",
        "Проверь возвраты по заявке 42. Сделай сводку и черновик. www.example.org",
        "Проверь возвраты по заявке 42 и 43. Сделай сводку и черновик.",
        "Проверь возвраты по заявке 42. Не делай сводку и черновик.",
        "Проверь возвраты по заявке 42. Сводку и черновик?",
        "Проверь возвраты по заявке 42. Отправь сводку и черновик.",
        "Проверь возвраты по заявке 42.\x00 Сделай сводку и черновик.",
        "Проверь возвраты по заявке 4-2. Сделай сводку и черновик.",
    ],
)
def test_ambiguous_requests(prompt):
    with pytest.raises(Halt, match="request"):
        parse(prompt)


def cell(text, x, y):
    return Cell(text, 0.999, (x - 49, y - 16, 98, 32))


def line(number, y, *, kind="Возвраты", order="42", status="Принято"):
    return [
        cell(t, 100 + i * 155, y)
        for i, t in enumerate((kind, str(number), status, order))
    ]


def test_retry_and_doubt():
    actor = Search(Controller(), A)
    first = line(1001, 90) + line(1002, 152, kind="Поставки")
    assert actor.choose(first)[0] == "scan"
    bottom = (
        line(1002, 90, kind="Поставки")
        + line(1003, 152, status="Архив")
        + [cell("Конец", 200, 260), cell("1003", 370, 260)]
    )
    assert actor.choose(bottom)[0] == "up"
    assert actor.choose(first)[0] == "open"
    wrong = line(1003, 120, status="Архив") + [
        cell("Назад", 300, 420),
        cell("Скачать", 480, 420),
    ]
    assert actor.choose(wrong)[0] == "back"
    assert actor.choose(first)[0] == "scan"
    with pytest.raises(Halt, match="list_changed"):
        actor.choose(line(1002, 90, kind="Возвраты"))


def test_no_incomplete_queue():
    actor = Search(Controller(), A)
    partial = (
        line(1001, 90)
        + line(1003, 152, kind="Поставки")
        + [cell("Конец", 220, 240), cell("1003", 370, 240)]
    )
    with pytest.raises(Halt, match="missing_line"):
        actor.choose(partial)
    with pytest.raises(Halt, match="ambiguous"):
        Search(Controller(), A).choose(line(1001, 90) + line(1002, 152))


def test_page_does_not_send_and_blocks_foreign_route():
    queue = Queue(9613, A, b"x", "normal")
    page = queue.respond(START)
    assert b"http" not in page and b"<script" not in page
    with pytest.raises(ValueError):
        queue.respond(DATA)
    assert not queue.sent and queue.bad == 1


def test_wheel_verifies_frame():
    class Page:
        size = 1200, 720
        ticket = ("invalid", 1)
        epoch = 1

        def screen(self):
            return b"other"

        def call(self, *unused):
            pytest.fail("Прокрутка после смены экрана")

    with pytest.raises(FrameChanged):
        scroll(Page(), 1)


def test_outside():
    w = PrivateWindow(None)
    with pytest.raises(Halt, match="outside"):
        w.move("drag", [(20, 20), (920, 105)])
    with pytest.raises(Halt, match="move"):
        w.move("key", [(20, 20)])


def example():
    fields = [
        cell("По книге", 430, 80),
        cell("100,00", 150, 80),
        cell("По заявке", 130, 165),
        cell("99.99", 380, 165),
        cell("4739", 690, 290),
    ]
    return fields + [cell(t, 180 + j * 230, 402) for j, t in enumerate(BINS.values())]


def test_change_after_drag():
    agent = Reviewer(Controller(), {4739: (10000, 9999)})
    initial = read_card(example())
    assert isinstance(initial, Card)
    assert agent.decide(initial)[0] == "less"
    misplaced = example()
    misplaced[4] = cell("4739", 410, 514)
    misplaced.append(cell("Далее", 550, 608))
    action, _, points, _, event = agent.decide(read_card(misplaced))
    assert (action, event, points) == ("less", "repair", ((410, 514), (180, 402)))
    misplaced[4] = cell("4739", 180, 514)
    assert agent.decide(read_card(misplaced))[0] == "next"
    assert agent.decide(None)[0] == "finish"


def test_stop_before_retry():
    card = read_card(example())
    agent = Reviewer(Controller(), {4739: (10000, 9999)})
    assert agent.decide(card)[0] == "less"
    assert agent.decide(card)[4] == "lost"
    with pytest.raises(Halt, match="retries"):
        agent.decide(card)
    for f, params in ((replace(card, declared=10000), {}), (card, {"cancelled": True})):
        observer = Reviewer(Controller(), {4739: (10000, 9999)})
        with pytest.raises(Halt, match="mismatch|cancelled"):
            observer.decide(f, **params)
        assert observer.pending is None
    with pytest.raises(Halt, match="early_finish"):
        Reviewer(Controller(), {4739: (10000, 9999)}).decide(None)


def test_fail_closed_when_policy_is_wrong():
    class Unsafe:
        def predict(self, _observation):
            return "more", 0.99999

    with pytest.raises(Halt, match="unsafe_target"):
        Reviewer(Unsafe(), {4739: (10000, 9999)}).decide(read_card(example()))


def test_duplicate_column_or_fuzzy_digit():
    cells = example()
    cells[-1] = replace(cells[-1], text=cells[-2].text)
    with pytest.raises(Halt, match="columns"):
        read_card(cells)
    for text in ("1.0", "0.11", "10.001", "10,3x", "1,200.00", "-1.20"):
        with pytest.raises(Halt):
            amount(text)
    cells = example()
    cells[1] = replace(cells[1], score=0.40)
    with pytest.raises(Halt, match="weak"):
        read_card(cells)


@pytest.mark.parametrize("draft", [False, True])
def test_publish_and_audit(tmp_path, draft):
    goal = replace(A, mail=draft)
    books, data = papers.sample(91781, goal, 8)
    payload = papers.fetch(books, goal)
    table = papers.read_input(books, payload, goal)
    assert table == {n: (a, b) for n, a, b in data}
    choices = {
        n: ("less" if q < p else "same" if q == p else "more") for n, p, q in data
    }
    assert set(choices.values()) == set(BINS)
    source = tmp_path / "fixture"
    hashes = papers.new_sources(source, books)
    for damage in ("cancelled", "wrong_destination", "source_changed"):
        assigned = dict(choices)
        if damage == "wrong_destination":
            k = next(iter(assigned))
            assigned[k] = "same" if choices[k] != "same" else "more"
        if damage == "source_changed":
            (source / papers.MAIL).write_bytes(b"changed")
        with pytest.raises(Halt, match=damage):
            papers.save(
                tmp_path,
                goal,
                table,
                assigned,
                source,
                hashes,
                cancel=lambda case=damage: case == "cancelled",
            )
        assert list(tmp_path.iterdir()) == [source]
        (source / papers.MAIL).write_bytes(books[papers.MAIL])
    with pytest.raises(Halt, match="altered_download"):
        papers.read_input(books, payload + b"\n", goal)
    result = papers.save(tmp_path, goal, table, choices, source, hashes)
    folder = tmp_path / papers.RESULT
    assert papers.audit(folder, goal, table) == result
    with pytest.raises(Halt, match="occupied"):
        papers.save(tmp_path, goal, table, choices, source, hashes)
    if draft:
        path = folder / papers.DRAFT
        path.write_bytes(b"To: someone@example.invalid\r\n" + path.read_bytes())
        with pytest.raises(Halt, match="route"):
            papers.audit(folder, goal, table)
    else:
        assert not (folder / papers.DRAFT).exists()
        rows = papers.read_book((folder / papers.SHEET).read_bytes())
        rows["Сверка"][1][4] = "Изменено"
        (folder / papers.SHEET).write_bytes(papers.workbook(rows))
        with pytest.raises(Halt, match="wrong_value"):
            papers.audit(folder, goal, table)


def test_generated_voice_after_event(tmp_path):
    class Speaker:
        def stream(self, text, **opts):
            assert opts["mode"] == "focused" and not opts["cancel"]()
            assert text.startswith("Не туда")
            yield np.ones(1900, np.int16)
            yield np.zeros(740, np.int16)

    trace = {}
    clock = stamp()
    with Narrator(tmp_path, clock, trace, speaker=Speaker()) as tell:
        assert trace["feedback"] == []
        tell("repair")
    trace["elapsed_ms"] = clock()
    audio(tmp_path, trace)
    assert trace["feedback"][0]["device"] is False
    assert trace["feedback"][0]["source"] == "cl15-live"
