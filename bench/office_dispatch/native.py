"""Решения по пикселям окна. Запись о результате доступна только после всех действий."""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2

from bench.office_unseen.actor import key

from .command import Halt, check
from .policy import BINS, Observation
from .vision import Cell, groups

TERMS = {
    key(x): x for x in (*BINS.values(), "По книге", "По заявке", "Далее", "Готово")
}
COLUMNS = {x: i for i, x in enumerate(BINS)}


@dataclass(frozen=True)
class Card:
    number: int
    source: Cell
    book: int
    declared: int
    prices: tuple[Cell, Cell]
    bins: dict[str, Cell]
    choice: str | None
    advance: Cell | None

    def anchors(self):
        return tuple(
            (item.center[0], item.box[1] + item.box[3] + 6) for item in self.prices
        )


def amount(text):
    """Целые копейки. В этом окне всегда показаны две десятичные цифры."""
    check(re.fullmatch(r"[1-9][0-9]{0,4}[.,][0-9]{2}", text), "amount")
    return int(text[:-3]) * 100 + int(text[-2:])


def read_card(cells):
    check(cells and min(c.score for c in cells) >= 0.88, "weak")
    if len(cells) == 1 and TERMS.get(key(cells[0].text)) == "Готово":
        return None
    source = advance = None
    bins = {}
    values = {}
    for row in groups(cells):
        text = [TERMS.get(key(c.text), c.text) for c in row]
        if len(row) == 1 and re.fullmatch("[1-9][0-9]{3}", text[0]):
            check(source is None, "id_repeat")
            source = row[0]
        elif text == ["Далее"]:
            check(advance is None, "two_next")
            advance = row[0]
        elif len(row) == 3:
            check(not bins and set(text) == set(BINS.values()), "columns")
            bins = {k: row[text.index(v)] for k, v in BINS.items()}
        elif len(row) == 2:
            fields = [i for i, t in enumerate(text) if t in ("По заявке", "По книге")]
            check(len(fields) == 1 and text[fields[0]] not in values, "fields")
            values[text[fields[0]]] = row[1 - fields[0]]
        else:
            raise Halt("unknown_control")
    check(len(values) == 2 and source is not None and len(bins) == 3, "incomplete")
    placed = source.center[1] > max(cell.center[1] for cell in bins.values())
    choice = None
    if placed:
        near = [
            k
            for k, b in bins.items()
            if abs(b.center[0] - source.center[0]) < b.box[2] * 0.26
        ]
        check(len(near) == 1 and advance is not None, "direction")
        choice = near[0]
    else:
        check(
            advance is None
            and source.center[1] < min(c.center[1] for c in bins.values()),
            "placement",
        )
    book, declared = values["По книге"], values["По заявке"]
    return Card(
        int(source.text),
        source,
        amount(book.text),
        amount(declared.text),
        (book, declared),
        bins,
        choice,
        advance,
    )


class Reviewer:
    """После перемещения сверяет номер, обе суммы и видимую колонку заново."""

    def __init__(self, policy, table):
        self.policy = policy
        self.table = table
        self.done = {}
        self.pending = None
        self.attempts = 0

    def decide(self, card, *, cancelled=False):
        if card is None:
            check(
                self.pending is None and self.done.keys() == self.table.keys(),
                "early_finish",
            )
            q = Observation("review", verified=True, cancelled=cancelled)
        else:
            check(
                card.number in self.table and card.number not in self.done, "unknown_id"
            )
            check(
                card.number == self.pending
                if self.pending is not None
                else card.choice is None,
                "unexpected_change",
            )
            change = card.declared - card.book
            truth = "same" if change == 0 else "less" if change < 0 else "more"
            aligned = truth == card.choice
            q = Observation(
                "card",
                difference=change,
                aligned=aligned,
                attempts=0 if aligned else self.attempts,
                conflict=(card.book, card.declared) != self.table[card.number],
                cancelled=cancelled,
            )
        action, confidence = self.policy.predict(q)
        if q.cancelled or q.conflict or q.attempts >= 2:
            check(action == "stop", "unsafe_model")
            raise Halt(
                "cancelled" if q.cancelled else "mismatch" if q.conflict else "retries"
            )
        if action == "finish":
            check(card is None and q.verified, "unverified")
            return action, confidence, (), q, None
        check(card is not None, "no_exit")
        if action == "next":
            check(q.aligned and self.pending == card.number and card.advance, "next")
            self.done[card.number] = card.choice
            self.pending = None
            self.attempts = 0
            return action, confidence, (card.advance.center,), q, None
        check(action == truth and not q.aligned, "unsafe_target")
        event = (
            None
            if self.pending is None
            else "lost"
            if card.choice is None
            else "repair"
        )
        self.pending = card.number
        self.attempts += 1
        return (
            action,
            confidence,
            (card.source.center, card.bins[action].center),
            q,
            event,
        )


def snapshot(out, log, image, clock, role="observe"):
    filename = f"win-{len(log):03}.png"
    record = {"frame": filename, "ms": clock(), "role": role}
    raw = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 4])[1].tobytes()
    record["sha256"] = hashlib.sha256(raw).hexdigest()
    (Path(out) / filename).write_bytes(raw)
    log.append(record)
    return record


def sort_window(
    out, window, vision, policy, table, trace, clock, announce, *, cancel=lambda: False
):
    log = trace["native"] = []
    reviewer = Reviewer(policy, table)
    image = window.frame()
    mark = None
    for _ in range(4 * len(table) + 2):
        rec = snapshot(out, log, image, clock)
        t0 = time.perf_counter_ns()
        cells = vision.scan(image, TERMS, native=True)
        rec.update(
            vision_ms=round((time.perf_counter_ns() - t0) / 1e6, 2),
            cells=[asdict(c) for c in cells],
        )
        card = read_card(cells)
        if card is not None:
            rec.update(
                number=card.number,
                expected=card.book,
                actual=card.declared,
                placed=card.choice,
            )
            if mark is None:
                check(
                    card.number in table
                    and card.number not in reviewer.done
                    and card.choice is None
                    and reviewer.pending is None,
                    "new_card",
                )
                check(not cancel(), "cancelled")
                mark = card
                rec.update(action="mark", points=card.anchors())
                _, image = window.move("mark", card.anchors())
                continue
            check(
                card.number == mark.number
                and (card.book, card.declared) == (mark.book, mark.declared),
                "changed",
            )
        try:
            action, score, points, state, event = reviewer.decide(
                card, cancelled=cancel()
            )
        except Halt as exc:
            rec.update(action="stop", reason=str(exc))
            if str(exc) == "mismatch":
                announce("stop")
            raise
        rec.update(
            action=action,
            score=round(score, 5),
            points=points,
            state=asdict(state),
            policy_us=policy.microseconds,
        )
        if event is not None:
            rec["correction"] = event
            announce(event)
        if action == "finish":
            receipt = window.done()
            check(
                len(receipt) == len(table)
                and dict(receipt) == {n: COLUMNS[k] for n, k in reviewer.done.items()},
                "audit",
            )
            trace["receipt"] = receipt
            return reviewer.done
        if action == "next":
            mark = None
        check(not cancel(), "cancelled")
        during, image = window.move("click" if action == "next" else "drag", points)
        if during is not None:
            snapshot(out, log, during, clock, "drag")
    raise Halt("loop")
