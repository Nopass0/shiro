"""Закрытая вкладка. Поворот колеса и щелчок требуют нового снимка окна."""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import cv2

from bench.office_unseen.actor import key
from bench.office_unseen.transport import FrameChanged, digest, window

from .command import DEPARTMENTS, Halt, check
from .policy import Observation
from .vision import groups, unpack
from .web import STATES

TERMS = {key(x): x for x in (*DEPARTMENTS, *STATES, "Назад", "Скачать", "Конец")}


def interpret(cells):
    rows = []
    tail = None
    controls = {}
    for row in groups(cells):
        text = [TERMS.get(key(item.text), item.text) for item in row]
        if len(row) == 2 and {"Назад", "Скачать"} == set(text):
            controls = dict(zip(text, row, strict=True))
            continue
        if len(row) == 2 and "Конец" in text:
            id = getid(text)
            check(id is not None and tail is None, "footer")
            tail = id
            continue
        if len(row) < 4:
            continue
        check(len(row) == 4 and min(x.score for x in row) >= 0.83, "shape")
        n = [int(t) for t in text if len(t) == 2 and t.isdecimal()]
        kinds = [x for x in text if x in DEPARTMENTS]
        states = [x for x in text if x in STATES]
        line = getid(text)
        check(
            line is not None and len(n) == len(kinds) == len(states) == 1, "unreadable"
        )
        rows.append((line, n[0], kinds[0], states[0], row[text.index(states[0])]))
    return rows, tail, controls


def getid(text):
    lines = [
        int(t) for t in text if len(t) == 4 and t.isdecimal() and t.startswith("10")
    ]
    return lines[0] if len(lines) == 1 else None


def scroll(desk, direction):
    # Величина поворота выражена через высоту кадра. Нужна общая видимая
    # строка для сопоставления номеров до и после прокрутки.
    token, desk.ticket = desk.ticket, None
    check(direction in (1, -1) and token is not None, "wheel")
    if token != (digest(desk.screen()), desk.epoch):
        raise FrameChanged("Кадр изменился перед прокруткой")
    width, height = desk.size
    desk.call(
        "Input.dispatchMouseEvent",
        {
            "type": "mouseWheel",
            "x": width // 2,
            "y": height // 2,
            "deltaY": direction * round(height * 0.58),
            "deltaX": 0,
            "modifiers": 0,
        },
    )
    stop = time.monotonic() + 6
    last = token[0]
    changed = False
    stable = 0
    while time.monotonic() < stop:
        time.sleep(0.026)
        raw = desk.screen()
        now = digest(raw)
        if last != now:
            changed = True
            stable = 0
        elif changed:
            stable += 1
            if stable >= 2:
                desk.ticket = (now, desk.epoch)
                return raw
        last = now
    raise Halt("no_movement")


class Search:
    def __init__(self, policy, goal):
        self.policy = policy
        self.goal = goal
        self.seen = {}
        self.last = None
        self.end = None
        self.returned = False
        self.opened = None

    def choose(self, items):
        rows, tail, controls = interpret(items)
        check(bool(rows), "empty")
        visible = {e[0]: e for e in rows}
        check(len(visible) == len(rows), "duplicate")
        statuses = {(order, kind, status) for _, order, kind, status, _ in rows}
        if controls:
            check(
                len(rows) == 1
                and self.opened
                and min(item.score for item in controls.values()) >= 0.90,
                "detail",
            )
            good = rows[0][0] == self.opened and rows[0][1:4] == self.seen[self.opened]
            q = Observation("detail", correct=good, conflict=not good and self.returned)
        else:
            if self.last is not None:
                check(visible.keys() & self.last, "gap")
            self.last = set(visible)
            for k, row in visible.items():
                check(self.seen.setdefault(k, row[1:4]) == row[1:4], "list_changed")
            if tail is not None:
                check(set(self.seen) == set(range(1001, tail + 1)), "missing_line")
                self.end = tail
            target = (self.goal.order, self.goal.kind, "Принято")
            selected = [line for line, values in self.seen.items() if values == target]
            q = Observation(
                "queue",
                bottom=tail is not None,
                complete=self.end is not None,
                seen=len(selected),
                visible=target in statuses,
            )
        action, p = self.policy.predict(q)
        if action == "open":
            check(self.end and len(selected) == 1 and selected[0] in visible, "open")
            self.opened = selected[0]
            pt = visible[self.opened][4].center
        elif action == "scan":
            check(self.end is None and q.seen < 2, "scan")
            pt = None
        elif action == "up":
            check(self.end and q.seen == 1 and not q.visible, "up")
            pt = None
        elif action == "back":
            check(controls and not q.correct and not self.returned, "redirect")
            pt = controls["Назад"].center
            self.returned = True
            self.last = self.opened = self.end = None
            self.seen = {}
        elif action == "fetch":
            check(controls and q.correct and self.opened is not None, "download")
            pt = controls["Скачать"].center
        else:
            raise Halt("ambiguous" if q.seen >= 2 else "missing")
        return action, p, pt, asdict(q)


def navigate(
    out,
    queue,
    vision,
    policy,
    goal,
    trace,
    visible=False,
    *,
    clock=lambda: 0,
    cancel=lambda: False,
):
    log = trace["web"] = []
    search = Search(policy, goal)
    with window(queue.respond, queue.size, visible) as desk:
        trace["browser"] = desk.version
        cached = None
        for i in range(52):
            check(not cancel(), "cancelled")
            t0 = time.perf_counter_ns()
            raw = cached if cached is not None else desk.observe()
            cached = None
            now = time.perf_counter_ns()
            frame = unpack(raw)
            record = {
                "frame": f"edge-{i:02}.png",
                "ms": clock(),
                "capture_ms": round((now - t0) / 1e6, 2),
            }
            png = cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 4])[
                1
            ].tobytes()
            record["sha256"] = digest(png)
            (Path(out) / record["frame"]).write_bytes(png)
            log.append(record)
            t0 = time.perf_counter_ns()
            cells = vision.scan(frame, TERMS)
            record.update(
                vision_ms=round((time.perf_counter_ns() - t0) / 1e6, 2),
                cells=[asdict(item) for item in cells],
            )
            try:
                action, confidence, point, state = search.choose(cells)
            except Halt as exc:
                record.update(action="stop", reason=str(exc))
                raise
            record.update(
                action=action,
                confidence=round(confidence, 5),
                point=point,
                state=state,
                policy_us=policy.microseconds,
            )
            check(not cancel(), "cancelled")
            if action in ("scan", "up"):
                cached = scroll(desk, 1 if action == "scan" else -1)
            else:
                desk.click(*point)
                if action == "fetch":
                    return desk.downloaded()
    raise Halt("long_queue")
