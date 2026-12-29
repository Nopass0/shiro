"""An offline screenshot-only office exercise. No browser imports or I/O.

Only the local exercise calls this policy. The procedure is induced from
demonstrations. Search, branches, variable extraction and consistency checks
are explicit and bounded. Point predictions come from the trained Sight head.
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

from .brief import SHIFT_ENDS, Brief
from .dots import Dots
from .sight import DAYS, Sight, plain, ratio

FINISH = (
    " Сохрани черновик с коротким ответом на русском языке. "
    "Скачай «Черновик.eml», нажми «Проверить итог» и заверши смену."
)

_STAMP = re.compile(r"(\d{1,2})\s*([а-яё]+)[\s,]+(\d\d)[:\s]?(\d\d)", re.IGNORECASE)
_MONTHS = dict(
    zip(
        [
            "января",
            "февраля",
            "марта",
            "апреля",
            "мая",
            "июня",
            "июля",
            "августа",
            "сентября",
            "октября",
            "ноября",
            "декабря",
        ],
        (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31),
        strict=True,
    )
)


def release(text):
    """A complete calendar day and wall time, independent of punctuation."""
    m = _STAMP.fullmatch(text)
    if not m:
        return None
    day, month, hour, minute = int(m[1]), m[2].casefold(), int(m[3]), int(m[4])
    if 1 <= day <= _MONTHS.get(month, 0) and hour < 24 and minute < 60:
        return day, month, hour, minute
    return None


def confirms(text, stamp):
    """Check every letter and digit. OCR can mistake punctuation for a glyph.

    The primary CTC alphabet has no comma or colon. An extra character may
    occur exactly at either separator, never within a day, month or time.
    """
    if stamp is None:
        return False
    day, month, hour, minute = stamp
    return (
        re.fullmatch(
            rf"0?{day}\s*{month}[а-яёa-z]?[\s,]+{hour:02}[:\sа-яёa-z0-9]?{minute:02}",
            text,
            re.IGNORECASE,
        )
        is not None
    )


def plan(brief, request, *, clarification=""):
    """Only the exact sandbox suffix can be removed, never arbitrary clauses."""
    if not isinstance(request, str) or not request.strip():
        raise ValueError("Поручение должно быть текстом.")
    source = request.removesuffix(FINISH)
    values, end = brief.shift(source, clarification=clarification)
    if (
        type(end) is not int
        or end not in SHIFT_ENDS
        or (source != request and end != 46)
    ):
        raise ValueError("Уточни, где завершить смену.")
    return dict(values), end


def initial(request, *, clarification="", root=Path("models")):
    """Backward-compatible entry for complete local shifts only."""
    values, end = plan(Brief(root), request, clarification=clarification)
    if end != 46:
        raise ValueError("Запрошена только часть смены.")
    return values


def center(mark):
    return mark.point[1]


def same_line(a, b):
    return abs(center(a) - center(b)) < max(8, 0.60 * max(a.b - a.y, b.b - b.y))


def adjacent(first, second, nodes):
    """Check one visible text span between successive columns.

    A sidebar can share a baseline with a message row. Reject a claimed
    neighbour when a separate word sits between it and the other column.
    Short badges and overlapping OCR variants do not define a third column.
    """
    if first.r >= second.x or not same_line(first, second):
        return False
    return not any(
        not n.below
        and n.x >= first.r - 2
        and n.r <= second.x + 2
        and first.r < n.point[0] < second.x
        and same_line(first, n)
        and same_line(second, n)
        and sum(c.isalpha() for c in n.text) >= 3
        for n in nodes
    )


def nearest(text, mark):
    target = plain(text)
    read = plain(mark.text)
    return max(ratio(target, read), 0.95 if target in read else 0.0)


def key_cells(nodes, stage):
    """Only revisit text which could affect a choice of document or a figure."""
    if stage in (6, 13):
        return [
            n
            for n in nodes
            if not n.below
            and (
                DAYS.search(n.text)
                or sum(c.isdigit() for c in n.text) >= 4
                or (stage == 6 and "реестр" in n.text)
                or (stage == 13 and 2 <= len(n.text) <= 12 and n.text.isalpha())
            )
        ]
    if stage == 27:
        rows = report_rows(nodes)
        return [rows[0][0]] if rows else []
    return []


def reread(image, reader, nodes, stage, *, primary=None):
    """Fresh CTC pass on a bounded number of critical patches.

    Index may preprocess pixels to remove a keyboard shortcut underline.
    If its date differs, require both readers to agree on the raw pixels.
    No requested date or release number is passed to this function.
    """
    import cv2

    cells = key_cells(nodes, stage)[:40]
    if not cells:
        return nodes
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    guesses = reader.read(gray, [(n.x, n.y, n.r, n.b) for n in cells])
    corrections = {}
    disputed = []
    for node, (value, conf) in zip(cells, guesses, strict=True):
        if not value or conf < 0.78:
            continue
        first = node.text
        if stamp := release(value):
            if not confirms(first, stamp):
                disputed.append((node, value, conf))
                continue
        elif release(first) or not (
            (stage != 27 and ratio(plain(first), plain(value)) >= 0.75)
            or (stage == 27 and plain(first) == plain(value))
        ):
            continue
        corrections[node] = replace(node, text=value, conf=conf)
    uncertain = set()
    if disputed and primary is not None:
        boxes = [(n.x, n.y, n.r, n.b) for n, _, _ in disputed]
        raw = primary.read(gray, boxes)
        for (node, value, conf), (other, score) in zip(disputed, raw, strict=True):
            if min(score, conf) >= 0.9 and confirms(other, release(value)):
                corrections[node] = replace(node, text=value, conf=min(score, conf))
            elif (
                not release(node.text)
                or score < 0.9
                or release(other) != release(node.text)
            ):
                uncertain.add(node)
    return [corrections.get(n, n) for n in nodes if n not in uncertain]


def report_rows(nodes):
    """Read the name at the start and amount at the end of a visible row.

    Only rows inside the summary are of interest. The pane may be on either
    side of the editor. Keep its left edge anchored to the visible heading.
    """
    headings = [n for n in nodes if nearest("сводная таблица", n) > 0.93]
    if not headings:
        return []
    head = min(headings, key=center)
    left = head.x
    # Associate numbers by the visible "Сумма" column header. A nearby
    # four-digit quantity is not a currency value.
    columns = [
        n
        for n in nodes
        if n.y > head.b
        and n.y - head.b < 64
        and n.x > head.r
        and plain(n.text).startswith(plain("сумма"))
    ]
    if not columns:
        return []
    column = min(columns, key=center)
    labels = [
        n
        for n in nodes
        if -12 <= n.x - left <= 45
        and n.y > head.b + 35
        and n.text.isalpha()
        and len(n.text) >= 2
    ]
    rows = []
    for label in sorted(labels, key=center):
        cells = [
            n
            for n in nodes
            if same_line(n, label)
            and abs(n.r - column.r) <= 11
            and n.y > column.b
            and n.text.isdecimal()
            and 1 <= len(n.text) <= 10
        ]
        if cells:
            amount = min(cells, key=lambda n: abs(n.r - column.r))
            rows.append((label, amount))
    return rows


class Shift:
    def __init__(
        self,
        root=Path("models"),
        route=Path("data/sight_route.json"),
        sight=None,
        *,
        crosscheck=True,
        brief=None,
    ):
        root = Path(root)
        self.sight = sight or Sight(root)
        self.brief = brief if brief is not None else Brief(root)
        self.reader = None
        self.dots = None
        if crosscheck:
            from .quick_ocr import QuickReader

            self.reader = QuickReader(root / "glyph_check.onnx")
            self.dots = Dots(root)
        program = json.loads(Path(route).read_text("utf8"))
        if program.get("version") != 1 or len(program["ops"]) != max(SHIFT_ENDS):
            raise ValueError("procedure")
        self.ops = program["ops"]
        self.reset()

    def reset(self):
        self.sight.index.clear()
        self.sight.nodes = []
        self.sight.ranked = []
        self.vars = {}
        self.stage = 0
        self.end = 0
        self.reason = ""
        self.notes = []
        self.repeats = 0
        self.nodes = []
        self.last_goal = ""
        self.expected_line = None
        self.row_start = None
        self.bottom = None
        self.stalled = 0

    def stop(self, reason):
        self.reason = reason
        return {"action": "stop"}

    def labels(self, text, min_score=0.90):
        return [n for n in self.nodes if nearest(text, n) >= min_score]

    def click(self, goal):
        p = self.sight.choose(goal)
        if not p:
            return self.stop("no candidate")
        if self.expected_line:
            if not (
                self.expected_line.y <= p[1] <= self.expected_line.b
                and self.row_start <= p[0] <= self.expected_line.r
            ):
                return self.stop("ranked point outside selected row")
            self.expected_line = None
            self.row_start = None
        return {"action": "click", "x": p[0], "y": p[1]}

    def advance(self):
        self.stage += 1
        self.repeats = 0
        self.bottom = None
        self.stalled = 0

    def scroll(self, goal, point=None, *, distance=184):
        self.repeats += 1
        snapshot = tuple(sorted((n.y, n.x, n.text) for n in self.nodes))
        self.stalled = self.stalled + 1 if snapshot == self.bottom else 0
        self.bottom = snapshot
        if self.stalled >= 2:
            return self.stop("no further movement")
        if self.repeats > 14:
            return self.stop("scroll exhausted")
        if point is None:
            point = self.sight.choose(goal)
        if not point:
            return self.stop("missing scroll area")
        return {"action": "scroll", "x": point[0], "y": point[1], "dy": distance}

    def find_letter(self, goal):
        who = self.labels(self.vars["sender"], 0.86)
        subjects = self.labels(self.vars["project"], 0.91)
        stamps = [s for s in self.nodes if release(s.text)]
        statuses = sorted(self.labels("Согласовано", 0.91), key=center)
        for status in statuses:
            dates = [s for s in stamps if same_line(s, status) and status.r < s.x]
            for person in who:
                if not dates or not same_line(person, status):
                    continue
                if not any(
                    same_line(subject, status)
                    and subject.r < status.x
                    and adjacent(person, subject, self.nodes)
                    for subject in subjects
                ):
                    continue
                date = max(dates, key=lambda m: m.conf)
                self.expected_line = date
                self.row_start = person.x
                self.vars["stamp"] = date.text
                self.advance()
                return None
        return self.scroll(goal)

    def find_copy(self, goal):
        stamp = release(self.vars["stamp"])
        if stamp is None:
            return self.stop("unread release")
        projects = self.labels(self.vars["project"])
        senders = self.labels(self.vars["sender"], 0.86)
        matches = []
        for date in self.nodes:
            if release(date.text) != stamp:
                continue
            # The archive has the opposite order from the inbox.
            starts = [
                project.x
                for project in projects
                for sender in senders
                if same_line(project, date)
                and adjacent(project, sender, self.nodes)
                and adjacent(sender, date, self.nodes)
            ]
            if starts:
                matches.append((date, min(starts)))
        if len(matches) > 1:
            return self.stop("ambiguous copies")
        if matches:
            self.expected_line, self.row_start = matches[0]
            self.advance()
            return None
        return self.scroll(goal, distance=168)

    def total(self, image, rows):
        """Reconcile a whole column, without fitting figures to a target sum.

        A disagreement triggers a fresh pass over the whole visible column.
        Never mix digits or pick a subset of rows to make a sum work.
        """
        if len(rows) < 2 or nearest("Итого", rows[-1][0]) <= 0.87:
            return None
        cells = [n for _, n in rows]
        values = [int(n.text) for n in cells]
        if not self.repeats and sum(values[:-1]) == values[-1]:
            return cells[-1].text
        if self.reader is None:
            return None
        import cv2

        boxes = [(n.x, n.y, n.r, n.b) for n in cells]
        labels = self.reader.read(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), boxes)
        if len(labels) != len(cells) or not all(
            word.isdecimal() and 1 <= len(word) <= 10 and confidence >= 0.90
            for word, confidence in labels
        ):
            return None
        second = [int(word) for word, _ in labels]
        if self.repeats:
            # The first rows are off screen. Require two matching total cells.
            if values[-1] != second[-1]:
                return None
        elif sum(second[:-1]) != second[-1]:
            return None
        return labels[-1][0]

    def collect(self, image):
        rows = report_rows(self.nodes)
        if not rows:
            return self.stop("no visible table rows")
        if "leader" not in self.vars:
            m = rows[0][0]
            leader = m.text
            if self.reader is not None and self.dots is not None:
                import cv2

                leader = self.dots.restore(
                    self.reader.net,
                    cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                    (m.x, m.y, m.r, m.b),
                    m.text,
                )
            self.vars["leader"] = leader.capitalize()
        totals = [amt for name, amt in rows if nearest("Итого", name) > 0.87]
        if not totals:
            return self.scroll(
                "Прокрути сводную таблицу к итогу.",
                point=rows[len(rows) // 2][0].point,
                distance=116,
            )
        amount = self.total(image, rows)
        if len(totals) != 1 or amount is None:
            return self.stop("sum does not reconcile")
        self.vars["amount"] = amount
        self.vars["answer"] = (
            f"Прилагаю сводку и таблицу по проекту «{self.vars['project']}». "
            f"Общая сумма за смену — {self.vars['amount']} ₽."
        )
        return None

    def one(self, image):
        while self.stage < self.end:
            kind, instruction = self.ops[self.stage]
            if kind == "type":
                value = self.vars.get(instruction)
                if not value:
                    return self.stop("unread field")
                self.advance()
                return {"action": "type", "text": value}
            goal = instruction.format(**self.vars)
            self.last_goal = goal
            if kind == "scroll":
                if "письма" in goal:
                    event = self.find_letter(goal)
                elif "копии" in goal:
                    event = self.find_copy(goal)
                else:
                    event = self.scroll(goal)
                    if event["action"] == "scroll":
                        self.advance()
                if event is not None:
                    return event
                continue
            if self.stage == 27 and self.end >= 37:
                event = self.collect(image)
                if event is not None:
                    return event
            if kind != "click":
                return self.stop("unrecognized operation")
            event = self.click(goal)
            if event["action"] == "click":
                self.advance()
            return event
        return self.stop("end of learned route")

    def __call__(self, png, request=None, *, clarification=""):
        if request is not None:
            self.reset()
            try:
                self.vars, self.end = plan(
                    self.brief, request, clarification=clarification
                )
            except ValueError as exc:
                return self.stop(str(exc))
        elif clarification:
            return self.stop("clarification requires the original request")
        if self.reason:
            return self.stop(self.reason)
        if not self.end:
            return self.stop("no active task")
        if self.stage >= self.end:
            self.notes.append((self.stage, self.stage, "stop", 0))
            return self.stop("end of learned route")
        image = self.sight.scan(png)
        if self.reader is not None:
            self.sight.nodes = reread(
                image,
                self.reader,
                self.sight.nodes,
                self.stage,
                primary=self.sight.index.reader,
            )
        self.nodes = [m for m in self.sight.nodes if not m.below]
        step = self.stage
        event = self.one(image)
        # Abstract progress only, no images, input text or DOM retained.
        self.notes.append(
            (step, self.stage, event["action"], self.sight.index.read_count)
        )
        return event
