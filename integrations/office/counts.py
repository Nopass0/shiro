"""Сравнение целых количеств по окну. Распознаватель и сверка разделены."""

import hashlib
import re
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from shira.read_target import Word

from . import amounts
from .review import Step, without_focus

FAST = (17, 19, 21)
EXTRA = (15, 16, 18, 20, 22, 23, 24, 25)
WIDE = (
    (2.5, 0.6, 18),
    (2.3, 1.0, 20),
    (2.3, 0.0, 18),
    (2.15, 0.6, 15),
    (2.15, 0.0, 18),
)
MAX_ROWS = 40


def consensus(glyphs, views):
    """Не голосуем за исправление сомнительно прочитанной цифры.

    Требуются подтверждения полного числа и классификатора глифов. Если
    цифры слиплись, допускаем лишь высокий консенсус строкового OCR.
    """
    valid = [(text, p) for text, p in filter(None, views) if p >= 0.86]
    if not valid:
        return None
    tally = Counter(text for text, _ in valid)
    if glyphs is not None:
        individual = "".join(map(str, glyphs.argmax(1)))
        score = float(glyphs.max(1).min())
        aligned = [text for text in tally if len(text) == len(individual)]
        if aligned and score < 0.94:
            return None
        if aligned:
            votes = tally[individual]
            if votes < (2 if len(views) == 3 else 3):
                return None
            if any(n >= votes for text, n in tally.items() if text != individual):
                return None
            text = individual
        else:
            text = None
    else:
        text = None
    if text is None:
        score = 1.0
        text, votes = tally.most_common(1)[0]
        if votes < (3 if len(views) == 3 else 8):
            return None
    strength = float(np.median([p for word, p in valid if word == text]))
    score = min(score, strength)
    if score < 0.91 or not amounts.WHOLE.fullmatch(text):
        return None
    return amounts.Amount(text, score, votes, len(views))


def wide(net, gray, box, probs):
    """Проверяем целое число после растяжения по горизонтали.

    Строковый OCR бывает смещён на первой цифре узкого поля. Повтор
    разрешается только при раздельном и уверенном чтении всех цифр.
    """
    if probs is None or float(probs.max(1).min()) < 0.94:
        return None
    l, t, r, b = box
    if r - l > 128 or b - t > 60:
        return None
    text = "".join(map(str, probs.argmax(1)))
    patch = cv2.copyMakeBorder(gray[t:b, l:r], 3, 3, 3, 3, cv2.BORDER_REPLICATE)
    votes = []
    for fx, sigma, h in WIDE:
        stretch = cv2.resize(patch, None, fx=fx, fy=2)
        if sigma:
            stretch = cv2.GaussianBlur(stretch, (5, 5), sigma)
        result = amounts.read_batch(
            net, stretch, [(0, 0, stretch.shape[1], stretch.shape[0])], h
        )[0]
        if result and result[0] == text and result[1] >= 0.90:
            votes.append(result[1])
    if len(votes) < 3:
        return None
    return amounts.Amount(
        text,
        min(float(probs.max(1).min()), float(np.median(votes))),
        len(votes),
        len(FAST + EXTRA) + len(WIDE),
    )


def read(net, classifier, gray, boxes):
    if not 1 <= len(boxes) <= MAX_ROWS:
        return []
    cuts = classifier.read(gray, boxes)
    result = [None] * len(boxes)
    active = [i for i, b in enumerate(boxes) if b]
    views = [[] for _ in boxes]
    for sizes in (FAST, EXTRA):
        for h in sizes:
            for a in range(0, len(active), 12):
                group = active[a : a + 12]
                readings = amounts.read_batch(net, gray, [boxes[i] for i in group], h)
                for i, reading in zip(group, readings, strict=True):
                    views[i].append(reading)
        for i in active:
            result[i] = consensus(cuts[i], views[i])
        active = [i for i in active if result[i] is None]
        if not active:
            break
    for i in active:
        result[i] = wide(net, gray, boxes[i], cuts[i])
    return result


def name(text):
    s = " ".join(text.casefold().replace("ё", "е").split())
    if not re.fullmatch(r"[a-zа-я]+(?: [a-zа-я]+){0,3}", s) or len(s) > 50:
        return ""
    return " ".join(Word.parse(t).look for t in s.split())


@dataclass(frozen=True)
class Item:
    label: str
    number: int
    selected: bool
    checked: bool
    x: int
    y: int
    confidence: float


class Inspect:
    """План на каждом шаге строится из пикселей текущей формы и запроса."""

    def __init__(self, model, classifier):
        self.model = model
        self.classifier = classifier
        self.cache = {}

    def clear(self):
        self.cache.clear()

    def extract(self, gray, boxes):
        # При перестановке сверяем хеш пикселей каждой надписи с числом.
        # Изменение даже одного пикселя требует нового чтения участка.
        keys = []
        missing = {}
        for box in boxes:
            if not box:
                return []
            x, y, r, b = box
            patch = gray[y:b, x:r]
            key = (patch.shape, hashlib.blake2s(patch.tobytes()).digest())
            keys.append(key)
            if key not in self.cache:
                missing[key] = box
        if missing:
            results = read(
                self.model.address.ocr.net,
                self.classifier,
                gray,
                list(missing.values()),
            )
            if not results or any(v is None for v in results):
                return []
            if len(self.cache) + len(results) > MAX_ROWS:
                self.clear()
            self.cache.update(zip(missing, results, strict=True))
        return (
            [self.cache[k] for k in keys] if all(k in self.cache for k in keys) else []
        )

    def inspect(self, frame, command):
        q = amounts.parse(command)
        if not q or q.unit != "шт" or self.model.address is None:
            return ()
        image = without_focus(frame)
        rows = self.model.scan(image)
        labels = [name(row.label) for row in rows]
        if (
            not 1 <= len(rows) <= MAX_ROWS
            or len(labels) != len(set(labels))
            or "" in labels
            or any(not 0.82 <= r.confidence <= 1 for r in rows)
        ):
            return ()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        boxes = [amounts.bounds(gray, row) for row in rows]
        numbers = self.extract(gray, boxes)
        if len(numbers) != len(rows):
            return ()
        mask = q.select([int(v.text) * 100 for v in numbers])
        return tuple(
            Item(
                r.label,
                int(n.text),
                i in mask,
                r.checked,
                r.x,
                r.y,
                round(min(n.score, r.confidence), 5),
            )
            for i, (r, n) in enumerate(zip(rows, numbers, strict=True))
        )


def expected(records, command):
    """Независимое сравнение целых количеств по исходной ведомости.

    Ввод ограничен явными целыми без десятичных разделителей и валют.
    При ничьей по границе места ранжирование не даёт результата.
    """
    request = re.fullmatch(
        r"итоги шт (больше|выше|меньше|ниже|ровно|не меньше|не больше|наибольшие|наименьшие) (0|[1-9][0-9]{0,9})",
        " ".join(command.casefold().split()),
    )
    if not request:
        return None
    op, quantity = request.groups()
    n = int(quantity)
    if op.startswith("наи"):
        if not 1 <= n <= min(10, len(records)):
            return None
        reverse = op == "наибольшие"
        order = sorted(records, key=records.get, reverse=reverse)
        if n < len(order) and records[order[n - 1]] == records[order[n]]:
            return None
        return set(order[:n])
    wanted = set()
    for k, v in records.items():
        if (
            (op in ("выше", "больше") and v > n)
            or (op in ("ниже", "меньше") and v < n)
            or (op == "ровно" and v == n)
            or (op == "не меньше" and v >= n)
            or (op == "не больше" and v <= n)
        ):
            wanted.add(k)
    return wanted if 1 <= len(wanted) <= 10 else None


class Guard:
    """Нет управления мышью. При расхождении только отказ без подсказок модели."""

    def __init__(self, rows, command):
        self.source = {}
        self.allowed = None
        self.moves = {}
        self.last = set()
        self.pending = None
        self.closed = False
        if not 1 <= len(rows) <= MAX_ROWS:
            return
        for label, number in rows:
            key = name(label)
            if (
                not key
                or key in self.source
                or type(number) is not int
                or not 0 <= number < 10**10
            ):
                return
            self.source[key] = number
        self.allowed = expected(self.source, command)

    def next(self, proposal):
        if self.closed:
            return Step("closed")
        self.closed = True
        if not self.allowed:
            return Step("query")
        if not proposal:
            return Step("uncertain")
        if len(proposal) != len(self.source):
            return Step("incomplete")
        found = {}
        coordinates = set()
        for row in proposal:
            key = name(row.label)
            if (
                not key
                or key in found
                or not 0.82 <= row.confidence <= 1
                or type(row.number) is not int
                or self.source.get(key) != row.number
                or type(row.selected) is not bool
                or row.selected != (key in self.allowed)
                or type(row.checked) is not bool
                or type(row.x) is not int
                or type(row.y) is not int
                or not (0 <= row.x < 4096 and 0 <= row.y < 4096)
                or (row.x, row.y) in coordinates
            ):
                return Step("changed")
            found[key] = row
            coordinates.add((row.x, row.y))
        active = {k for k, r in found.items() if r.checked}
        if not self.last <= active or active - self.last not in (set(), {self.pending}):
            return Step("unexpected")
        if self.pending is not None and self.pending not in active:
            if self.moves.get(self.pending, 0) >= 2:
                return Step("stalled")
            current = self.pending
        else:
            current = next(
                (k for k, r in found.items() if r.selected and not r.checked), None
            )
        if current is None:
            return Step("done", checked=len(active))
        row = found[current]
        self.moves[current] = self.moves.get(current, 0) + 1
        self.pending = current
        self.last = active
        self.closed = False
        return Step("click", row.x, row.y, row.label, len(active))
