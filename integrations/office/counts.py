"""Сравнение целых количеств по окну. Распознаватель и сверка разделены."""

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, replace

import cv2
import numpy as np

from shira.read_target import Word

from . import amounts
from .choices import CaptionCache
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


def split_check(net, patch, parts, probs, views):
    """Проверить неуверенную строку по каждому символу и строке целиком.

    Узкие цифры после небольшого расширения читаются отдельно. У каждой
    требуется четыре совпадения с уже обученным классификатором. Противоречие
    с уверенным исходным чтением не заменяем новым результатом.
    """
    p = float(probs.max(1).min())
    text = "".join(map(str, probs.argmax(1)))
    if (
        not 2 <= len(parts) == len(probs) <= 12
        or p < 0.99
        or not amounts.WHOLE.fullmatch(text)
        or not any(v and v[0] == text and v[1] >= 0.95 for v in views)
        or any(v and v[0] != text and v[1] >= 0.90 for v in views)
    ):
        return None
    bg = int(np.median(patch[0]))
    pieces = [patch[:, part[0] : part[-1] + 1] for part in parts]
    if any(q.shape[1] < 2 or q.shape[1] != len(s) for q, s in zip(pieces, parts)):
        return None
    strip, boxes, x = [], [], 0
    for q in pieces:
        pad = cv2.copyMakeBorder(q, 0, 0, 2, 2, cv2.BORDER_CONSTANT, value=bg)
        im = cv2.resize(pad, None, fx=1.2, fy=1)
        strip.append(im)
        boxes.append((x, 0, x + im.shape[1], im.shape[0]))
        x += im.shape[1]
    digits = np.hstack(strip)
    whole = cv2.resize(patch, None, fx=1.2, fy=1)
    line = [(0, 0, whole.shape[1], whole.shape[0])]
    heights = (17, 18, 21, 22)
    for h in heights:
        full = amounts.read_batch(net, whole, line, h)[0]
        if not full or full[0] != text or full[1] < 0.95:
            return None
        p = min(p, full[1])
        for c, vote in zip(
            text, amounts.read_batch(net, digits, boxes, h), strict=True
        ):
            if not vote or vote[0] != c or vote[1] < 0.98:
                return None
            p = min(p, vote[1])
    return amounts.Amount(
        text, p, len(heights), len(views) + len(WIDE) + 4 + len(heights)
    )


def wide(net, gray, box, probs, views=()):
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
    # Между цифрами мелкого шрифта порой остаётся ровно один пиксель.
    # Сначала проверим строку с одинаковыми зазорами между цельными глифами.
    background = int(np.median(patch[0]))
    ink = cv2.absdiff(patch, background)
    cols = np.flatnonzero((ink > (100 / 255) * int(ink.max())).any(0))
    parts = np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1)
    if 2 <= len(parts) == len(probs) and all(len(part) >= 2 for part in parts):
        line = np.hstack(
            [
                cv2.copyMakeBorder(
                    patch[:, part[0] : part[-1] + 1],
                    0,
                    0,
                    2,
                    2,
                    cv2.BORDER_CONSTANT,
                    value=background,
                )
                for part in parts
            ]
        )
        votes = []
        for height in (16, 17, 19, 20):
            vote = amounts.read_batch(
                net, line, [(0, 0, line.shape[1], line.shape[0])], height
            )[0]
            if vote and vote[0] == text and vote[1] >= 0.92:
                votes.append(vote[1])
        if len(votes) == 4 and amounts.WHOLE.fullmatch(text):
            return amounts.Amount(
                text,
                min(float(probs.max(1).min()), min(votes)),
                len(votes),
                len(FAST + EXTRA) + 4,
            )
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
    if len(votes) < 3 or not amounts.WHOLE.fullmatch(text):
        parts = [s - 3 for s in parts]
        return split_check(net, gray[t:b, l:r], parts, probs, views)
    return amounts.Amount(
        text,
        min(float(probs.max(1).min()), float(np.median(votes))),
        len(votes),
        len(FAST + EXTRA) + len(WIDE) + (4 if 2 <= len(parts) == len(probs) else 0),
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
        result[i] = wide(net, gray, boxes[i], cuts[i], views[i])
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


def joined_pair(initial, ink):
    """Проверить горизонтальную перемычку над двумя вертикальными штрихами.

    Для глифов со слитой верхней перекладиной оценим границу по положению
    оси левой буквы. Принимаем обе половины только с очень высоким согласием
    отдельного классификатора. Итоговое слово ещё раз читает CTC.
    """
    from .initial import LETTERS, SYMBOLS, features

    cols = np.flatnonzero((ink >= 110).any(0))
    if len(cols) < 9 or initial is None:
        return None
    candidates = []
    for g in np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1):
        if not 9 <= len(g) <= 54:
            continue
        raw = ink[:, g[0] : g[-1] + 1]
        mask = raw > 140
        used = np.flatnonzero(mask.any(1))
        if len(used) < 7 or not 1.1 <= len(g) / len(used) <= 2.2:
            continue
        part = mask[used[0] : used[-1] + 1]
        if (
            not part[: max(1, len(used) // 4)].all(1).any()
            or part[len(used) // 2 :].any(1).sum() < 3
        ):
            continue
        stems = np.flatnonzero(part.sum(0) >= 0.7 * len(part))
        strokes = np.split(stems, np.flatnonzero(np.diff(stems) > 1) + 1)
        if len(strokes) != 2:
            continue
        first, second = strokes
        cut = round(2 * first.mean() + 1)
        if (
            cut < 4
            or len(g) - cut < 4
            or second[0] not in (cut, cut + 1)
            or first[-1] >= cut - 1
            or not 0.35 <= cut / len(g) <= 0.68
        ):
            continue
        items = [features(raw[:, :cut]), features(raw[:, cut:])]
        if any(v is None for v in items):
            continue
        p = initial.scores(np.stack(items))
        pair = "".join(SYMBOLS[j] for j in p.argmax(1))
        if (
            pair[0] != pair[1]
            and all(c in LETTERS for c in pair)
            and p.max(1).min() >= 0.99
        ):
            candidates.append((int(g[0]) + cut, pair))
    return candidates[0] if len(candidates) == 1 else None


def recheck(model, patch, row):
    """Уточнить подпись по глифам, не имея словаря или ведомости."""
    label = row.label
    repeated = bool(re.search(r"([а-я])\1", label))
    if (
        not label.isalpha()
        or len(label) < 4
        or (not repeated and row.confidence >= 0.96)
    ):
        return row
    ink = cv2.absdiff(patch, int(np.median(patch[0])))
    if ink.max() < 65:
        return row
    ink = cv2.convertScaleAbs(ink, alpha=255 / int(ink.max()))
    joined = joined_pair(model.initial, ink) if repeated else None
    if joined:
        x, pair = joined
        prior = pair[0] * 2
        if label.count(prior) != 1:
            return row
        fixed = label.replace(prior, pair)
        sample = np.insert(ink, [x, x], 0, axis=1)
        heights = (18, 20, 22, 24)
    elif row.confidence < 0.96:
        # Усиление слабых диагоналей у шрифтов с засечками.
        sample = cv2.convertScaleAbs(np.power(ink.astype("f") / 255, 0.35), alpha=255)
        fixed = None
        heights = (18, 20, 22, 24, 26, 27)
    else:
        return row
    box = (0, 0, sample.shape[1], sample.shape[0])
    words = []
    for height in heights:
        word, p = model.address.ocr._read(sample, [box], lambda: False, height=height)[
            0
        ]
        if p >= 0.90 and word.isalpha() and name(word):
            words.append((word, p))
    if not words:
        return row
    target, n = Counter(name(word) for word, p in words).most_common(1)[0]
    if (
        n < len(heights) - 1
        or (fixed and name(fixed) != target)
        or target == name(label)
    ):
        return row
    # Максимум одна вставка или замена. Никакая цифра не исправляется.
    w, p = max(
        ((word, p) for word, p in words if name(word) == target), key=lambda t: t[1]
    )
    if abs(len(label) - len(w)) > 1:
        return row
    before, after = name(label), name(w)
    left = next(
        (i for i, (a, b) in enumerate(zip(before, after)) if a != b),
        min(len(before), len(after)),
    )
    if (
        len(after) < len(before)
        or before[left + (len(after) == len(before)) :] != after[left + 1 :]
    ):
        return row
    return replace(row, label=w, confidence=min(row.confidence, p))


class Inspect:
    """План на каждом шаге строится из пикселей текущей формы и запроса."""

    def __init__(self, model, classifier):
        self.model = model
        self.classifier = classifier
        self.cache = {}
        self.captions = CaptionCache(model)
        self.adjusted = {}

    def clear(self):
        self.cache.clear()
        self.captions.clear()
        self.adjusted.clear()

    def resolve(self, gray, frame, row):
        from shira.window_address import _reading_box
        from shira.window_box import Box

        if not row.bounds or (
            row.confidence >= 0.96 and not re.search(r"([а-я])\1", row.label)
        ):
            return row
        mark = Box(*row.bounds, "check", row.checked, row.confidence)
        rect = _reading_box(gray, mark, frame)
        if not rect:
            return row
        x, y, r, b = rect
        patch = gray[y:b, x:r]
        key = (
            row.label,
            row.confidence,
            patch.shape,
            hashlib.blake2s(patch.tobytes()).digest(),
        )
        if key not in self.adjusted:
            item = recheck(self.model, patch, row)
            if len(self.adjusted) >= MAX_ROWS:
                self.adjusted.clear()
            self.adjusted[key] = (item.label, item.confidence)
        label, p = self.adjusted[key]
        return replace(row, label=label, confidence=p)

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
        rows = self.captions.scan(image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if 1 <= len(rows) <= MAX_ROWS:
            rows = [self.resolve(gray, image, row) for row in rows]
        labels = [name(row.label) for row in rows]
        if (
            not 1 <= len(rows) <= MAX_ROWS
            or len(labels) != len(set(labels))
            or "" in labels
            or any(not 0.82 <= r.confidence <= 1 for r in rows)
        ):
            return ()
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
