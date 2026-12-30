"""Выбор пересечения столбца и строки на одном снимке.

Сеть работает только с прямоугольниками. Значения, номер, подпись,
название приложения и координаты из разметки она не получает.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass

import numpy as np

Box = tuple[int, int, int, int]


def cx(b):
    return (b[0] + b[2]) * 0.5


def cy(b):
    return (b[1] + b[3]) * 0.5


def height(b):
    return max(1, b[3] - b[1])


def width(b):
    return max(1, b[2] - b[0])


def dist(a, b):
    return abs(cy(a) - cy(b)) / min(height(a), height(b))


def cover(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) / min(width(a), width(b))


def line(boxes, anchor, threshold=0.49):
    return tuple(sorted(b for b in boxes if dist(anchor, b) < threshold))


def median(numbers):
    values = sorted(numbers)
    return (values[len(values) // 2] + values[(len(values) - 1) // 2]) * 0.5


def gap(a, b):
    return max(0, b[0] - a[2], a[0] - b[2])


@dataclass(frozen=True)
class Site:
    header: Box
    key: Box
    columns: tuple[Box, ...]
    row: tuple[Box, ...]
    pitch: float

    @classmethod
    def make(cls, boxes, header, key):
        if cy(key) - cy(header) < max(height(key), height(header)):
            return None
        cols = line(boxes, header)
        row = line(boxes, key)
        if not (2 <= len(cols) <= 14 and 2 <= len(row) <= 14):
            return None
        pitch = median(cx(b) - cx(a) for a, b in itertools.pairwise(cols))
        if pitch < 1.5 * height(header):
            return None
        return cls(header, key, cols, row, pitch)

    @property
    def choices(self):
        return tuple(b for b in self.row if b != self.key)

    def centered(self):
        return min(self.choices, key=lambda b: abs(cx(b) - cx(self.header)))

    def ordered(self):
        if len(self.columns) != len(self.row):
            return None
        box = self.row[self.columns.index(self.header)]
        return None if box == self.key else box

    def describe(self, b):
        h, row, cols = self.header, self.row, self.columns
        i, j = cols.index(h), row.index(b)
        p, q = self.pitch, height(self.key)
        u, v = cx(b), cx(h)
        diff = abs(u - v) / p
        rivals = [a for a in cols if a != h]
        right = min(abs(u - cx(o)) for o in rivals)
        near = min(abs(v - cx(o)) for o in row if o != b)
        others = [o for o in row if o != b]
        lo = max(o[2] for o in cols[:i]) if i else h[0] - p
        hi = min(o[0] for o in cols[i + 1 :]) if i + 1 < len(cols) else h[2] + p
        left = (b[0] - h[0]) / p
        end = (b[2] - h[2]) / p
        return (
            diff,
            (u - v) / p,
            left,
            end,
            abs(left),
            abs(end),
            min(abs(left), abs(end)),
            cover(h, b),
            gap(h, b) / p,
            (b[0] - lo) / p,
            (hi - b[2]) / p,
            abs(cy(b) - cy(self.key)) / q,
            abs(b[1] - self.key[1]) / q,
            abs(b[3] - self.key[3]) / q,
            abs(math.log(height(b) / q)),
            int(i == j),
            int(len(cols) - i == len(row) - j),
            int(len(cols) == len(row)),
            min(2, abs(i - j)),
            min(2, abs(len(cols) - i - len(row) + j)),
            right / p - diff,
            near / p - diff,
            max(cover(o, b) for o in rivals),
            max(cover(h, o) for o in others),
            min(gap(h, o) for o in others) / p,
            min(gap(b, o) for o in rivals) / p,
            min(abs(h[0] - o[0]) for o in others) / p,
            min(abs(h[2] - o[2]) for o in others) / p,
        )

    def vectors(self):
        return np.clip(
            np.array([self.describe(b) for b in self.choices], np.float32), -2, 2
        )


class Intersections:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            self.net = tuple(f[k] for k in ("a", "b", "c", "d"))
        if tuple(x.shape for x in self.net) != ((28, 32), (32,), (32, 1), (1,)):
            raise ValueError("Другая модель пересечения")
        if any(x.dtype != np.float32 or not np.isfinite(x).all() for x in self.net):
            raise ValueError("Неопределённые веса")

    def scores(self, site):
        a, b, c, d = self.net
        logits = (np.maximum(0, site.vectors() @ a + b) @ c + d).ravel()
        return 1 / (1 + np.exp(-np.clip(logits, -60, 60)))

    def choose(self, site):
        p = self.scores(site)
        n = int(np.argmax(p))
        if p[n] < 0.998 or np.count_nonzero(p > 0.03) > 1:
            return None
        return site.choices[n]


def agree(a, b):
    """Совпадает хотя бы одна из трёх линий выравнивания колонки."""
    return min(abs(a[0] - b[0]), abs(cx(a) - cx(b)), abs(a[2] - b[2])) < 0.9 * min(
        height(a), height(b)
    )


def groups(boxes):
    rows = []
    for box in sorted(boxes, key=cy):
        if rows and dist(box, rows[-1][0]) < 0.51:
            rows[-1].append(box)
        else:
            rows.append([box])
    return [tuple(sorted(row)) for row in rows]


def confirm(layout, site, choice, texts):
    # При неравной длине строк нельзя полагаться на порядковый номер.
    # Для сравнения выравнивания берём только полные соседние строки.
    i = site.columns.index(site.header)
    j = site.row.index(site.key)
    if len(site.row) > len(site.columns):
        return False
    if len(site.row) == len(site.columns) and site.ordered() != choice:
        return False
    if not 2 <= len(site.columns) <= 14:
        return False
    support = 0
    for row in layout:
        if site.key in row or site.header in row:
            continue
        mid = median(cy(x) for x in row)
        if mid < cy(site.header):
            continue
        if len(row) < 2:
            continue
        words = [texts[a][0] for a in row]
        if not any(sum(c.isdigit() for c in w) >= 3 for w in words):
            if mid > cy(site.key):
                break
            return False
        if len(row) != len(site.columns):
            continue
        matches = [
            k for k, a in enumerate(row) if agree(a, site.key) and ticket(words[k])
        ]
        if len(matches) != 1 or matches[0] == i:
            return False
        if len(site.row) == len(site.columns) and j != matches[0]:
            return False
        if not agree(row[i], choice):
            return False
        if not any(c in words[i] for c in ".,") or not any(
            c.isdigit() for c in words[i]
        ):
            continue
        support += 1
    # При широком пустом промежутке между подписью и выбранным
    # значением нужно проверить дополнительную строку того же столбца.
    return support >= 2 + (gap(site.header, choice) > 0.65 * height(choice))


def ticket(code):
    return code.isascii() and code.isdecimal() and 4 <= len(code) <= 9


def caption_matches(value, query):
    """Не отбросить %, знак валюты или другую приписку к заголовку."""
    from .receipt_scan import lexical

    def terms(s):
        return tuple(lexical(w) if w.isalpha() else w for w in re.split("([ -])", s))

    return re.fullmatch(
        "[А-Яа-яЁёA-Za-z]+(?:[ -][А-Яа-яЁёA-Za-z]+)*", value
    ) is not None and terms(value) == terms(query)


def isolated_key(gray, box, code, reader):
    """Только для подтверждения точной строки, уже прочитанной тремя сетями."""
    return all(
        text == code and score >= 0.99
        for model in (reader.caption, reader.table)
        for h in (18, 24)
        for text, score in model._read(gray, [box], lambda: False, height=h)
    )


def match_key(gray, box, code, reader, first):
    from .receipt_scan import shapes

    confirmed = False
    for parts in shapes(gray, box):
        if len(parts) != len(code):
            continue
        low = min(p[3] for p in parts)
        high = max(p[3] for p in parts)
        if low >= 7 and low >= 0.74 * high:
            confirmed = True
            break
    if not confirmed:
        return False
    checks = reader.numbers.read(gray, [box], heights=(18, 20, 22, 24))[0]
    other = reader.table._read(gray, [box], lambda: False, height=22)[0]
    if not all(text == code and conf >= 0.88 for text, conf in (first, other)):
        return False
    if any(text != code and score > 0.69 for text, score in checks):
        return False
    agreed = sum(text == code and score >= 0.91 for text, score in checks)
    return (
        agreed >= 3
        or (
            agreed >= 2
            and all(text == code for text, _ in checks)
            and (
                min(first[1], other[1]) >= 0.95
                or (
                    max(first[1], other[1]) >= 0.99
                    and isolated_key(gray, box, code, reader)
                )
            )
        )
        or (
            agreed >= 1
            and all(text == code for text, _ in checks)
            and sum(score >= 0.81 for _, score in checks) >= 2
            and min(first[1], other[1]) >= 0.995
        )
    )


@dataclass(frozen=True)
class Proposal:
    region: Site | None
    rows: tuple[tuple[Box, ...], ...]
    texts: dict[Box, tuple[str, float]]
    reason: str

    def validated(self, box):
        return (
            self.region is not None
            and box is not None
            and confirm(self.rows, self.region, box, self.texts)
        )

    def aligned(self):
        # Опорные прямоугольники берём из других строк, без целевой.
        # Прогнозируем сразу левый и правый края каждого столбца.
        s = self.region
        if s is None:
            return None
        aligned = []
        for row in self.rows:
            if s.key in row or s.header in row:
                continue
            if min(cy(a) for a in row) < cy(s.header):
                continue
            if not any(ticket(self.texts[a][0]) for a in row):
                if min(cy(a) for a in row) > cy(s.key):
                    break
                return None
            if len(row) == len(s.columns):
                aligned.append(row)
        if len(aligned) < 2:
            return None
        cols = []
        for head, fields in zip(s.columns, zip(*aligned, strict=True), strict=True):
            left = round(median(r[0] for r in fields))
            right = round(median(r[2] for r in fields))
            if cols and left <= cols[-1][2]:
                return None
            cols.append((left, head[1], right, head[3]))
        i = s.columns.index(s.header)
        return Site.make([*cols, *s.row], cols[i], s.key)


def repeated_title(gray, reader, box, original):
    """Исправление одиночной буквы по пикселям. Не получает текст запроса."""
    value, score = original
    if not (0.88 <= score < 0.97 and 5 <= len(value) <= 24 and value.isalpha()):
        return original
    votes = [
        model._read(gray, [box], lambda: False, height=h)[0]
        for model in (reader.caption, reader.table)
        for h in (18, 22, 24)
    ]
    text = votes[0][0]
    if (
        len(text) == len(value)
        and text.isalpha()
        and sum(a != b for a, b in zip(text, value, strict=True)) == 1
        and all(s == text and p >= 0.99 for s, p in votes)
    ):
        return text, min(p for _, p in votes)
    return original


def anchors(reader, gray, query, code):
    from .receipt_scan import components, lexical

    denied = lambda reason: Proposal(None, (), {}, reason)
    if not ticket(code):
        return denied("key")
    boxes = components(gray, grid=True)
    if not 6 <= len(boxes) <= 150:
        return denied("layout")
    values = reader.caption._read(gray, boxes, lambda: False, height=21)
    texts = dict(zip(boxes, values, strict=True))
    layout = tuple(groups(boxes))
    keys = [b for b, (text, _) in texts.items() if text == code]
    if len(keys) != 1:
        return denied("key_twice" if keys else "key")
    key = keys[0]
    if not match_key(gray, key, code, reader, texts[key]):
        return denied("key")
    label = lexical(query)
    # Повтор на двух моделях до выбора столбца. Нельзя снять дубликат,
    # исключить уже прочитанную подпись или стереть единицы и знаки.
    for box, first in texts.items():
        if cy(box) < cy(key) and lexical(first[0]) != label:
            texts[box] = repeated_title(gray, reader, box, first)
    labels = [b for b, (txt, _) in texts.items() if lexical(txt) == label]
    if len(labels) != 1:
        return denied("duplicate" if labels else "absent")
    header = labels[0]
    if not caption_matches(texts[header][0], query):
        return denied("label")
    if cy(header) >= cy(key):
        return denied("layout")
    # Даже когда первой сети кажется, что она прочла номер, дополнительная
    # цифровая сеть должна исключить кандидата с тем же номером на другой строке.
    possible = []
    for box, (text, _conf) in texts.items():
        if box == key or len(text) < len(code) - 1:
            continue
        if (
            abs(len(text) - len(code)) <= 1
            and sum(c.isdigit() for c in text) >= len(code) - 1
        ):
            possible.append(box)
    for p in range(0, len(possible), 10):
        votes = reader.numbers.read(gray, possible[p : p + 10], heights=(20, 24))
        if any(s == code for reads in votes for s, _ in reads):
            return denied("key_twice")
    others = [
        b for b in boxes if b == header or not any(c.isdigit() for c in texts[b][0])
    ]
    extra = reader.table._read(gray, others, lambda: False, height=22)
    for box, (caption, score) in zip(others, extra, strict=True):
        same = lexical(caption) == label
        if box == header and not (
            same
            and caption_matches(caption, query)
            and score >= 0.88
            and texts[box][1] >= 0.88
        ):
            return denied("label")
        if box != header and same:
            return denied("duplicate")
    site = Site.make(boxes, header, key)
    if not site:
        return denied("layout")
    return Proposal(site, layout, texts, "read")


def checked_amount(reader, gray, box):
    from .receipt_scan import contains_number, number_part, parse, shapes

    normal = reader.number(gray, box)
    if normal:
        return normal if normal[1] else None
    # У части экранных шрифтов минус сливается с первой цифрой после
    # уменьшения вырезки. Проверяем его на исходных пикселях отдельно.
    words = [
        reader.table._read(gray, [box], lambda: False, height=h)[0]
        for h in (18, 21, 24, 26)
    ]
    found = [(s, parse(s)) for s, p in words if p >= 0.93 and parse(s)]
    if len(found) < 3 or len({v for _, v in found}) != 1:
        return None
    text, (n, unit) = found[0]
    if not unit or n >= 0:
        return None
    ruble_word = "руб" in text
    core = number_part(gray, box, 3 if ruble_word else 1)
    if not core or not contains_number(gray, core, n):
        return None
    marks = []
    for parts in shapes(gray, core):
        if len(parts) < 5:
            continue
        x, t, w, h = parts[0]
        mid = median(p[3] for p in parts[1:])
        if not (0.25 * mid <= w < 0.90 * mid and h < 0.33 * mid and w > h * 1.4):
            continue
        if not 0.3 < (t + h / 2 - core[1]) / height(core) < 0.7:
            continue
        right = parts[1][0]
        if not 0.07 * mid <= right - x - w < 0.79 * mid:
            continue
        marks.append((x + w + right) // 2)
    if len(marks) < 2 or max(marks) - min(marks) > 2:
        return None
    magnitude = round(median(marks)), core[1], core[2], core[3]
    if not contains_number(gray, magnitude, -n):
        return None
    digits = reader.numbers.read(gray, [magnitude], heights=(18, 20, 22, 24))[0]
    if not all(parse(s) == (-n, "") for s, _ in digits):
        return None
    if sum(p >= 0.83 for _, p in digits) < 2:
        return None
    for model in (reader.caption, reader.table):
        plain = model._read(gray, [magnitude], lambda: False, height=21)[0]
        if parse(plain[0]) != (-n, "") or plain[1] < 0.89:
            return None
    return n, unit


def locate(reader, gray, query, code):
    from .receipt_scan import Reading

    item = anchors(reader, gray, query, code)
    if item.region is None:
        return Reading(item.reason)
    # Берём пересечение двух независимых решений. На неполной строке
    # отказываемся также при конфликте модели исходного заголовка.
    aligned = item.aligned()
    if aligned is None:
        return Reading("layout")
    candidate = reader.grid.choose(aligned)
    if (
        candidate is None
        or candidate != aligned.centered()
        or not item.validated(candidate)
        or reader.grid.choose(item.region) not in (candidate, None)
    ):
        return Reading("layout")
    amount = checked_amount(reader, gray, candidate)
    if amount is None:
        return Reading("number")
    return Reading("read", *amount, item.region.header, candidate, item.region.key)
