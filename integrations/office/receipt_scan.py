"""Локализация видимой подписи и числового поля без подсказки с суммой.

Вход — один явно предоставленный кадр и текст подписи. На выходе только
состояние, видимое число и прямоугольники. Ни файлов, ни контроля окна.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import cv2
import numpy as np

from shira.ocr import OCR
from shira.panel import photo_box, rectify
from shira.read_target import Word
from shira.window_numbers import Numbers
from shira.window_panel import WindowPanel
from shira.window_units import CaptionReader

from .proof import cents
from .receipt_words import LABELS, Words

CURRENCIES = {
    "₽": "₽",
    "руб": "₽",
    "руб.": "₽",
    "руб,": "₽",
    "рублей": "₽",
    "rub": "₽",
    "$": "$",
    "usd": "$",
    "€": "€",
    "eur": "€",
}
SYMBOLS = re.compile(
    r"(.*?)(?:\s*(руб[.,]?|рублей|rub|usd|eur|[₽$€]))?$", re.IGNORECASE
)
ISO_AMOUNT = re.compile(
    r"(.+?)[ \u00a0\u202f]+([a-z]{3})[.,]?", re.IGNORECASE | re.ASCII
)
LABEL_KEYS = {Word.parse(s).look: i for i, s in enumerate(LABELS) if i}
MAX_SIDE = 1920
MAX_COUNT = 176


def parse(raw):
    m = SYMBOLS.fullmatch(raw)
    if m is None:
        return None
    value = cents(m[1].rstrip())
    if value is None:
        return None
    return value, CURRENCIES.get((m[2] or "").casefold(), "")


def spelled_amount(secondary):
    """Три буквы отделены пробелом. Два чтения целой строки должны совпасть."""
    matches = Counter()
    seen = set()
    for text, confidence in secondary:
        if confidence < 0.61:
            continue
        m = ISO_AMOUNT.fullmatch(text)
        if not m:
            continue
        value = cents(m[1])
        unit = CURRENCIES.get(m[2].casefold())
        if value is None or unit is None:
            return None
        seen.add((value, unit))
        if confidence >= 0.86:
            matches[value, unit] += 1
    if len(seen) == 1:
        found = next(iter(seen))
        if matches[found] >= 2:
            return found
    return None


def within(image):
    h, w = image.shape[:2]
    scale = min(1.0, MAX_SIDE / max(h, w), (2_300_000 / (w * h)) ** 0.5)
    if scale < 1:
        return cv2.resize(
            image, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
        )
    return image


@dataclass(frozen=True)
class Reading:
    reason: str
    amount: int | None = None
    unit: str = ""
    label: tuple[int, int, int, int] | None = None
    number: tuple[int, int, int, int] | None = None
    key: tuple[int, int, int, int] | None = None


def components(gray, *, grid=False):
    """Независимые горизонтальные строки и слова. Сохраняем соседние цифры."""
    h, w = gray.shape
    # Сглаженный перепад освещения для фото бумаги и экрана.
    base = cv2.boxFilter(gray, -1, (29, 29))
    dark = cv2.subtract(base, gray)
    light = cv2.subtract(gray, base)
    chosen = np.where(base > 121, dark, light).astype(np.uint8)
    binary = cv2.threshold(chosen, 39, 255, cv2.THRESH_BINARY)[1]
    # Длинные границы таблиц, в отличие от минусов, не нужны для подписи.
    for kernel in ((1, 69), (71, 1)):
        straight = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones(kernel, np.uint8))
        binary = cv2.subtract(binary, straight)
    if grid:
        # Короткие линии цветной шапки также похожи на вертикальную
        # черту. Порог берём из реальных размеров глифов этой страницы.
        count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
        if count > 22000:
            return []
        hs = stats[1:]
        ink = hs[(hs[:, 3] >= 7) & (hs[:, 3] < 68) & (hs[:, 4] > 15)]
        if len(ink) > 20:
            k = max(23, round(float(np.median(ink[:, 3])) * 1.79))
            rule = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((k, 1), np.uint8))
            binary = cv2.subtract(binary, rule)
    count, _, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    if count > 22000:
        return []
    good = stats[1:]
    good = good[
        (good[:, 2] > 0)
        & (good[:, 3] >= 5)
        & (good[:, 3] <= 93)
        & (good[:, 2] < 200)
        & (good[:, 4] >= 9)
    ]
    if not len(good) or len(good) > 6800:
        return []
    clusters = []
    for x, y, a, b, _ in sorted(good.tolist(), key=lambda z: z[1] + z[3] * 0.5):
        mid = y + b * 0.5
        options = [
            q
            for q in reversed(clusters[-7:])
            if abs(q[0] - mid) < 0.32 * max(b, q[1]) and 0.50 < b / q[1] < 2.08
        ]
        if options:
            c = min(options, key=lambda q: abs(q[0] - mid))
            c[2].append((x, y, a, b))
            c[0] += (mid - c[0]) / len(c[2])
            c[1] += (b - c[1]) / len(c[2])
        else:
            clusters.append([mid, float(b), [(x, y, a, b)]])
    results = []
    for mid, height, chars in clusters:
        if len(chars) < 2 or height < 7:
            continue
        top = max(0, round(mid - 0.69 * height))
        bottom = min(h, round(mid + 0.72 * height))
        cut = binary[top:bottom]
        cols = np.flatnonzero(cut.any(0))
        if len(cols) < 10:
            continue
        ranges = np.split(
            cols,
            np.flatnonzero(np.diff(cols) > max(8, height * (1.18 if grid else 1.68)))
            + 1,
        )
        for part in ranges:
            if not len(part):
                continue
            x, r = int(part[0]), int(part[-1]) + 1
            if r - x < height * 1.1 or r - x > height * 30:
                continue
            if sum(x <= u + a // 2 < r for u, _, a, _ in chars) < 2:
                continue
            near = np.flatnonzero(binary[max(0, top - 2) : bottom + 2, x:r].any(1))
            if len(near) < 6:
                continue
            y = max(0, top - 2) + int(near[0])
            b = max(0, top - 2) + int(near[-1]) + 1
            pad = max(2, round(height * 0.16))
            box = (max(0, x - pad), max(0, y - pad), min(w, r + pad), min(h, b + pad))
            if any(same(box, o) for o in results):
                continue
            results.append(box)
            if len(results) > MAX_COUNT:
                return []
    # Высокая запятая и низкая строчная буква иногда рождают второй,
    # более узкий прямоугольник внутри первого. Это один фрагмент.
    return [
        candidate
        for candidate in results
        if not any(
            other != candidate
            and left <= candidate[0]
            and top <= candidate[1]
            and right >= candidate[2]
            and bottom >= candidate[3]
            for other in results
            for left, top, right, bottom in [other]
        )
    ]


def same(a, b):
    dx = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    dy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    areas = [(x2 - x1) * (y2 - y1) for x1, y1, x2, y2 in (a, b)]
    return dx * dy > 0.72 * min(areas) and max(areas) < 1.75 * min(areas)


def neighbors(box, boxes):
    _, y, r, b = box
    result = []
    for other in boxes:
        l, t, _, d = other
        if l < r - 3:
            continue
        if abs((y + b - t - d) / 2) > 0.56 * min(d - t, b - y):
            continue
        if not 0.53 < (d - t) / (b - y) < 1.85:
            continue
        result.append(other)
    return sorted(result)


def lexical(s):
    return Word.parse(s.strip().rstrip(":.,")).look


def colon(gray, box):
    """Оставить подпись без двух видимых точек, не укорачивая слово."""
    l, t, _r, b = box
    cuts = []
    for segments in shapes(gray, box):
        if len(segments) < 4:
            continue
        a, x, w, h = segments[-2]
        c, y, v, k = segments[-1]
        if abs(a - c) > 2 or x > y or y - x < 0.16 * (b - t):
            continue
        if max(w, h, v, k) > 0.23 * (b - t):
            continue
        right = max(s + width for s, _, width, _ in segments[:-2])
        cut = (right + min(a, c)) // 2
        if min(a, c) - right >= 2 and cut - l > 16:
            cuts.append(cut)
    if len(cuts) >= 2 and max(cuts) - min(cuts) <= 2:
        return l, t, min(cuts), b
    return None


def shapes(gray, box):
    x, y, r, b = box
    data = gray[y:b, x:r]
    backdrop = int(np.median(np.r_[data[0], data[-1]]))
    ink = cv2.absdiff(data, backdrop)
    peak = float(np.max(ink))
    if peak < 55:
        return
    for threshold in (0.34, 0.49, 0.63):
        _, _, stats, _ = cv2.connectedComponentsWithStats(
            np.uint8(ink >= peak * threshold), 8
        )
        parts = sorted(
            (a + x, t + y, w, h)
            for a, t, w, h, pixels in stats[1:].tolist()
            if pixels > 1
        )
        if not 3 <= len(parts) <= 48:
            continue
        # Точка внутри нуля моноширинного шрифта не разделяет разряды.
        yield [
            (a, t, w, h)
            for a, t, w, h in parts
            if not any(
                u < a and v < t and a + w < u + c and t + h < v + d
                for u, v, c, d in parts
            )
        ]


def in_line(gray, box):
    """Возможная граница внутри одной строки «подпись: значение».

    Требуется одна пара точек, видимая минимум при двух бинаризациях.
    Число целиком остаётся справа вместе со знаком, валютой и помехами.
    """
    left, top, right, bottom = box
    height = bottom - top
    if height < 13 or right - left < 4 * height:
        return None
    cuts = []
    for parts in shapes(gray, box):
        found = []
        for i in range(2, len(parts) - 4):
            a, y, w, h = parts[i]
            b, z, v, g = parts[i + 1]
            if (
                abs(a - b) > 2
                or abs(y - z) < 0.18 * height
                or max(w, h, v, g) > 0.23 * height
                or abs(h - g) > 1
                or abs(v - w) > 1
            ):
                continue
            if min(y, z) < top + 0.10 * height or max(y, z) < top + 0.48 * height:
                continue
            end = max(p + u for p, _, u, _ in parts[:i])
            start = parts[i + 2][0]
            if min(a, b) - end < 2 or start - max(a + w, b + v) < 3:
                continue
            if end - left < 0.82 * height or right - start < 1.35 * height:
                continue
            found.append(((min(a, b) + end) // 2, (max(a + w, b + v) + start) // 2))
        if len(found) > 1:
            return None
        cuts.extend(found)
    if len(cuts) < 2:
        return None
    l, r = zip(*cuts, strict=True)
    if max(l) - min(l) > 2 or max(r) - min(r) > 2:
        return None
    return (left, top, min(l), bottom), (min(r), top, right, bottom)


def divide(gray, boxes):
    """Отдельные вырезки участвуют в общей проверке дубликатов."""
    segments = []
    attached = {}
    for box in boxes:
        cut = in_line(gray, box)
        if not cut:
            segments.append(box)
            continue
        title, value = cut
        attached[title] = value
        segments.extend((title, value))
        if len(segments) > MAX_COUNT:
            return [], {}
    return (segments, attached) if len(segments) <= MAX_COUNT else ([], {})


def contains_number(gray, box, cents_value):
    """Проверка разрядов и видимого минуса без знания правильного итога."""
    _x, top, _r, bottom = box
    expected = max(3, len(str(abs(cents_value))))
    votes = 0
    for parts in shapes(gray, box):
        if not 4 <= len(parts) <= 23:
            continue
        mid = float(np.median([b for _, _, _, b in parts]))
        if mid < 7:
            continue
        # Точки подряд и слабый отделённый знак нельзя отдать на откуп CTC.
        digits = []
        commas = []
        sign = False
        for i, (l, t, w, h) in enumerate(parts):
            if h >= 0.65 * mid:
                digits.append((l, t, w, h))
            elif (
                i == 0
                and 0.24 * mid <= w < 0.92 * mid
                and h <= 0.34 * mid
                and 0.30 < (t + h / 2 - top) / (bottom - top) < 0.70
            ):
                sign = True
            elif (
                h < 0.6 * mid
                and w < 0.55 * mid
                and t + h >= top + 0.55 * (bottom - top)
            ):
                commas.append(len(digits))
            else:
                break
        else:
            if sign != (cents_value < 0):
                continue
            if len(digits) != expected:
                continue
            if (
                not commas
                or len(commas) != len(set(commas))
                or commas[-1] != expected - 2
            ):
                continue
            if any(k <= 0 or (expected - 2 - k) % 3 for k in commas):
                continue
            votes += 1
    return votes > 0


def number_part(gray, box, letters=3):
    """Отделить только суффикс валюты, подтверждённый полными строками."""
    x, y, _r, b = box
    for parts in shapes(gray, box):
        if len(parts) < 4 + letters:
            continue
        typical = float(np.median([h for _, _, _, h in parts]))
        if typical < 7:
            continue
        end = len(parts) - int(parts[-1][3] < 0.55 * typical)
        if end < 4 + letters or any(
            h < 0.60 * typical for _, _, _, h in parts[end - letters : end]
        ):
            continue
        a, _, w, h = parts[end - letters - 1]
        gap = parts[end - letters][0] - a - w
        if h >= 0.65 * typical and 0.18 * typical <= gap <= 1.24 * typical:
            return x, y, a + w + round(gap / 2), b
    return None


def decide_title(scores, readings, query):
    target = lexical(query)
    k = LABEL_KEYS.get(target) if scores is not None else None
    positives = sum(lexical(s) == target and p >= 0.80 for s, p in readings)
    other = [s for s, p in readings if p > 0.91 and lexical(s) not in ("", target)]
    if k:
        if positives >= 1 and float(scores[k]) >= 0.81 and len(other) <= 1:
            return "yes"
        if positives >= 2 and int(scores.argmax()) == k and scores[k] >= 0.57:
            return "yes"
        if scores[k] >= 0.54 or positives:
            return "maybe"
        return "no"
    if positives >= 2 and not other:
        return "yes"
    return "maybe" if positives else "no"


def repeated_ink(gray, title, boxes):
    """Видимая копия подписи запрещает выбор, даже если OCR ошибся в букве.

    Сравнение выполняется только между близкими по размеру вырезками.
    Высокое сходство имеет право лишь отменить решение.
    """

    def ink(box):
        l, t, r, b = box
        raw = gray[t:b, l:r]
        bg = int(np.median(np.r_[raw[0], raw[-1]]))
        delta = cv2.absdiff(raw, bg)
        if int(delta.max()) < 50:
            return None
        x, y, w, h = cv2.boundingRect(np.uint8(delta > delta.max() * 0.35))
        if w < 11 or h < 5:
            return None
        return cv2.resize(
            delta[y : y + h, x : x + w], (144, 28), interpolation=cv2.INTER_AREA
        )

    x, y, r, b = title
    ref = ink(title)
    if ref is None:
        return False
    canvas = cv2.copyMakeBorder(ref, 2, 2, 3, 3, cv2.BORDER_CONSTANT)
    for other in boxes:
        if other == title:
            continue
        l, t, end, d = other
        if abs((end - l) - (r - x)) > max(4, 0.08 * (r - x)):
            continue
        if abs((d - t) - (b - y)) > max(3, 0.14 * (b - y)):
            continue
        image = ink(other)
        if image is not None:
            score = cv2.matchTemplate(canvas, image, cv2.TM_CCOEFF_NORMED)
            if score.max() >= 0.91:
                return True
    return False


class Reader:
    def __init__(
        self,
        root=Path("models"),
        *,
        base=None,
        words=None,
        learned=True,
        selective=True,
        invoices=True,
    ):
        cv2.setNumThreads(1)
        self.labels = Words(words or root) if learned else None
        self.selective = selective
        self.invoices = invoices
        self.root = Path(root)
        self.base = (
            base
            if base is not None
            else Path("base")
            if Path("base").is_dir()
            else Path(".local/models")
        )
        self.extra = None

    # Для кассовой бумаги не нужны разметка монитора и три сети экрана.
    # При прямом захвате окна не создаём распознаватель его геометрии.
    @cached_property
    def numbers(self):
        return Numbers(self.root / "window_numbers.onnx")

    @cached_property
    def caption(self):
        return CaptionReader(self.root / "window_caption.onnx")

    @cached_property
    def table(self):
        return CaptionReader(self.root / "window_table.onnx")

    @cached_property
    def invoice(self):
        return CaptionReader(self.root / "receipt_invoice.onnx")

    @cached_property
    def panel(self):
        return WindowPanel(self.root)

    @cached_property
    def grid(self):
        from .receipt_grid import Intersections

        return Intersections(self.root / "receipt_grid.npz")

    def paddle(self):
        if self.extra is None:
            self.extra = OCR(self.base, threads=1)
        return self.extra

    def target(self, gray, boxes, query):
        candidates = [box for box in boxes if box[0] < gray.shape[1] * 0.9]
        if not candidates:
            return None, "absent"
        title = lexical(query)
        k = LABEL_KEYS.get(title) if self.labels else None
        scores = self.labels.read(gray, candidates) if k else [None] * len(candidates)
        first = self.caption._read(gray, candidates, lambda: False, height=21)
        # Первое чтение проходит по всем строкам, в том числе по конкурентам.
        # Для знакомых слов второе дорогое чтение нужно лишь при наличии
        # хотя бы слабого сигнала или короткой, сомнительной подписи.
        ids = [
            i
            for i, (word, p) in enumerate(first)
            if not k
            or not self.selective
            or scores[i, k] >= 0.003
            or lexical(word) == title
            or (p < 0.74 and len(word) <= len(query) + 2)
        ]
        if not ids:
            return None, "absent"
        second = self.table._read(
            gray, [candidates[i] for i in ids], lambda: False, height=23
        )
        found = []
        unclear = []
        for i, other in zip(ids, second, strict=True):
            box = candidates[i]
            verdict = decide_title(scores[i], (first[i], other), query)
            if (
                verdict == "no"
                and len(title) >= 4
                and any(
                    len(spelling := lexical(s)) in (len(title), len(title) + 1)
                    and spelling.startswith(title)
                    for s, p in (first[i], other)
                    if p >= 0.7
                )
            ):
                # В некоторых шрифтах двоеточие слипается в хвостовую
                # букву. Только повторное полное чтение без пары точек
                # может стать положительным, никогда один префикс.
                trimmed = colon(gray, box)
                if trimmed:
                    again = (
                        net._read(gray, [trimmed], lambda: False, height=h)[0]
                        for net, h in ((self.caption, 22), (self.table, 19))
                    )
                    if all(p >= 0.90 and lexical(s) == title for s, p in again):
                        verdict = "yes"
            if verdict == "yes":
                found.append(box)
            elif verdict == "maybe":
                unclear.append(box)
        if len(found) + len(unclear) > 1:
            return None, "duplicate"
        if len(found) == 1:
            return found[0], "found"
        if unclear:
            box = unclear[0]
            if k and scores[candidates.index(box), k] < 0.32:
                return None, "label"
            trimmed = colon(gray, box)
            if trimmed and k and scores[candidates.index(box), k] >= 0.85:
                check = [
                    net._read(gray, [trimmed], lambda: False, height=h)[0]
                    for net, h in ((self.caption, 22), (self.table, 19))
                ]
                if all(lexical(s) == lexical(query) and p >= 0.85 for s, p in check):
                    return box, "found"
            extra = self.paddle().read(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), [box])[0]
            if lexical(extra[0]) == lexical(query) and extra[1] >= 0.86:
                return box, "found"
            return None, "label"
        return None, "absent"

    def number(self, gray, box):
        primary = self.numbers.read(gray, [box], heights=(18, 20, 22, 24))[0]
        secondary = [
            r._read(gray, [box], lambda: False, height=h)[0]
            for r, h in [(self.caption, 22), (self.table, 19), (self.table, 24)]
        ]
        answer = consensus(primary, secondary)
        if answer is not None:
            value, unit = answer
            if not unit and contains_number(gray, box, value):
                return answer
            if unit and sum(parse(t) == answer for t, p in secondary if p >= 0.86) >= 2:
                core = number_part(gray, box, 1)
                if core and contains_number(gray, core, value):
                    return answer
        rubles = Counter(
            parse(t)
            for t, p in secondary
            if p >= 0.86 and re.search("руб[.,]?$", t.lower()) and parse(t) is not None
        )
        full = spelled_amount(secondary)
        if rubles:
            best, count = rubles.most_common(1)[0]
            if count < 2 or (full and full != best):
                return None
            full = best
        if full is not None:
            core = number_part(gray, box)
            if not core or not contains_number(gray, core, full[0]):
                return None
            numbers = self.numbers.read(gray, [core], heights=(18, 20, 22, 24))[0]
            plain = [
                r._read(gray, [core], lambda: False, height=h)[0]
                for r, h in [(self.caption, 22), (self.table, 19), (self.table, 24)]
            ]
            if consensus(numbers, plain) == (full[0], ""):
                return full
        return None

    def first_read(self, gray, boxes, attached, query):
        label, reason = self.target(gray, boxes, query)
        if not label:
            return Reading(reason)
        if repeated_ink(gray, label, boxes):
            return Reading("duplicate")
        right = neighbors(label, boxes)
        if len(right) != 1:
            return Reading("several_numbers")
        box = right[0]
        if label in attached:
            if box != attached[label]:
                return Reading("several_numbers")
            pair = [
                net._read(gray, [label], lambda: False, height=h)[0]
                for net, h in ((self.caption, 22), (self.table, 23))
            ]
            if not all(p >= 0.88 and lexical(s) == lexical(query) for s, p in pair):
                return Reading("label")
        answer = self.number(gray, box)
        if answer is None:
            return Reading("number")
        return Reading("read", *answer, label, box)

    def analyse(self, screen, query, *, photo=False):
        gray = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)
        boxes, attached = divide(gray, components(gray))
        result = self.first_read(gray, boxes, attached, query)
        if (
            self.invoices
            and not photo
            and result.reason in ("absent", "label", "number")
        ):
            from .receipt_invoice import locate

            return locate(self, None, gray, boxes, query, result)
        return result

    def scan(self, frame, query, *, photo=False, code=None):
        result, screen, _ = self.observation(frame, query, photo=photo, code=code)
        return result, screen

    def observation(self, frame, query, *, photo=False, code=None):
        scratch = within(frame)
        inv = None
        if photo:
            q = self.panel.find(scratch)
            if q is None:
                return Reading("geometry"), scratch, None
            scratch, inv = rectify(scratch, q, 1440)
        if code is None:
            result = self.analyse(scratch, query, photo=photo)
        else:
            from .receipt_grid import locate

            result = locate(
                self, cv2.cvtColor(scratch, cv2.COLOR_BGR2GRAY), query, code
            )
        box = None
        if result.number:
            scale = list(scratch.shape[1::-1]) * 2
            crop = np.array(result.number) / scale
            mapped = photo_box(inv, crop) if inv is not None else crop
            box = tuple(
                float(c) for c in np.array(mapped) * (list(frame.shape[1::-1]) * 2)
            )
        return result, scratch, box


def consensus(numeric, words):
    """Обе сети читают независимо, в том числе знак и валюту."""

    def votes(reads):
        return Counter(
            value for s, p in reads if p >= 0.73 and (value := parse(s)) is not None
        )

    a, b = votes(numeric), votes(words)
    if len(a) != 1 or len(b) != 1 or set(a) != set(b):
        return None
    winner = next(iter(a))
    if a[winner] < 2 or b[winner] < 1:
        return None
    if not all(
        any(parse(s) == winner and p >= 0.86 for s, p in seq)
        for seq in (numeric, words)
    ):
        return None
    if any(parse(s) not in (None, winner) and p >= 0.61 for s, p in (*numeric, *words)):
        return None
    return winner
