"""Поиск одной кассовой строки. Подсказок о продавце, месте и числе нет."""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np

from .proof import cents
from .receipt_scan import Reading, lexical, within
from .thermal import Thermal

TOTAL = ("ИТОГ", "ИТОГО")
NORMAL = tuple(map(lexical, TOTAL))
SIZES = ((18, 1.0), (20, 1.0), (22, 1.04), (24, 1.12), (23, 0.86))


def money(text):
    """Признаём ведущий знак равенства, не превращая минус в плюс."""
    if m := re.fullmatch(r"(?:= ?)?([0-9]{1,9}[.,][0-9]{2})", text):
        return cents(m[1])
    return None


def options(gray, boxes):
    return [
        (x, t, r, b)
        for x, t, r, b in boxes
        if b - t >= 11 and 0.78 <= (r - x) / (b - t) <= 4.9 and x < gray.shape[1] * 0.79
    ]


def confirm(reader, screen, gray, proposals, probabilities):
    """Второй проход только по вероятным подписям. Не выбирать лучшую из двух."""
    if not proposals:
        return None, "absent"
    first = reader.thermal.read(gray, proposals)
    possible = [
        k
        for k, replies in enumerate(first)
        if max(probabilities[k, 1:3]) >= 0.18
        or any(text in TOTAL and score >= 0.28 for text, score in replies)
    ]
    if not possible:
        return None, "absent"
    if len(possible) > 10:
        return None, "duplicate"
    boxes = [proposals[k] for k in possible]
    secondary = reader.paddle().read(screen, boxes)
    seen = reader.thermal.read(gray, boxes, sizes=SIZES)
    real = []
    for k, (word, prob), reads in zip(possible, secondary, seen, strict=True):
        box = proposals[k]
        label = lexical(word)
        matches = label in NORMAL and prob >= 0.46
        thermal_votes = sum(text in TOTAL and score >= 0.64 for text, score in reads)
        named = max(probabilities[k, 1:3])
        if not matches and not (thermal_votes >= 3 and named >= 0.65):
            continue
        # Сильная одноимённая строка остаётся помехой, даже если второе
        # чтение не подтвердило все её буквы.
        # У узкой термопечати PP-OCR иногда видит заголовок как фрагмент
        # из двух букв. Для такого случая нужны независимое подтверждение
        # классификатором и устойчивый ответ CTC на четырёх масштабах.
        stable = max(
            sum(text == expected and score >= 0.88 for text, score in reads)
            for expected in TOTAL
        )
        short = (
            named >= 0.84
            and stable >= 4
            and len(label) <= 5
            and prob < 0.78
            and not any(c.isdigit() for c in word)
        )
        confident = short or (matches and (thermal_votes >= 2 or named >= 0.78))
        real.append((box, confident))
    if len(real) != 1:
        return None, ("duplicate" if real else "label")
    return (real[0][0], "read") if real[0][1] else (None, "label")


def nearby(anchor, boxes):
    _left, top, right, bottom = anchor
    height = bottom - top
    result = []
    for box in boxes:
        x, y, r, b = box
        if x < right or r <= x or b <= y:
            continue
        if not 0.42 <= (b - y) / height <= 2.15:
            continue
        if not 0.84 <= (r - x) / (b - y) <= 10.0:
            continue
        if abs((y + b) - (top + bottom)) > 1.24 * min(b - y, height) and abs(
            b - bottom
        ) > 0.42 * min(b - y, height):
            continue
        result.append(box)
    return result


def single_field(area):
    """Стыкуем максимум две половины одного числа у общей базовой линии."""
    if len(area) == 1:
        return area[0]
    if len(area) != 2:
        return None
    (l, t, r, b), (x, y, u, v) = sorted(area)
    h, k = b - t, v - y
    if (
        min(h, k) < 10
        or min(h, k) < 0.57 * max(h, k)
        or abs((b + t) - (y + v)) > 0.55 * min(h, k)
        or not -0.86 * min(h, k) <= x - r <= 0.51 * min(h, k)
        or u - x > 3.15 * k
        or u - r < 0.38 * k
        or x - l < 0.38 * h
        or u - l > 8.4 * max(h, k)
    ):
        return None
    return l, min(t, y), u, max(b, v)


def ink_box(gray, box):
    """Уточнение отступов по главной строке. Не обрезаем левый знак."""
    x, y, r, b = box
    data = gray[y:b, x:r]
    low, high = np.percentile(data, (7, 80))
    if high - low < 46:
        return None
    mask = data < high * 0.58 + low * 0.42
    lines = np.flatnonzero(mask.sum(1) >= max(1, (r - x) * 0.042))
    if not lines.size:
        return None
    spans = np.split(lines, np.flatnonzero(np.diff(lines) > 2) + 1)
    span = max(spans, key=lambda z: len(z) - 0.56 * abs(float(z.mean()) - (b - y) / 2))
    h = int(span[-1] - span[0] + 1)
    if h < 9 or h < 0.36 * (b - y):
        return None
    pad = max(2, round(h * 0.16))
    return (
        x,
        max(0, y + int(span[0]) - pad),
        r,
        min(gray.shape[0], y + int(span[-1]) + 1 + pad),
    )


def variants(gray, box):
    x, t, r, b = box
    h, w = gray.shape
    pad = max(1, (b - t) // 16)
    boxes = [
        box,
        (max(0, x - pad), max(0, t - pad), min(w, r + pad), min(h, b + pad)),
    ]
    fine = ink_box(gray, box)
    if fine is not None:
        boxes.append(fine)
    return list(dict.fromkeys(boxes))


def agree(thermal, printed):
    strong = [
        (t, score) for t, score in thermal if score >= 0.78 and money(t) is not None
    ]
    values = {money(t) for t, _ in strong}
    if len(values) != 1 or len(strong) < 2:
        return None
    answer = values.pop()
    if max(p for t, p in strong) < 0.91:
        return None
    if any(p > 0.62 and t.startswith(("-", "+")) for t, p in thermal):
        return None
    if any(p > 0.62 and money(t) not in (None, answer) for t, p in thermal):
        return None
    if not any(money(s) == answer and p > 0.85 for s, p in printed):
        return None
    if any(
        p > 0.60 and (s.startswith(("-", "+")) or money(s) not in (None, answer))
        for s, p in printed
    ):
        return None
    return answer


def conflicting_repetition(reader, screen, gray, boxes, anchor, amount):
    """Две разные строки подтверждают другую сумму, целевая нигде не повторена.

    Это только повод отказаться. Суммы соседних строк нельзя возвращать
    пользователю вместо числа напротив подписи «ИТОГ».
    """
    _, top, _, bottom = anchor

    def distance(b):
        return abs(b[1] + b[3] - top - bottom)

    candidates = sorted(
        (
            b
            for b in boxes
            if distance(b) > 1.64 * (bottom - top)
            and b[0] > 0.34 * gray.shape[1]
            and b[2] - b[0] > 1.2 * (b[3] - b[1])
        ),
        key=distance,
    )[:24]
    if len(candidates) < 2:
        return False
    pp = reader.paddle().read(screen, candidates)
    ctc = reader.thermal.read(gray, candidates)
    repeated = {}
    for box, first, others in zip(candidates, pp, ctc, strict=True):
        values = {
            money(text)
            for text, score in [first, *others]
            if score > 0.68 and money(text) is not None
        }
        if len(values) != 1:
            continue
        value = values.pop()
        y = (box[1] + box[3]) / 2
        rows = repeated.setdefault(value, [])
        if all(abs(y - center) > 0.72 * (box[3] - box[1]) for center in rows):
            rows.append(y)
    return amount not in repeated and any(len(rows) >= 2 for rows in repeated.values())


def fields(reader, frame):
    """Общий для всех вариантов детектор. Границы берутся только с кадра."""
    screen = within(frame)
    gray = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)
    boxes = reader.paddle().detect(screen, side=1024)
    if not 2 <= len(boxes) <= 180:
        return screen, gray, (), (), None
    proposals = tuple(options(gray, boxes))
    scores = reader.labels.read(gray, proposals) if proposals else None
    return screen, gray, tuple(boxes), proposals, scores


def total(reader, frame, *, model=None):
    """Полный чек в обычной ориентации. Любая неоднозначность → остановка."""
    if not hasattr(reader, "thermal"):
        reader.thermal = Thermal(model or Path("models/receipt_thermal.onnx"))
    return read_fields(reader, *fields(reader, frame))


def read_fields(reader, screen, gray, boxes, proposals, scores):
    label, status = confirm(reader, screen, gray, proposals, scores)
    if label is None:
        return Reading(status), screen
    area = nearby(label, boxes)
    box = single_field(area)
    if box is None:
        return Reading("several_numbers"), screen
    if len(area) > 1:
        halves = reader.paddle().read(screen, area)
        parts = reader.thermal.read(gray, area, sizes=SIZES)
        # Готовое число с десятичной частью не может быть частью другого.
        for first, group in zip(halves, parts, strict=True):
            if any(
                p >= 0.58 and (money(t) is not None or t.startswith(("-", "+")))
                for t, p in [first, *group]
            ):
                return Reading("several_numbers"), screen
    candidates = variants(gray, box)
    printed = reader.paddle().read(screen, candidates)
    groups = reader.thermal.read(gray, candidates, sizes=SIZES)
    reads = groups[0]
    answer = agree(reads, printed)
    if answer is None:
        all_reads = [pair for group in groups for pair in group]
        second = agree(all_reads, printed)
        if (
            second is not None
            and sum(money(t) == second and p >= 0.82 for t, p in all_reads) >= 4
        ):
            answer = second
    if answer is None:
        return Reading("number"), screen
    if conflicting_repetition(reader, screen, gray, boxes, box, answer):
        return Reading("conflict"), screen
    return Reading("read", answer, "", label, box), screen
