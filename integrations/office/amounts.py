"""Повторное чтение чисел рядом с флажками. Только входные пиксели.

Отдельная колонка чисел, в ней нет текста, дат, единиц и сокращений.
На вход не поступают названия, высота шрифта и границы колонок.
"""

import re
from collections import Counter
from dataclasses import dataclass, replace

import cv2
import numpy as np

from shira.quick_ocr import prepare
from shira.window_units import SYMBOLS, decode

from .totals import amount_unit

ALLOWED = "0123456789"
FREE = tuple(1 + i for i, ch in enumerate(SYMBOLS) if ch not in ALLOWED)
FAST = (18, 20, 22)
EXTRA = (15, 17, 19, 21, 23, 24)
WHOLE = re.compile(r"(?:0|[1-9][0-9]{0,12})")


@dataclass(frozen=True)
class Amount:
    text: str
    score: float
    votes: int
    seen: int


def bounds(gray, row):
    """Последняя группа чернил в той же строке после явного разрыва."""
    height, width = gray.shape
    if not row.bounds:
        return None
    side = row.bounds[3] - row.bounds[1]
    left = row.bounds[2] + 1
    top = max(0, row.y - round(side * 1.25))
    stop = min(height, row.y + round(side * 1.25))
    strip = gray[top:stop, left:]
    if min(strip.shape) < 10:
        return None
    local = cv2.boxFilter(strip, -1, (15, 15))
    ink = cv2.absdiff(strip, local) > 56
    ink[ink.mean(axis=1) > 0.6] = 0
    cols = np.flatnonzero(ink.any(0))
    chunks = np.split(cols, np.flatnonzero(np.diff(cols) > max(10, side)) + 1)
    regions = []
    for chunk in chunks:
        if len(chunk) < 3:
            continue
        a, r = int(chunk[0]), int(chunk[-1]) + 1
        rows = np.flatnonzero(ink[:, a:r].any(1))
        if len(rows) < 4:
            continue
        t, b = int(rows[0]), int(rows[-1]) + 1
        regions.append((a + left - 2, top + t - 2, r + left + 2, top + b + 2))
    if len(regions) < 2:
        return None
    a, t, r, b = regions[-1]
    if not (
        0 <= a < r <= width
        and 0 <= t < b <= height
        and r - a <= 280
        and b - t <= 72
        and a - regions[-2][2] >= 2 * side
    ):
        return None
    return a, t, r, b


def read_batch(net, gray, points, height):
    """Маска символов действует только в явной колонке целых чисел.

    Одновременно смотрим на свободное чтение без маски. Посторонние слова
    нельзя принудительно интерпретировать как цифровые данные.
    """
    images = [prepare(gray, box, height, 220) for box in points]
    count = len(images)
    width = max((x.shape[1] for x in images if x is not None), default=8)
    batch = np.zeros((count, 1, 32, 16 * ((width + 25) // 16)), "f")
    for i, img in enumerate(images):
        if img is not None:
            h, w = img.shape
            y = (32 - h) // 2
            batch[i, 0, y : y + h, 5 : 5 + w] = img / 255
    logits = net.run(None, {"ink": batch})[0]
    free = decode(logits)
    logits[:, :, FREE] = -100
    forced = decode(logits)
    out = []
    for (raw, _), (text, prob) in zip(free, forced, strict=True):
        # В мелком печатном шрифте модель путает 6 с кириллической б.
        # Подмена возможна лишь при согласии нейронных чтений того же глифа.
        if not WHOLE.fullmatch(text) or raw.replace("б", "6") != text:
            out.append(None)
            continue
        out.append((text, prob))
    return out


def vote(values):
    scores = Counter(t[0] for t in values if t and t[1] >= 0.80)
    if not scores:
        return None
    winner, n = scores.most_common(1)[0]
    required = 3 if len(values) == 3 else 6
    if n < required:
        return None
    score = float(np.median([v for word, v in filter(None, values) if word == winner]))
    if score < 0.91:
        return None
    return Amount(winner, score, n, len(values))


def read(net, gray, boxes):
    if not 1 <= len(boxes) <= 40:
        return []
    results = [None] * len(boxes)
    ids = [i for i, box in enumerate(boxes) if box]
    if not ids:
        return results
    views = [[] for _ in boxes]
    for heights in (FAST, EXTRA):
        for h in heights:
            for a in range(0, len(ids), 12):
                group = ids[a : a + 12]
                data = read_batch(net, gray, [boxes[i] for i in group], h)
                for i, result in zip(group, data, strict=True):
                    views[i].append(result)
        for i in ids:
            results[i] = vote(views[i])
        ids = [i for i in ids if results[i] is None]
        if not ids:
            break
    return results


SCRIPT = re.compile(
    r"итоги\s+([₽€$]|шт\.?)\s+"
    r"(?:(больше|меньше|выше|ниже|не меньше|не больше|ровно)\s+"
    r"([-−+]?(?:[0-9]{1,13}|[0-9]{1,3}(?: [0-9]{3}){1,4})(?:[.,][0-9]{1,2})?)"
    r"|(наибольшие|наименьшие)\s+([1-9]|10))"
)
DECIMAL = re.compile(r"([+-]?)([0-9]{1,13})(?:[.,]([0-9]{1,2}))?")


def pennies(text):
    m = DECIMAL.fullmatch(text.replace("−", "-").replace(" ", ""))
    if not m:
        raise ValueError("Неверное число")
    return (-1 if m[1] == "-" else 1) * (
        int(m[2]) * 100 + int((m[3] or "").ljust(2, "0"))
    )


@dataclass(frozen=True)
class Query:
    unit: str
    relation: str
    target: int

    def select(self, values):
        if self.relation in ("наибольшие", "наименьшие"):
            n = self.target
            if len(values) < n:
                return []
            order = sorted(
                range(len(values)),
                key=values.__getitem__,
                reverse=self.relation == "наибольшие",
            )
            if len(values) > n and values[order[n - 1]] == values[order[n]]:
                return []
            return sorted(order[:n])
        op = {
            "больше": int.__gt__,
            "выше": int.__gt__,
            "меньше": int.__lt__,
            "ниже": int.__lt__,
            "не больше": int.__le__,
            "не меньше": int.__ge__,
            "ровно": int.__eq__,
        }[self.relation]
        return [j for j, v in enumerate(values) if op(v, self.target)]


def parse(text):
    command = " ".join(text.casefold().split()).rstrip("!?.")
    match = SCRIPT.fullmatch(command)
    if not match:
        return None
    unit = match[1].rstrip(".")
    if match[4]:
        return Query(unit, match[4], int(match[5]))
    try:
        value = pennies(match[3])
    except ValueError:
        return None
    if unit == "шт" and value % 100:
        return None
    return Query(unit, match[2], value)


def total_bounds(frame, row, *, whole=False):
    """Цвет заголовка и числа различается. Координат столбцов у модели нет."""
    if not row.bounds:
        return None
    left = row.bounds[2] + 1
    side = row.bounds[3] - row.bounds[1]
    top = max(0, row.y - round(side * 1.1))
    stop = min(frame.shape[0], row.y + round(side * 1.1))
    strip = frame[top:stop, left:]
    if min(strip.shape[:2]) < 8:
        return None
    green = strip[:, :, 1].astype("i2") - strip[:, :, 2]
    mask = (green > 57) & (strip[:, :, 1] >= 131) & (strip[:, :, 0] > strip[:, :, 2])
    columns = np.flatnonzero(mask.any(0))
    if len(columns) < (3 if whole else 8):
        return None
    # Пробел тысяч и знак минуса нельзя отделять от числа. Если разрыв
    # между статусом и цифрами слишком мал, возвращаем отказ по OCR.
    gaps = np.flatnonzero(np.diff(columns) > max(8, side * 0.68))
    segment = columns[(gaps[-1] + 1 if len(gaps) else 0) :]
    a, r = int(segment[0]), int(segment[-1]) + 1
    yy = np.flatnonzero(mask[:, a:r].any(1))
    if len(yy) < 6 or not (3 if whole else 12) <= r - a <= 280:
        return None
    # Нормируем освещённость в переданном фрагменте. Попадающие по краям
    # буквы другой колонки не добавляют разрядов.
    t = max(0, top + int(yy[0]) - 3)
    b = min(frame.shape[0], top + int(yy[-1]) + 4)
    return (max(0, left + a - 3), t, min(frame.shape[1], left + r + 3), b)


def decimals(raw):
    if not re.fullmatch(
        r"[−-]?(?:0|[1-9][0-9]{0,12}|[1-9][0-9]{0,2}(?: [0-9]{3}){1,4})[.,][0-9]{2}",
        raw,
    ):
        return None
    try:
        return pennies(raw)
    except ValueError:
        return None


def signed_box(plane, box):
    """Дефис перед числом рисуется коротким горизонтальным штрихом.

    Проверяем отделённый пробелом минус до CTC. В OCR передаём только
    модуль, чтобы потеря одного знака нейросетью не меняла выбор строки.
    """
    x0, y0, x1, y1 = box
    ink = plane[y0:y1, x0:x1]
    patch = ink > 110
    if np.count_nonzero(patch) < 8:
        return None
    _, _, stats, _ = cv2.connectedComponentsWithStats(
        patch.astype("uint8"), connectivity=4
    )
    x, y, width, height, _ = min(stats[1:], key=lambda s: s[0])
    h = len(np.flatnonzero(patch.any(1)))
    if height >= h * 0.64:
        # В плотном жирном шрифте полутон может соединить минус с 4,
        # 6 или 8. Проверяем первую черту на исходном и сильном пороге.
        # Горизонталь внутри цифры не должна отрезать её левую часть.
        side = max(3, round(h * 0.29))
        first = patch[:, x : x + side]
        yy = np.flatnonzero(first.any(1))
        if (
            len(yy) == 0
            or yy[-1] - yy[0] + 1 > max(3, h * 0.3)
            or not 0.39 <= ((yy[0] + yy[-1] + 1) / 2) / patch.shape[0] <= 0.70
            or not first.all(1).any()
        ):
            return 1, box
        for level in (148, 174, 202, 222, 234):
            _, _, strong, _ = cv2.connectedComponentsWithStats(
                (ink > level).astype("uint8"), connectivity=4
            )
            if len(strong) <= 1:
                break
            l, t, w, ht, _ = min(strong[1:], key=lambda s: s[0])
            if (
                abs(l - x) <= 1
                and ht <= h * 0.3
                and side - 1 <= w <= 0.55 * h
                and yy[0] <= t
                and t + ht - 1 <= yy[-1]
            ):
                break
        else:
            return None
        if len(strong) <= 1:
            return None
        # Восстанавливаем исходный край без тонкой перемычки с цифрой.
        cut = l + w
        while (
            cut < ink.shape[1]
            and cut - x < h * 0.5
            and patch[:, cut].any()
            and patch[:, cut].sum() == patch[yy[0] : yy[-1] + 1, cut].sum()
        ):
            cut += 1
        return -1, (int(x0 + cut), y0, x1, y1)
    if (
        width < max(3, h * 0.23)
        or width > h
        or height > h * 0.3
        or not 0.30 <= (y + height / 2) / patch.shape[0] <= 0.74
        or not np.any(patch[:, x : x + width].mean(1) >= 0.8)
    ):
        return None
    return -1, (int(x0 + x + width), y0, x1, y1)


def read_totals(reader, frame, boxes, *, whole=None):
    if not 1 <= len(boxes) <= 40 or any(b is None for b in boxes):
        return []
    green = cv2.subtract(frame[:, :, 1], frame[:, :, 2])
    plane = cv2.convertScaleAbs(green, alpha=2.05)
    signed = [signed_box(plane, b) for b in boxes]
    if None in signed:
        return []
    signs, digits = zip(*signed, strict=True)
    if whole is not None:
        from .counts import read as quantities

        data = quantities(reader.net, whole, plane, digits)
        if not data or any(n is None for n in data):
            return []
        return [
            (int(n.text) * s * 100, n.score) for s, n in zip(signs, data, strict=True)
        ]
    estimates = [[] for _ in boxes]
    for height in (20, 22, 24):
        data = reader._read(plane, digits, lambda: False, height=height)
        for i, (word, score) in enumerate(data):
            value = decimals(word)
            if value is not None and value >= 0 and score >= 0.86:
                estimates[i].append((value * signs[i], score))
    result = []
    for row in estimates:
        counts = Counter(v for v, _ in row)
        if len(counts) != 1 or len(row) < 2:
            return []
        result.append((row[0][0], float(min(p for _, p in row))))
    return result


def resolve_symbol(model, frame, candidates):
    """Подтверждение знака рубля или отделённого пробелом «шт».

    Подтверждаем тот же текст с конечной единицей на трёх проекциях штрихов.
    Сравниваем с распознанной подписью, без словаря и названий из файла.
    """
    from shira.window_address import _reading_box
    from shira.window_box import Box

    pending = [
        i
        for i, c in enumerate(candidates)
        if c.bounds and re.search(r"(?:[ ,][рp]|[а-я]шт\.?)$", c.label)
    ]
    if not pending:
        return candidates
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    boxes = []
    for i in pending:
        row = candidates[i]
        mark = Box(*row.bounds, "check", row.checked, row.confidence)
        box = _reading_box(gray, mark, frame)
        if not box:
            return candidates
        boxes.append(box)
    values = [
        model.address.ocr._read(gray, boxes, lambda: False, height=h)
        for h in (21, 23, 24, 25, 26, 27, 28)
    ]
    resolved = list(candidates)
    for i, views in zip(pending, zip(*values, strict=True), strict=True):
        row = candidates[i]
        if row.label.rstrip(".").endswith("шт"):
            label = row.label.rstrip(".")[:-2] + " шт"
            votes = [p for word, p in views if word.rstrip(".") == label and p >= 0.82]
        else:
            label = row.label[:-1] + "₽"
            votes = [p for word, p in views[:5] if word == label and p >= 0.82]
        if len(votes) >= 3:
            resolved[i] = replace(
                row, label=label, confidence=min(row.confidence, *votes)
            )
    return resolved


def choose(model, frame, command):
    """Вернуть полное чтение ведомости для проверки выбора вызывающей стороной."""
    query = parse(command)
    if query is None:
        return {"reason": "amount_query", "hits": []}
    if model.address is None:
        return {"reason": "amount_incomplete", "hits": []}
    candidates = model.scan(frame)
    if len(candidates) <= 40:
        candidates = resolve_symbol(model, frame, candidates)
    if not 1 <= len(candidates) <= 40 or any(
        c.checked or c.confidence < 0.82 or amount_unit(c.label) != query.unit
        for c in candidates
    ):
        return {"reason": "amount_incomplete", "hits": []}
    whole = None
    if query.unit == "шт":
        from .digits import Digits

        if getattr(model, "digits", None) is None:
            model.digits = Digits(model.root / "office_digits.npz")
        whole = model.digits
    boxes = [total_bounds(frame, c, whole=whole is not None) for c in candidates]
    data = read_totals(model.address.ocr, frame, boxes, whole=whole)
    if not data or query.unit == "шт" and any(v % 100 for v, _ in data):
        return {"reason": "amount_incomplete", "hits": []}
    chosen = query.select([v for v, _ in data])
    if not 1 <= len(chosen) <= 10:
        return {"reason": "amount_empty", "hits": []}
    return {
        "reason": "amount_ok",
        "hits": [
            {
                "x": c.x,
                "y": c.y,
                "label": c.label,
                "unit": query.unit,
                "score": round(min(p, c.confidence), 4),
                "value": value,
                "selected": i in chosen,
            }
            for i, (c, (value, p)) in enumerate(zip(candidates, data, strict=True))
        ],
    }
