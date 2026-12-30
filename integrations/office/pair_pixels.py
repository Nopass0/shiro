"""Суммы по видимой таблице Calc или Writer в своей копии отчёта.

На вход не поступают исходные суммы, названия, количество строк, окно и пути.
Привязка к таблице отдельно проверяется при возврате в приложение.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from shira.window_numbers import Numbers

from .proof import Uncertain, cell, cents, need


def spans(condition):
    points = np.flatnonzero(condition)
    return [
        (int(chunk[0]), int(chunk[-1]) + 1)
        for chunk in np.split(points, np.flatnonzero(np.diff(points) > 1) + 1)
        if chunk.size
    ]


def edges(condition, width=4):
    return [(l + r - 1) // 2 for l, r in spans(condition) if r - l <= width]


@dataclass(frozen=True)
class Table:
    app: str
    header: tuple[int, int, int, int]
    rows: tuple[tuple[tuple[int, int, int, int], ...], ...]


def heading(frame):
    need(
        isinstance(frame, np.ndarray)
        and frame.dtype == np.uint8
        and frame.ndim == 3
        and frame.shape[2] == 3
        and frame.shape[0] * frame.shape[1] <= 10_000_000
    )
    h, w = frame.shape[:2]
    need(500 <= w <= 4608 and 300 <= h <= 2400)
    fill = cv2.inRange(frame, (64, 47, 0), (126, 99, 50))
    lines = spans(np.count_nonzero(fill, axis=1) > min(180, w * 0.21))
    bands = [(a, b) for a, b in lines if 13 <= b - a <= 110]
    need(len(bands) == 1)
    a, b = bands[0]
    chunks = spans(np.count_nonzero(fill[a:b], axis=0) > 0.08 * (b - a))
    need(chunks)
    l, r = chunks[0][0], chunks[-1][1]
    need(r - l >= 385 and b + 48 < h)
    return (l, a, r, b), chunks


def writer(gray, header, chunks):
    l, top, r, bottom = header
    dy = bottom - top
    need(len(chunks) == 4 and all(0 < j[0] - i[1] <= 5 for i, j in pairwise(chunks)))
    x = [l, *[(a[1] + b[0]) // 2 for a, b in pairwise(chunks)], r]
    need(min(np.diff(x)) >= 55)
    source = gray[bottom - 3 :, l:r]
    borders = cv2.inRange(source, 191, 241)
    y = edges(np.count_nonzero(borders, axis=1) > 0.82 * (r - l))
    need(len(y) >= 2 and y[0] <= 7)
    rows = []
    for a, b in pairwise(y):
        if b - a > 3 * dy or b - a < 0.7 * dy:
            break
        start, end = bottom - 3 + a, bottom - 3 + b
        cuts = tuple((u + 2, start + 2, v - 2, end - 1) for u, v in pairwise(x))
        need(np.count_nonzero(gray[start + 3 : end - 2, l + 4 : x[1] - 3] < 173) >= 9)
        rows.append(cuts)
    need(1 <= len(rows) <= 40)
    return Table("Writer", header, tuple(rows))


def calc(gray, header):
    l, top, r, bottom = header
    dy = bottom - top
    region = gray[bottom : min(len(gray), bottom + max(260, dy * 10)), l : r + 4]
    mid = cv2.inRange(region, 131, 240)
    vertical = edges(np.count_nonzero(mid, axis=0) > 0.69 * len(mid))
    xs = [l, *(v + l for v in vertical if v >= 15)]
    need(len(xs) == 7 and abs(xs[-1] - r) < 6 and min(np.diff(xs)) >= 40)
    # Первые две колонки — имя и подпись результата. Последняя — счётчик.
    need(np.ptp(np.diff(xs[2:6])) < 8)
    # Синяя рамка выбора в первой ячейке перекрывает первую линию
    # сетки при широком названии. Смотрим только правее имени.
    start = xs[1] - l + 4
    horizontal = edges(
        np.count_nonzero(mid[:, start : r - l], axis=1) > 0.87 * (r - l - start)
    )
    ys = [bottom - 1, *(v + bottom for v in horizontal if v > 6)]
    rows = []
    for a, b in pairwise(ys):
        if not dy * 0.52 < b - a < dy * 1.16:
            break
        if np.count_nonzero(gray[a + 3 : b - 2, xs[2] + 5 : xs[-1] - 1] < 174) < 12:
            break
        boxes = [(u + 1, a + 3, v, b - 1) for u, v in pairwise(xs)]
        rows.append((boxes[0], *boxes[2:5]))
    need(1 <= len(rows) <= 40)
    return Table("Calc", header, tuple(rows))


def locate(frame, kind):
    header, chunks = heading(frame)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    need(kind in {"Calc", "Writer"})
    if kind == "Writer":
        return writer(gray, header, chunks)
    return calc(gray, header)


@dataclass(frozen=True)
class GlyphRun:
    sign: int
    area: tuple[int, int, int, int] | None
    glyphs: tuple[np.ndarray, ...] = ()


def blocks(ink, limit):
    rows = []
    occupied = ink >= limit
    for l, r in spans(occupied.any(axis=0)):
        ys = np.flatnonzero(occupied[:, l:r].any(axis=1))
        rows.append((l, int(ys[0]), r, int(ys[-1]) + 1))
    return rows


def shape(box):
    x, y, r, b = box
    return r - x, b - y


def separate(ink, blocks, limit):
    """При касании двух символов сохраняем только разрез с узким просветом."""
    pieces = []
    for x, y, r, b in blocks:
        tile = ink[y:b, x:r]
        height, width = tile.shape
        if height >= 7 and height < width <= 1.9 * height:
            low = round(0.33 * width)
            center = tile[:, low : width - low].sum(0)
            at = int(center.argmin()) + low
            if (
                tile[:, at].max() <= 175
                and center.min() < 0.36 * np.median(tile.sum(0))
                and np.count_nonzero(tile[:, at] > limit) <= 2
            ):
                for start, end in ((x, x + at), (x + at + 1, r)):
                    ys, xs = np.nonzero(ink[y:b, start:end] >= limit)
                    need(xs.size > 0)
                    pieces.append(
                        (
                            start + int(xs.min()),
                            y + int(ys.min()),
                            start + int(xs.max()) + 1,
                            y + int(ys.max()) + 1,
                        )
                    )
                continue
        pieces.append((x, y, r, b))
    return pieces


def joined(ink, boxes, limit):
    """Разделяем касающиеся знаки, не удаляя граничные пиксели.

    У пары цифр со штрихом на одной высоте нет чистой вертикальной
    полосы. Ищем слабую связь между колонками в центре двойной ячейки.
    Минус тоже может касаться соседней цифры. Он должен пройти все
    обычные проверки положения и формы отдельным контуром.
    """
    pieces = []
    for x, y, r, b in boxes:
        tile = ink[y:b, x:r]
        height, width = tile.shape
        if height < 7 or width <= height:
            pieces.append((x, y, r, b))
            continue
        need(1.2 * height <= width <= 1.8 * height)
        low = round(0.44 * width)
        options = []
        for col in range(low, width - low + 1):
            left, right = tile[:, col - 1], tile[:, col]
            link = np.minimum(left, right)
            if np.count_nonzero(link >= limit) <= 2 and link.sum() <= 34 * height:
                options.append(
                    (int(link.sum()) * 8 + int(left.sum() + right.sum()), col)
                )
        need(options)
        _, col = min(options)
        for start, end in ((x, x + col), (x + col, r)):
            ys, xs = np.nonzero(ink[y:b, start:end] >= limit)
            need(xs.size > 0)
            pieces.append(
                (
                    start + int(xs.min()),
                    y + int(ys.min()),
                    start + int(xs.max()) + 1,
                    y + int(ys.max()) + 1,
                )
            )
    return pieces


def parse(ink, boxes, l, t, red, calc):
    """Знак проверяется по контуру до OCR цифр. Скобки допустимы лишь парой."""

    need(4 <= len(boxes) <= 22)
    first, last = boxes[0], boxes[-1]
    digit = shape(boxes[-2] if red else last)[1]
    need(7 <= digit <= 50)
    sign = 1
    w, h = shape(first)
    if red:
        need(calc and len(boxes) >= 6)
        for mark in (first, last):
            w, h = shape(mark)
            need(0.10 * digit <= w <= 0.56 * digit and 1.09 * digit <= h <= 1.8 * digit)
        sign = -1
        boxes = boxes[1:-1]
    elif h <= 0.32 * digit:
        need(
            not calc
            and w >= 0.39 * digit
            and w <= digit
            and abs((first[3] + first[1]) - (last[3] + last[1])) < 0.42 * digit
        )
        sign = -1
        boxes = boxes[1:]
    need(len(boxes) >= 4)
    last = boxes[-1]
    sep = boxes[-3]
    need(
        shape(sep)[0] < digit * 0.52
        and shape(sep)[1] <= digit * 0.56
        and sep[1] >= last[1] + digit * 0.5
        and sep[3] <= last[3] + 0.40 * digit
    )
    glyphs = []
    groups = []
    for i, box in enumerate(boxes):
        x, y, r, b = box
        w, h = shape(box)
        if box == sep:
            continue
        if h < 0.58 * digit:
            # Разделитель тысяч допустим только перед очередной тройкой.
            need(
                i > 0
                and i < len(boxes) - 3
                and (len(boxes) - 4 - i) % 4 == 3
                and w < 0.52 * digit
                and y >= last[1] + digit * 0.5
                and b <= last[3] + 0.40 * digit
            )
            groups.append(i)
            continue
        need(
            0.2 * digit <= w <= 0.96 * digit
            and 0.78 * digit <= h <= 1.25 * digit
            and abs(b - last[3]) <= 0.25 * digit
        )
        glyphs.append(ink[y:b, x:r])
    if groups:
        need(1 <= groups[0] <= 3 and all(b - a == 4 for a, b in pairwise(groups)))
    need(3 <= len(glyphs) <= 15)
    area = (l + boxes[0][0], t, l + boxes[-1][2], t + ink.shape[0])
    return GlyphRun(sign, area, tuple(glyphs))


def segments(ink, threshold):
    """На мелком кегле границы глифов могут совпасть по горизонтали.

    Оставляем раздельные компоненты только при полном разрыве краски
    по восьмисвязности. Второй способ не разделяет соединённые штрихи.
    """
    _, _, areas, _ = cv2.connectedComponentsWithStats(
        (ink >= threshold).astype(np.uint8), connectivity=8
    )
    boxes = sorted(
        (int(x), int(y), int(x + w), int(y + h)) for x, y, w, h, _ in areas[1:]
    )
    need(all(a[2] <= b[0] for a, b in pairwise(boxes)))
    return boxes


def segment(frame, rect, kind, threshold=108, *, components=False, touching=False):
    l, t, r, b = rect
    pixels = frame[t:b, l:r]
    calc = kind == "Calc"
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY)
    tone = int(np.median(gray))
    need(tone >= 209)
    ink = cv2.absdiff(gray, tone)
    peak = int(ink.max())
    if peak < 30 and calc:
        return GlyphRun(0, None)
    need(peak >= 96)
    ink = cv2.convertScaleAbs(ink, alpha=255 / peak)
    boxes = segments(ink, threshold) if components else blocks(ink, threshold)
    need(boxes)
    x, y, _, bottom = boxes[0]
    if len(boxes) == 1 and not calc:
        w, h = shape(boxes[0])
        need(w >= 7 and w >= 3 * h and h <= max(2, 0.16 * (b - t)))
        need(0.31 < (y + bottom) / (2 * (b - t)) < 0.69)
        return GlyphRun(0, None)
    need(
        x >= 1
        and boxes[-1][2] < r - l
        and all(0 < v[1] and v[3] < b - t for v in boxes)
    )
    # После уменьшения окна тонкий минус может стать светлее порога,
    # по которому удалось разделить цифры. Обе сети видят только цифры
    # и тогда уверенно подтвердили бы противоположное значение. Ищем
    # пропущенные штрихи до первой границы при низком пороге, оставляя
    # один пиксель на сглаживание. Если есть след знака, пробуем другой
    # порог для всей строки. По одному следу знак не восстанавливаем.
    if x >= 3 and not calc:
        # По краям увеличенной вырезки бывает видна сетка. Берём полосу,
        # в которой может располагаться знак по высоте последней цифры.
        # В Calc минус не ожидается, отрицательные суммы требуют двух
        # красных скобок и красных цифр. Проверка цвета ниже обязательна.
        _, top, _, bottom = boxes[-1]
        middle = (top + bottom) // 2
        padding = max(2, round(0.35 * (bottom - top)))
        leading = ink[middle - padding : middle + padding + 1, : x - 1]
        need(leading.size > 0)
        need(np.count_nonzero(leading.max(axis=0) >= 39) < 2)
    # Сравнение по двум каналам исключает обычный синий текст с цветным
    # сглаживанием. Произвольное красное пятно не даёт отрицательную сумму.
    high = ink >= 142
    red = cv2.inRange(pixels, (0, 0, 201), (189, 158, 255)) != 0
    fraction = np.count_nonzero(red & high) / max(1, np.count_nonzero(high))
    need(fraction < 0.06 or fraction >= 0.85)
    split = joined if touching else separate
    return parse(ink, split(ink, boxes, threshold), l, t, fraction >= 0.85, calc)


CUTS = (108, 145, 89, 131, 76, 156)


def extract(frame, box, kind):
    for limit in CUTS:
        try:
            return segment(frame, box, kind, limit)
        except Uncertain:
            pass
    for limit in (95, 108, 87):
        try:
            return segment(frame, box, kind, limit, components=True)
        except Uncertain:
            pass
    for limit in (108, 95, 125):
        try:
            return segment(frame, box, kind, limit, components=True, touching=True)
        except Uncertain:
            pass
    return None


def vector(patch):
    """Без позиций и порядка в строке. Последняя величина — отношение ширины к высоте."""
    resized = cv2.resize(patch, (10, 14), interpolation=cv2.INTER_LINEAR)
    array = np.empty(141, np.float32)
    array[:140] = resized.reshape(-1).astype(np.float32) / 255
    array[140] = patch.shape[1] / patch.shape[0]
    return array


def decode(array, weights):
    hidden = np.maximum(0, array @ weights["w0"] + weights["b0"])
    out = hidden @ weights["w1"] + weights["b1"]
    conf = 1 / np.exp(out - out.max(axis=1, keepdims=True)).sum(axis=1)
    return out.argmax(axis=1), conf


def digits(runs, weights):
    all_glyphs = [vector(x) for run in runs if run for x in run.glyphs]
    if not all_glyphs:
        return [(None, 0.0)] * len(runs)
    ids, scores = decode(np.stack(all_glyphs), weights)
    start = 0
    results = []
    for run in runs:
        value, confidence = None, 0.0
        if run and run.glyphs:
            end = start + len(run.glyphs)
            chars = "".join(map(str, ids[start:end]))
            value = cents(chars[:-2] + "." + chars[-2:])
            confidence = float(scores[start:end].min())
            start = end
        results.append((value, confidence))
    return results


def alternate(runs, original, weights):
    """Не меняем уверенный ответ. Несогласие сетей проверит CTC всей строки."""
    pending = [
        i
        for i, (run, (_, conf)) in enumerate(zip(runs, original, strict=True))
        if run and run.glyphs and conf < 0.90
    ]
    stronger = digits([runs[i] for i in pending], weights)
    updated = list(original)
    for i, (value, conf) in zip(pending, stronger, strict=True):
        if value is not None and conf >= 0.97:
            updated[i] = (value, conf)
    return updated


def consensus(choices):
    votes = Counter(
        n
        for text, score in choices
        if score >= 0.70 and (n := cents(text)) is not None and n >= 0
    )
    return next(iter(votes)) if len(votes) == 1 and sum(votes.values()) >= 2 else None


def recovered(choices, independent, confidence):
    """Только при согласии с моделью цифр и без сильного противоречия."""
    if independent is None or confidence < 0.99:
        return None
    matches, conflicts = 0, 0
    for text, score in choices:
        n = cents(text)
        if score < 0.70 or n is None:
            continue
        if n == independent:
            matches += 1
        elif score >= 0.9:
            return None
        else:
            conflicts += 1
    return independent if matches >= 3 + 2 * conflicts else None


def signed(run, value):
    if run is None:
        return None
    if run.sign == 0:
        return "blank"
    if value is None or value < 0 or run.sign < 0 and value == 0:
        return None
    if len(run.glyphs) != max(3, len(str(value))):
        return None
    return run.sign * value


def by_group(reader, gray, boxes, cancel, heights=(18, 20, 22, 24)):
    rows = []
    for start in range(0, len(boxes), 10):
        batch = boxes[start : start + 10]
        rows.extend(reader.read(gray, batch, cancel, heights))
    return rows


@dataclass(frozen=True)
class Judgment:
    ctc: int | str | None
    isolated: int | str | None
    confidence: float

    def confirmed(self):
        return (
            self.ctc if self.ctc == self.isolated and self.confidence >= 0.90 else None
        )


class WindowTable:
    """Читает числа независимо от исходных документов и их содержания."""

    def __init__(self, root=Path("models"), *, fonts=True):
        cv2.setNumThreads(1)
        self.numeric = Numbers(root / "window_numbers.onnx")
        with np.load(root / "office_pair_digits.npz", allow_pickle=False) as data:
            self.weights = {k: data[k] for k in data.files}
        self.fallback = None
        if fonts:
            with np.load(root / "office_pair_fonts.npz", allow_pickle=False) as data:
                self.fallback = {k: data[k] for k in data.files}

    def compare(self, frame, table, cancel=lambda: False):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        runs = [extract(frame, box, table.app) for row in table.rows for box in row[1:]]
        separate_read = digits(runs, self.weights)
        if self.fallback is not None:
            separate_read = alternate(runs, separate_read, self.fallback)
        areas = [r.area for r in runs if r and r.area]
        strings = iter(by_group(self.numeric, gray, areas, cancel))
        reads = []
        for run, (value, confidence) in zip(runs, separate_read, strict=True):
            if run is None:
                reads.append(Judgment(None, None, 0.0))
            elif not run.sign:
                reads.append(Judgment("blank", "blank", 1.0))
            else:
                base = next(strings)
                whole = consensus(base)
                if whole is None and value is not None and confidence >= 0.99:
                    extra = self.numeric.read(
                        gray, [run.area], cancel, heights=(17, 19, 23, 26)
                    )[0]
                    whole = recovered(base + extra, value, confidence)
                    if whole is None:
                        layer = self.numeric.read(
                            gray, [run.area], cancel, heights=(15, 16, 21, 25)
                        )[0]
                        whole = recovered(base + extra + layer, value, confidence)
                reads.append(
                    Judgment(signed(run, whole), signed(run, value), confidence)
                )
        return reads

    def read(self, frame, kind, cancel=lambda: False):
        table = locate(frame, kind)
        rows = [cell(x.confirmed()) for x in self.compare(frame, table, cancel)]
        return [rows[i : i + 3] for i in range(0, len(rows), 3)]
