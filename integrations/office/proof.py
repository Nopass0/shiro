"""Проверка числовых ячеек в собственном просмотре отчёта по пикселям.

На вход зрению поступает только снимок страницы в оперативной памяти.
Здесь нет пути, документа, исходных чисел, запроса или эталона. В ответе
нет снимка, распознанных подписей и текста пользователя.
"""

from __future__ import annotations

import base64
import re
import struct
from collections import Counter
from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from shira.window_numbers import Numbers
from shira.window_units import CaptionReader

from .statement import FIELDS, MAX_COLS
from .totals import MAX_CENTS

MAX_WIDTH = 2660
MAX_HEIGHT = 8400
MAX_AREA = 10_000_000
MAX_PNG = 4 << 20
LIMIT = (MAX_PNG + 2) // 3 * 4
HEADERS = [x.casefold() for x in FIELDS]
FORMAT = re.compile(
    r"(?P<sign>[-−]?)(?P<whole>[0-9]{1,13}|[1-9][0-9]{0,2}(?:[ .,][0-9]{3}){1,4})(?P<decimal>[.,])(?P<end>[0-9]{2})"
)


class Uncertain(ValueError):
    """Видимая структура не позволяет проверить всю таблицу."""


def need(ok):
    if not ok:
        raise Uncertain("Не удалось подтвердить все границы отчёта")


def cents(text):
    """Разбор без float и округления. Дробная часть всегда из двух цифр."""
    if not isinstance(text, str) or not 4 <= len(text) <= 22:
        return None
    matched = FORMAT.fullmatch(text.replace("\u00a0", " ").replace("\u202f", " "))
    if not matched:
        return None
    sign, whole, decimal, end = matched.groups()
    separators = set(whole) - set("0123456789")
    if len(separators) > 1 or decimal in separators:
        return None
    digits = re.sub("[ .,]", "", whole)
    if len(digits) > 13 or (len(digits) > 1 and digits.startswith("0")):
        return None
    value = int(digits) * 100 + int(end)
    if value > MAX_CENTS or not value and sign:
        return None
    return -value if sign else value


def decode(data):
    need(isinstance(data, str) and 0 < len(data) <= LIMIT)
    raw = base64.b64decode(data, validate=True)
    need(
        24 < len(raw) <= MAX_PNG
        and raw[:8] == b"\x89PNG\r\n\x1a\n"
        and raw[12:16] == b"IHDR"
    )
    width, height = struct.unpack(">II", raw[16:24])
    need(
        600 <= width <= MAX_WIDTH
        and 330 <= height <= MAX_HEIGHT
        and width * height <= MAX_AREA
    )
    gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    need(gray is not None and gray.shape == (height, width))
    return gray


def stripes(vector):
    values = np.flatnonzero(vector)
    if not values.size:
        return []
    runs = np.split(values, np.flatnonzero(np.diff(values) > 1) + 1)
    need(all(0 < len(run) <= 4 for run in runs))
    return [int(np.median(run)) for run in runs]


def grid(gray):
    """Границы по линиям таблицы. Нет фиксированных координат ячеек."""
    h, w = gray.shape
    # Полутон линии в светлой теме просмотра. Отбрасываем ложные
    # просветы внутри текста по протяжённости и пересечению границ.
    # При дробном масштабе (125, 150, 175 процентов) граница может
    # занимать два полупрозрачных пикселя. Фон строк остаётся светлее.
    lines = (gray >= 203) & (gray <= 237)
    ys = stripes(lines.sum(1) > w * 0.48)
    need(3 <= len(ys) <= MAX_COLS + 2 and ys[0] > 0 and ys[-1] < h - 1)
    xs = stripes(lines[ys[0] : ys[-1] + 1].mean(0) > 0.95)
    need(len(xs) == 5 and 0 < xs[0] < xs[-1] < w - 1)
    # Проверяем, что вертикальные границы не уходят за последний
    # прочитанный ряд. Иначе снимок может обрываться посередине строки.
    need(ys[0] >= 6 and ys[-1] + 6 < h)
    need(not lines[ys[-1] + 5, xs].any() and not lines[ys[0] - 5, xs].any())
    scale = (ys[1] - ys[0]) / 48
    need(0.66 <= scale <= 2.5)
    need(all(32 * scale <= b - a <= 330 * scale for a, b in pairwise(ys)))
    need(all(r - l >= 58 * scale for l, r in pairwise(xs)))
    need(all(np.mean(lines[y, xs[0] : xs[-1] + 1]) >= 0.97 for y in ys))
    return xs, ys


def crop(gray, left, top, right, bottom):
    tile = gray[top + 4 : bottom - 4, left + 4 : right - 4]
    need(tile.size > 16)
    y, x = np.where(cv2.absdiff(tile, int(np.median(tile[0]))) > 57)
    need(
        len(y) > 4
        and x.min() > 1
        and x.max() < tile.shape[1] - 2
        and y.min() > 1
        and y.max() < tile.shape[0] - 2
    )
    return (
        int(left + x.min() + 1),
        int(top + y.min() + 1),
        int(left + x.max() + 8),
        int(top + y.max() + 8),
    )


def printed(gray, rect):
    """Минус и длинное тире требуют видимого отдельного штриха."""
    x, y, r, b = rect
    cell = gray[y:b, x:r]
    tone = int(np.median(cell[0]))
    ink = cv2.absdiff(cell, tone)
    if ink.size < 10 or ink.max() < 110:
        return None
    ink = cv2.convertScaleAbs(ink, alpha=255 / int(ink.max()))
    glyph = ink >= 110
    yy, xx = np.where(glyph)
    if not len(yy):
        return None
    if (yy.max() - yy.min() + 1) <= max(3, round((r - x) * 0.21)) and b - y <= 11:
        if xx.max() - xx.min() >= 8 and glyph[:, xx.min() : xx.max() + 1].all(1).any():
            return 0, None
        return None
    # Знак определяем на двух уровнях контраста по проекции на ось X.
    # Контур внутри первой цифры (например, тройки) нельзя принять
    # за минус. Для отрицательной записи обязательна пустая колонка.
    found = []
    for level in (58, 92):
        occupied = ink >= level
        filled = np.flatnonzero(occupied.any(0))
        groups = np.split(filled, np.flatnonzero(np.diff(filled) > 1) + 1)
        if not groups or not len(groups[0]):
            return None
        lead = groups[0]
        a = occupied[:, lead]
        vertical = np.flatnonzero(a.any(1))
        top, bottom = vertical[0], vertical[-1]
        h = bottom - top + 1
        if h >= (b - y - 6) * 0.62:
            found.append(0)
            continue
        if (
            len(lead) < 4
            or len(groups) == 1
            or h > (b - y - 6) * 0.30
            or not 0.30 < (top + bottom + 1) / (2 * (b - y)) < 0.67
            or not a.all(1).any()
            or (r - x) - lead[-1] < 12
        ):
            return None
        found.append(int(lead[-1] + 1))
    if all(k == 0 for k in found):
        return 1, rect
    if min(found) == 0 or abs(found[0] - found[1]) > 1:
        return None
    return -1, (x + max(found), y, r, b)


def absolute(readings):
    """Только подтверждённый модуль. Запрещены исправления и подбор по книге."""
    seen = [(cents(t), p) for t, p in readings]
    valid = [n for n, p in seen if p >= 0.72 and n is not None and n >= 0]
    counts = Counter(valid)
    if len(counts) != 1:
        return None
    value = valid[0]
    if len(valid) < 2 and (
        len(seen) < 3 or any(n != value or p < 0.5 for n, p in seen)
    ):
        return None
    if not any(n == value and p >= 0.88 for n, p in seen):
        return None
    if any(n != value and p >= 0.93 for n, p in seen):
        return None
    return value


def marks(gray, box):
    """Видимые позиции цифр, точки и запятой без распознавания значений.

    В шрифте сводки запятая имеет хвост ниже общей линии цифр, точка
    заканчивается на этой линии. Реальный знак должен быть одинаков при
    двух порогах контраста. При разрыве штриха отказываемся от подсказки.
    """
    x, y, r, b = box
    roi = gray[y:b, x:r]
    ink = cv2.absdiff(roi, int(np.median(roi[0])))
    scales = []
    for level in (64, 86):
        _, _, stats, _ = cv2.connectedComponentsWithStats(
            (ink >= level).astype(np.uint8), 8
        )
        glyphs = sorted(
            (left, top, width, height) for left, top, width, height, _ in stats[1:]
        )
        if not 5 <= len(glyphs) <= 20:
            return None
        typical = float(np.median([h for _, _, _, h in glyphs]))
        if typical < 8:
            return None
        ends = [t + h for _, t, _, h in glyphs if h > typical * 0.74]
        if not ends or max(ends) - min(ends) > 1:
            return None
        baseline = int(np.median(ends))
        tokens = []
        for _, t, w, h in glyphs:
            if h > 0.74 * typical:
                tokens.append("#")
            elif (
                h < 0.56 * typical
                and w < 0.43 * typical
                and t > baseline - 0.4 * typical
            ):
                if t + h >= baseline + max(2, round(typical * 0.13)):
                    tokens.append(",")
                elif t + h == baseline and h <= 0.29 * typical:
                    tokens.append(".")
                else:
                    return None
            else:
                return None
        scales.append("".join(tokens))
    return scales[0] if scales[0] == scales[1] else None


def group_check(gray, box, views):
    """Сверить позиции пунктуации при чтении «74,114.03» как «74,114,03».

    Не разрешаем исправлять или добавлять цифры, вставлять пропущенный
    разделитель и принимать противоречивые разборы. Нужен хотя бы один
    исходный ответ второго OCR с полностью правильной пунктуацией.
    """
    forms = [(t, p) for t, p in views if p >= 0.88 and cents(t) is not None]
    if not forms or not all(t.count(",") + t.count(".") >= 2 for t, _ in forms):
        return None
    canonical = forms[0][0]
    shape = re.sub("[0-9]", "#", canonical)
    if not re.fullmatch("[#]{1,3}(?:[.,][#]{3})+[.,]##", shape):
        return None
    if marks(gray, box) != shape:
        return None
    skeleton = re.sub("[.,]", "_", canonical)
    if any(
        p < 0.72
        or re.sub("[.,]", "_", t) != skeleton
        or (cents(t) is not None and t != canonical)
        for t, p in views
    ):
        return None
    return cents(canonical)


def cell(value=None):
    if value is None:
        return {"kind": "uncertain"}
    if value == "blank":
        return {"kind": "blank"}
    return {"kind": "amount", "cents": value}


class Reader:
    def __init__(self, root=Path("models")):
        cv2.setNumThreads(1)
        self.numeric = Numbers(root / "window_numbers.onnx")
        self.letters = CaptionReader(root / "window_caption.onnx")

    def headers(self, gray, rects):
        checks = []
        for h in (18, 22, 26):
            reads = self.letters._read(gray, rects, lambda: False, height=h)
            checks.append([s if p >= 0.9 else None for s, p in reads])
        return all(
            sum(row[i] == label for row in checks) >= 2
            for i, label in enumerate(HEADERS)
        )

    def numbers(self, gray, boxes):
        results = [cell() for _ in boxes]
        clues = [set() for _ in boxes]
        queue = []
        for i, rect in enumerate(boxes):
            signed = printed(gray, rect)
            if signed is None:
                continue
            sign, box = signed
            if not sign:
                results[i] = cell("blank")
                clues[i].add("blank")
                continue
            queue.append((i, sign, box))
        if queue:
            index, signs, local = zip(*queue, strict=True)
            lines = self.numeric.read(gray, local, heights=(18, 20, 22, 24))
            checks = [
                self.letters._read(gray, local, lambda: False, height=h)
                for h in (20, 22, 25)
            ]
            for i, sign, box, nums, views in zip(
                index, signs, local, lines, zip(*checks, strict=True), strict=True
            ):
                value = absolute(nums)
                check = absolute(views)
                if value is not None and check is None:
                    check = group_check(gray, box, views)
                clues[i] = {
                    sign * v
                    for text, p in (*nums, *views)
                    if p >= 0.72 and (v := cents(text)) is not None and v >= 0
                }
                if value is not None and value == check and (sign > 0 or value):
                    results[i] = cell(sign * value)
        self.clues.append(clues)
        return results

    def read(self, gray, cancel=lambda: False):
        self.clues = []
        need(not cancel())
        xs, ys = grid(gray)
        header = [crop(gray, l, ys[0], r, ys[1]) for l, r in pairwise(xs)]
        need(self.headers(gray, header))
        records = []
        for top, bottom in pairwise(ys[1:]):
            need(not cancel())
            # У первого столбца и свой рендер, и переменная ширина.
            # Подпись должна быть видна. Её текст не возвращается.
            crop(gray, xs[0], top, xs[1], bottom)
            line = [crop(gray, l, top, r, bottom) for l, r in pairwise(xs[1:])]
            records.append(self.numbers(gray, line))
        return records


def combine(first, clues, again, more):
    """Второй масштаб дополняет сомнительное, но не исправляет прочитанное.

    Ни одной цифры книги при принятии решения нет. Хотя бы один иной
    уверенный разбор в любом кадре оставляет ячейку без подтверждения.
    """
    need(0 < len(first) == len(clues) == len(again) == len(more) <= MAX_COLS)
    result = []
    for rows in zip(first, clues, again, more, strict=True):
        need(all(len(row) == 3 for row in rows))
        line = []
        for old, a, new, b in zip(*rows, strict=True):
            if len(a | b) > 1:
                line.append(cell())
            elif old["kind"] == "uncertain":
                line.append(new)
            elif new["kind"] == "uncertain" or old == new:
                line.append(old)
            else:
                line.append(cell())
        result.append(line)
    return result


def inspect(data, cancel=lambda: False, *, retake=None):
    attempts = 1
    try:
        need(not cancel())
        gray = decode(data)
        reader = Reader()
        rows = reader.read(gray, cancel)
        del gray
        hints = reader.clues
        if retake and any(c["kind"] == "uncertain" for row in rows for c in row):
            need(not cancel())
            second = retake()
            if second is not None:
                attempts = 2
                need(not cancel())
                again = reader.read(decode(second), cancel)
                rows = combine(rows, hints, again, reader.clues)
        need(not cancel())
        return rows, attempts
    except Uncertain:
        return [], attempts
