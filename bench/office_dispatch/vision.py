"""Чтение произвольного порядка полей очереди без DOM, ID и размеров ячеек."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

from bench.office_unseen.actor import key
from bench.office_unseen.readings import RasterReader
from shira.window_numbers import Numbers
from shira.window_units import CaptionReader

from .command import Halt, check


@dataclass(frozen=True)
class Cell:
    text: str
    score: float
    box: tuple[int, int, int, int]

    @property
    def center(self):
        x, y, w, h = self.box
        return x + w // 2, y + h // 2


def groups(cells):
    result = []
    for item in sorted(cells, key=lambda v: v.center[::-1]):
        for row in result:
            top = row[0]
            if abs(top.center[1] - item.center[1]) < 0.3 * min(top.box[3], item.box[3]):
                row.append(item)
                break
        else:
            result.append([item])
    return [sorted(row, key=lambda c: c.center[0]) for row in result]


def unpack(raw):
    im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    check(im is not None and im.size <= 6_000_000, "pixels")
    return im


def patch(gray, shape):
    x, y, w, h = shape
    side = min(w // 8, max(5, h // 5))
    gap = max(4, h // 6)
    src = gray[y + gap : y + h - gap, x + side : x + w - side]
    if src.size < 30:
        return None
    point = int(np.median(src[::3, ::5]))
    a, b, c, d = cv2.boundingRect(cv2.compare(cv2.absdiff(src, point), 28, cv2.CMP_GT))
    if c < 4 or d < 7 or c > 403 or d > 57:
        return None
    return (
        x + side + a - 3,
        y + gap + b - 3,
        x + side + a + c + 3,
        y + gap + b + d + 3,
    )


def notation(raw):
    # На карточке всегда ровно две копейки после десятичного знака.
    # Никакого восстановления отсутствующей точки или подмены цифр.
    if re.fullmatch(r"[1-9][0-9]{0,4}[.,][0-9]{2}", raw):
        return raw.replace(",", ".")
    return raw


def choose_number(values, caption):
    """Вернуть (прочитанное, уверенность, требуется уточнение)."""
    votes = [(notation(t), p) for t, p in values]
    options = Counter(t for t, s in votes if s >= 0.75 and t and "#" not in t)
    if not options:
        return "", 0.0, False
    best, n = options.most_common(1)[0]
    peak = max(p for t, p in votes if t == best)
    if len(options) == 1 and n >= 2 and peak >= 0.91:
        return best, peak, False
    if not any(c.isdigit() for c in best) or sum(t == best for t, p in votes) < 3:
        return "", 0.0, False
    if len(options) > 1:
        # Короткая гипотеза из одной цифры при трёх чтениях двузначного
        # номера. Требуется согласие отдельной сети и всех четырёх новых
        # масштабов. При другом допустимом номере не голосуем.
        label, score = caption
        if (
            score < 0.90
            or label != best
            or not re.fullmatch("[2-9][0-9]", best)
            or any(len(t) != 1 or t not in best for t in options if t != best)
        ):
            return "", 0.0, False
    return best, peak, True


class Reader:
    def __init__(self):
        self.reader = CaptionReader("models/window_caption.onnx")
        self.numbers = Numbers("models/window_numbers.onnx")
        self.cache = {}

    def scan(self, image, vocabulary, *, native=False):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        slots = outlined(gray, native=native)
        if not slots:
            raise Halt("no_fields")
        cells = []
        ids = {}
        for box in slots:
            region = patch(gray, box)
            if not region:
                continue
            l, t, r, b = region
            token = gray[t:b, l:r].tobytes(), r - l, b - t
            cells.append((box, token))
            if token not in self.cache:
                ids[token] = region
        if ids:
            self.learn(gray, ids, vocabulary)
        check(len(self.cache) <= 1536, "cache")
        return [Cell(*self.cache[k], box) for box, k in cells]

    def learn(self, gray, ids, vocabulary):
        keys = list(ids)
        boxes = list(ids.values())
        labels = self.reader.labels(gray, boxes, lambda: False)
        retry = []
        for j, (label, p) in enumerate(labels):
            if not p >= 0.90 or key(label) not in vocabulary:
                retry.append(j)
        numbers = {}
        unsure = {}
        for i in range(0, len(retry), 10):
            chunk = retry[i : i + 10]
            results = self.numbers.read(
                gray, [boxes[j] for j in chunk], heights=(17, 21, 23, 25)
            )
            for j, values in zip(chunk, results, strict=True):
                candidate, p, recheck = choose_number(values, labels[j])
                if recheck:
                    unsure[j] = candidate
                elif candidate:
                    numbers[j] = (candidate, round(p, 4))
        # При слабой цифре на трёх совпадающих вариантах уточняем на
        # промежуточных высотах. Противоречивые варианты не принимаем.
        for i in range(0, len(unsure), 10):
            chunk = list(unsure)[i : i + 10]
            results = self.numbers.read(
                gray, [boxes[j] for j in chunk], heights=(16, 18, 20, 22)
            )
            for j, values in zip(chunk, results, strict=True):
                name = unsure[j]
                if (
                    all(notation(t) == name for t, p in values)
                    and sum(p >= 0.91 for t, p in values) >= 2
                ):
                    numbers[j] = (name, round(max(p for t, p in values), 4))
        bad = [j for j in retry if j not in numbers]
        alternatives = {}
        for i in range(0, len(bad), 8):
            idx = bad[i : i + 8]
            second = RasterReader(self.reader).labels(
                gray, [boxes[j] for j in idx], lambda: False
            )
            for j, pair in zip(idx, second, strict=True):
                if pair[1] > 0.86 and key(pair[0]) in vocabulary:
                    alternatives[j] = pair
        for j, token in enumerate(keys):
            name, p = numbers.get(j, alternatives.get(j, labels[j]))
            if j not in numbers and any(c.isdigit() for c in name):
                name, p = "", 0.0
            self.cache[token] = (name, round(float(p), 4))


def outlined(gray, *, native=False):
    """Только целиком видимые прямоугольники. Лимит учитывает длинную очередь."""
    height, width = gray.shape
    edges = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    shapes = cv2.findContours(
        (edges > 16).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
    )[0]
    boxes = []
    for c in shapes:
        x, y, w, h = cv2.boundingRect(c)
        if not (
            3 <= x
            and x + w < width - 2
            and 3 <= y
            and y + h < height - 2
            and 24 <= h <= height * 0.22
            and 1.35 <= w / h <= 16
            and w < width * 0.72
            and cv2.contourArea(c) > 0.74 * w * h
        ):
            continue
        if any(
            abs(x + w // 2 - p - q // 2) < 6 and abs(y + h // 2 - r - s // 2) < 6
            for p, r, q, s in boxes
        ):
            continue
        boxes.append((x, y, w, h))
        check(len(boxes) <= 96, "dense")
    return sorted(boxes, key=lambda b: (b[1], b[0]))
