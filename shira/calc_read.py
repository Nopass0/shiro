"""Распознавание печатных целых чисел на снимке светлого листа Calc."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .sight import logits

SLOTS = 8
EMPTY = 10
WIDTH, HEIGHT = 14, 16
STARTS = tuple(100 - i * 10 - (i // 3) * 5 - 14 for i in range(SLOTS))


class Unreadable(ValueError):
    """Отказываемся от ввода при нечитаемом тексте или нестандартной сетке."""


@dataclass(frozen=True)
class Grid:
    xs: tuple[int, ...]
    ys: tuple[int, ...]

    @classmethod
    def locate(cls, gray):
        if gray.ndim != 2 or gray.dtype != np.uint8 or gray.size < 32:
            raise Unreadable("Нужен полутоновый снимок таблицы.")
        # Протяжённые границы на светлой странице. Начало листа в углу кадра.
        mask = gray < 232
        xs = (-1, *map(int, np.flatnonzero(mask.mean(0) > 0.9)[:4]))
        ys = (-1, *map(int, np.flatnonzero(mask.mean(1) > 0.9)))
        if (
            len(xs) < 5
            or len(ys) < 6
            or not 132 <= xs[1] <= 220
            or not 17 <= ys[1] <= 29
            or np.ptp(np.diff(xs)) > 1
            or np.ptp(np.diff(ys)) > 4
        ):
            raise Unreadable("Неподходящие размеры или неполная сетка.")
        return cls(xs, ys)

    def rect(self, row, col):
        return self.xs[col] + 1, self.ys[row] + 1, self.xs[col + 1], self.ys[row + 1]

    def at(self, gray, row, col):
        x, y, r, b = self.rect(row, col)
        return gray[y:b, x:r]


def pitch(cell):
    # Измеряем по шагу строк. Ширина колонки может изменяться даже при
    # совпадающей гарнитуре и размере цифр в первом и последующих документах.
    return 0.41 * (cell.shape[0] + 1)


def slots(cell):
    """Общий классификатор для всех разрядов и пустых мест.

    Ширина знака оценена на учебных кадрах. Строка нормируется за одно
    масштабирование. На каждый разделитель тысяч оставляем половину знака.
    """
    w = round(pitch(cell) * 10)
    patch = cv2.resize(cell[:, -w:], (100, HEIGHT), interpolation=cv2.INTER_LINEAR)
    return np.stack([patch[:, x : x + WIDTH] for x in STARTS])


def features(cells):
    x = np.stack([slots(cell) for cell in cells])
    return (255 - x.reshape(-1, WIDTH * HEIGHT)).astype("f") / 255


def decode(inputs, weights):
    raw = logits(inputs, weights).reshape(-1, SLOTS, 11)
    confidence = 1 / np.exp(raw - raw.max(2, keepdims=True)).sum(2)
    return raw.argmax(2), confidence


class Reader:
    def __init__(self, path=Path("models/calc.npz")):
        with np.load(path, allow_pickle=False) as archive:
            self.weights = dict(archive)

    def read(self, cells):
        labels, scores = decode(features(cells), self.weights)
        results = []
        for cell, row, confidence in zip(cells, labels, scores, strict=True):
            if confidence.min() < 0.95:
                raise Unreadable("Неуверенное распознавание числа.")
            length = int((row != EMPTY).sum())
            if np.any(row[:length] == EMPTY) or (length > 1 and row[length - 1] == 0):
                raise Unreadable("Разрыв разрядов или лишний ноль.")
            # Защита от отрицательных, текстовых и обрезанных значений.
            width = min((cell.shape[1] + 1) / 18.25, (cell.shape[0] + 1) * 0.43)
            left = round(width * (length + max(0, length - 1) // 3 * 0.5 + 0.30))
            if (cell[:, : cell.shape[1] - left] < 168).any():
                raise Unreadable("Левые знаки вне распознанных разрядов.")
            if not length:
                if (cell < 224).any():
                    raise Unreadable("Сомнительная пустая ячейка.")
                results.append(None)
                continue
            results.append(sum(int(n) * 10**i for i, n in enumerate(row[:length])))
        return results
