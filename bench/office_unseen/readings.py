"""Повторное чтение подписей на мелком растровом шрифте без словаря формы."""

from __future__ import annotations

from collections import Counter

import cv2
import numpy as np

from shira.read_target import Word


def vote(prior, reads):
    """Обязательное совпадение не менее пяти оптических вариантов из семи."""
    original, _ = prior
    if len(original) < 4 or not original.replace(" ", "").isalpha():
        return prior
    valid = [(text, p) for text, p in reads if text.isalpha() and p >= 0.9]
    votes = Counter(Word.parse(text).look for text, _ in valid)
    if not votes or votes.most_common(1)[0][1] < 5:
        return prior
    target = votes.most_common(1)[0][0]
    old = Word.parse(original).look
    if old == target and original.isalpha():
        return prior
    if len(old) != len(target):
        return prior
    differences = {(a, b) for a, b in zip(old, target, strict=True) if a != b}
    if (
        len(differences) > 1
        or sum(a != b for a, b in zip(old, target, strict=True)) > 2
    ):
        return prior
    return max(
        ((text, p) for text, p in valid if Word.parse(text).look == target),
        key=lambda z: z[1],
    )


class RasterReader:
    """Варианты строятся из пикселей. Нет доступа к заголовкам CSV или команде."""

    def __init__(self, reader):
        self.reader = reader
        self.net = reader.net

    def _read(self, *args, **kw):
        return self.reader._read(*args, **kw)

    def labels(self, gray, boxes, cancel):
        first = self.reader.labels(gray, boxes, cancel)
        if len(boxes) > 10 or not boxes:
            return first
        views = (
            (1.15, 25),
            (1.25, 25),
            (1.30, 25),
            (1.35, 25),
            (1.15, 26),
            (1.25, 26),
            (1.35, 26),
        )
        alternatives = [[] for _ in first]
        # Не трогаем изображения цифр или флажки. Увеличение только
        # подписи по горизонтали разделяет близкие вертикальные штрихи.
        for stretch, h in views:
            crops = []
            rects = []
            pos = 0
            for a, b, c, d in boxes:
                if not 3 <= c - a <= 430 or not 6 <= d - b <= 64:
                    return first
                roi = cv2.resize(
                    gray[b:d, a:c],
                    None,
                    fx=stretch,
                    fy=1,
                    interpolation=cv2.INTER_CUBIC,
                )
                y, x = roi.shape
                crops.append(roi)
                rects.append((pos, 0, pos + x, y))
                pos += x
            pixels = np.zeros((max(r.shape[0] for r in crops), pos), np.uint8)
            for r, (a, _, b, y) in zip(crops, rects, strict=True):
                pixels[:y, a:b] = r
            result = self._read(pixels, rects, cancel, height=h)
            for values, entry in zip(alternatives, result, strict=True):
                values.append(entry)
        return [vote(old, opts) for old, opts in zip(first, alternatives, strict=True)]
