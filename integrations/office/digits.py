"""Проверка отдельных цифр на печатном поле с количеством записей."""

from itertools import pairwise
from pathlib import Path

import cv2
import numpy as np

from .initial import SIZE, features

HIDDEN = 56
DIGITS = 10
EXTRA = 42


def vector(ink):
    base = features(ink)
    if base is None:
        return None
    y, x = np.nonzero(ink >= 76)
    bit = ink[y.min() : y.max() + 1, x.min() : x.max() + 1]
    extra = []
    for level in (78, 124, 163):
        mask = (bit > level).astype(np.uint8)
        contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        centres = []
        if tree is not None:
            for i, c in enumerate(contours):
                if tree[0, i, 3] < 0:
                    continue
                x, y, w, h = cv2.boundingRect(c)
                centres.append(
                    (
                        (y + h / 2) / bit.shape[0],
                        (x + w / 2) / bit.shape[1],
                        w * h / bit.size,
                    )
                )
        centres.sort()
        pair = (centres + [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0)])[:2]
        extra.extend(pair[0])
        extra.extend(pair[1])
        # Проекции до масштабирования отличают сквозную перекладину
        # «4» от замкнутой нижней петли «6» на узких растровых глифах.
        height = mask.shape[0]
        ymid = height // 2
        middle = mask[height // 3 : height - height // 4]
        bottom = mask[ymid:]
        extra.extend(
            (
                middle.mean(1).max(),
                bottom.mean(0).max(),
                *[
                    float(part.mean()) if part.size else 0.0
                    for part in np.array_split(mask[-max(1, height // 4) :], 3, axis=1)
                ],
                *[
                    float(part.mean()) if part.size else 0.0
                    for part in np.array_split(mask[: max(1, height // 4)], 3, axis=1)
                ],
            )
        )
    return np.concatenate([base, np.asarray(extra, dtype=np.float32)])


def segment(gray, box):
    """При слипшихся штрихах не отрезать половину глифа."""
    if box is None:
        return []
    x, y, r, b = box
    patch = gray[y:b, x:r]
    if min(patch.shape) < 6:
        return []
    background = int(np.median(patch[0]))
    delta = cv2.absdiff(patch, background)
    if delta.max() < 88:
        return []
    ink = cv2.convertScaleAbs(delta, alpha=255 / int(delta.max()))
    x = np.flatnonzero((ink >= 100).any(axis=0))
    groups = np.split(x, np.flatnonzero(np.diff(x) > 1) + 1)
    # Прямоугольники соседних цифр иногда касаются, хотя их штрихи
    # разделены. Разрешаем разрез только между целыми связными символами.
    _, _, stats, _ = cv2.connectedComponentsWithStats(
        (ink >= 100).astype("uint8"), connectivity=8
    )
    if len(groups) < len(stats) - 1 <= 13:
        chars = sorted((int(x), int(x + w), int(h)) for x, _, w, h, _ in stats[1:])
        height = max(p[2] for p in chars)
        if all(h >= 0.75 * height and r - l >= 2 for l, r, h in chars) and all(
            prev[1] <= curr[0] for prev, curr in pairwise(chars)
        ):
            groups = [np.arange(l, r) for l, r, _ in chars]
    if not 1 <= len(groups) <= 13 or any(len(g) < 2 for g in groups):
        return []
    out = []
    for g in groups:
        values = vector(ink[:, g[0] : g[-1] + 1])
        if values is None:
            return []
        out.append(values)
    return out


class Digits:
    def __init__(self, path=Path("models/office_digits.npz")):
        with np.load(path, allow_pickle=False) as d:
            self.w, self.b, self.v, self.c = (
                d[k].astype("f") for k in ("w", "b", "v", "c")
            )
        for a, s in (
            (self.w, (SIZE + EXTRA, HIDDEN)),
            (self.b, (HIDDEN,)),
            (self.v, (HIDDEN, DIGITS)),
            (self.c, (DIGITS,)),
        ):
            if a.shape != s or not np.isfinite(a).all():
                raise ValueError("Повреждены веса проверки цифр.")

    def scores(self, x):
        y = np.asarray(x, dtype=np.float32) @ self.w + self.b
        logits = np.maximum(y, 0) @ self.v + self.c
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)

    def read(self, gray, boxes):
        vectors = [segment(gray, box) for box in boxes]
        items = [v for row in vectors for v in row]
        if not items:
            return [None] * len(boxes)
        probabilities = self.scores(items)
        out = []
        start = 0
        for row in vectors:
            stop = start + len(row)
            out.append(probabilities[start:stop] if stop > start else None)
            start = stop
        return out
