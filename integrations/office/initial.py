"""Второе мнение по отдельному краевому символу, без словаря названий."""

from pathlib import Path

import cv2
import numpy as np

LETTERS = "абвгдежзийклмнопрстуфхцчшщъыьэюя"
NUMERIC = "0123456789"
UNITS = "₽$€%№"
SYMBOLS = LETTERS + NUMERIC + UNITS
ROWS = 16
COLS = 14
SIZE = ROWS * COLS + ROWS + COLS + 6
HIDDEN = 72


def features(ink):
    # Обрамление строится по площади глифа, сохраняя тонкие штрихи.
    y, x = np.nonzero(ink >= 76)
    if len(y) < 8:
        return None
    left, right = x.min(), x.max() + 1
    top, bottom = y.min(), y.max() + 1
    w, h = right - left, bottom - top
    if w < 2 or h < 5 or not 0.13 <= w / h <= 1.9:
        return None
    pixels = cv2.resize(
        ink[top:bottom, left:right], (COLS, ROWS), interpolation=cv2.INTER_LINEAR
    )
    result = np.empty((SIZE,), np.float32)
    glyph = pixels.astype(np.float32) / 255
    result[: ROWS * COLS] = glyph.reshape(-1)
    result[ROWS * COLS : ROWS * COLS + ROWS] = (
        np.diff(np.pad(glyph, ((0, 0), (1, 1))), axis=1).clip(0)
    ).sum(1)
    result[ROWS * COLS + ROWS : -6] = (
        np.diff(np.pad(glyph, ((1, 1), (0, 0))), axis=0).clip(0)
    ).sum(0)
    for i, t in enumerate([54, 88, 118, 152, 180]):
        mask = cv2.compare(pixels, t, cv2.CMP_GT)
        _, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        result[-6 + i] = 0 if tree is None else (tree[0, :, 3] >= 0).sum()
    result[-1] = w / h
    return result


def glyph(patch, last=False):
    """Вырезать только явно отделённую слева или справа букву или единицу."""
    if min(patch.shape) < 6:
        return None
    background = int(np.median(patch[0]))
    delta = cv2.absdiff(patch, background)
    peak = int(delta.max())
    if peak < 40:
        return None
    ink = cv2.convertScaleAbs(delta, alpha=255 / peak)
    x = np.flatnonzero((ink >= 76).any(axis=0))
    if len(x) < 5:
        return None
    gaps = np.flatnonzero(np.diff(x) > 1)
    if not len(gaps):
        return None
    if last:
        index = gaps[-1]
        if x[index + 1] - x[index] < 3:
            return None
        block = ink[:, x[index + 1] : x[-1] + 1]
    else:
        block = ink[:, x[0] : x[gaps[0]] + 1]
    if block.shape[1] > 1.45 * patch.shape[0]:
        return None
    return features(block)


class Initial:
    def __init__(self, path=Path("models/office_initial.npz")):
        with np.load(path, allow_pickle=False) as d:
            self.w, self.b, self.v, self.c = (
                d[k].astype(np.float32) for k in ("w", "b", "v", "c")
            )
        if (
            self.w.shape != (SIZE, HIDDEN)
            or self.b.shape != (HIDDEN,)
            or self.v.shape != (HIDDEN, len(SYMBOLS))
            or self.c.shape != (len(SYMBOLS),)
        ):
            raise ValueError("shape")
        if any(not np.isfinite(v).all() for v in (self.w, self.b, self.v, self.c)):
            raise ValueError("weights")

    def scores(self, features):
        y = np.asarray(features, dtype=np.float32) @ self.w + self.b
        logits = np.maximum(y, 0) @ self.v + self.c
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        return p / p.sum(axis=1, keepdims=True)

    def classify(self, patch, *, last=False):
        data = glyph(patch, last)
        if data is None:
            return "", 0.0
        p = self.scores(data[None])[0]
        index = int(np.argmax(p))
        return SYMBOLS[index], float(p[index])

    def variants(self, patch, label, readings):
        """Разрешён один край. Середину и уже распознанные номера не меняем."""
        if len(label) < 4 or not readings:
            return ()
        if all(ch in LETTERS for ch in label):
            head, score = self.classify(patch)
            if (
                head
                and head in LETTERS
                and head != label[0]
                and score >= 0.99
                and sum(word == label and p >= 0.85 for word, p in readings) >= 2
            ):
                return ((head + label[1:], score),)
        # Цифра вместо единицы допустима только на отдельном последнем месте
        # при согласии распознавателя символа и двух полных прочтений подписи.
        # Столбец, уже имеющий числовой индекс, здесь никогда не исправляется.
        if (
            label[-1] in UNITS
            and label[-2] == " "
            and label[:-2].isalpha()
            and all(ch in LETTERS for ch in label[:-2])
        ):
            tail, score = self.classify(patch, last=True)
            if tail and tail in NUMERIC and score >= 0.995:
                candidate = label[:-1] + tail
                if sum(word == candidate and p >= 0.90 for word, p in readings) >= 2:
                    return ((candidate, score),)
        return ()
