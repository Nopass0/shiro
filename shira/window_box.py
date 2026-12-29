"""Bounded, local recognition of small checkbox and radio glyphs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .quick_ocr import check

SIDE = 16
WIDTH = SIDE * SIDE + 4
HIDDEN = 40
CLASSES = 5
LIMIT = 1024
UNIT = ((np.arange(SIDE, dtype=np.float32) + 0.5) / SIDE - 0.5) * 1.47
FORMAT = 1


def candidates(gray, cancel=lambda: False):
    """Propose both dark and light outlines, including low-contrast themes."""
    kernel = np.ones((3, 3), np.uint8)
    rim = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)
    mask = cv2.absdiff(gray, cv2.boxFilter(gray, -1, (11, 11)))
    result = []
    dark = bool(gray[::19, ::19].mean() < 130)
    values = (43, 77) if dark else (117, 217)
    for plane, levels in ((gray, values), (rim, (7, 43)), (mask, (5, 36))):
        for level in levels:
            check(cancel)
            mode = cv2.CMP_GT if dark or plane is not gray else cv2.CMP_LT
            thresholded = cv2.compare(plane, level, mode)
            contours = cv2.findContours(
                thresholded, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
            )[0]
            boxes = np.array([cv2.boundingRect(c) for c in contours], np.int32).reshape(
                -1, 4
            )
            _, _, w, h = boxes.T
            keep = (
                (np.minimum(w, h) >= 8)
                & (np.maximum(w, h) <= 38)
                & (np.maximum(w, h) <= 1.20 * np.minimum(w, h))
            )
            result.append(boxes[keep])
    boxes = np.unique(np.concatenate(result), axis=0)
    return boxes[:LIMIT], len(boxes) <= LIMIT


def patches(gray, boxes):
    """Sample all proposals at once with identical pixel-centre conventions."""
    if not len(boxes):
        return np.empty((0, WIDTH), np.float32)
    x, y, w, h = np.asarray(boxes, np.float32).T
    cx, cy = x + 0.5 * (w - 1), y + 0.5 * (h - 1)
    size = np.maximum(w, h)[:, None]
    xx = np.repeat(cx[:, None] + size * UNIT, SIDE, axis=0)
    yy = np.repeat((cy[:, None] + size * UNIT).reshape(-1, 1), SIDE, axis=1)
    samples = cv2.remap(
        gray, xx, yy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
    ).reshape(len(x), SIDE, SIDE)
    outer = np.concatenate([samples[:, 0], samples[:, -1], samples[:, :, 0]], axis=1)
    background = np.median(outer, axis=1).astype(np.float32)
    diff = samples.reshape(len(x), -1).astype(np.float32) - background[:, None]
    mag = np.abs(diff)
    # Normalise contrast separately per proposal. Keep a bounded influence
    # of unrelated high-contrast pixels near a very faint box.
    ref = np.partition(mag, -24, axis=1)[:, -24].clip(8)
    diff *= np.where(background < 128, 1.0, -1.0)[:, None] / ref[:, None]
    return np.column_stack(
        (diff.clip(-2.2, 2.2), w / h, w / 18, background / 255, ref / 128)
    ).astype(np.float32)


@dataclass(frozen=True, slots=True)
class Box:
    left: int
    top: int
    right: int
    bottom: int
    kind: str
    checked: bool | None
    confidence: float

    @property
    def centre(self):
        return (self.left + self.right) // 2, (self.top + self.bottom) // 2


def _suppress_interior(gray, proposals, choice, score, threshold):
    """Remove an inset false 'empty' inside a confidently filled square.

    On an accent-colour theme the bright check itself can yield an off-centre
    outline proposal. Its confidence on this crop need not imply that its
    *boundary* is a real border. Only prefer another neural proposal if it
    contains the smaller one and the enclosing square has actual solid fill.
    """
    filled = np.flatnonzero((choice == 2) & (score >= threshold))
    empty = np.flatnonzero((choice == 1) & (score >= threshold))
    if not len(filled) or not len(empty):
        return
    a, b, c, d = proposals[empty].T
    for i in filled:
        x, y, w, h = map(int, proposals[i])
        if x < 2 or y < 2 or x + w + 2 > gray.shape[1] or y + h + 2 > gray.shape[0]:
            continue
        nested = (
            (x <= a)
            & (y <= b)
            & (x + w >= a + c)
            & (y + h >= b + d)
            & (1.16 * c <= w)
            & (1.16 * d <= h)
            & (w <= 1.65 * c)
            & (h <= 1.65 * d)
        )
        if not nested.any():
            continue
        region = gray[y - 2 : y + h + 2, x - 2 : x + w + 2]
        surround = np.concatenate((region[0], region[-1], region[:, 0], region[:, -1]))
        contrast = cv2.absdiff(region[2:-2, 2:-2], float(np.median(surround)))
        if np.mean(contrast > 38) >= 0.72:
            score[empty[nested]] = -1


class BoxReader:
    def __init__(self, path=Path("models/window_box.npz")):
        shapes = ((WIDTH, HIDDEN), (HIDDEN,), (HIDDEN, CLASSES), (CLASSES,))
        with np.load(path, allow_pickle=False) as bank:
            if int(bank["version"]) != FORMAT:
                raise ValueError("unknown checkmark reader")
            self.weight, self.bias, self.head, self.offset = (
                bank[k] for k in ("weight", "bias", "head", "offset")
            )
        for a, shape in zip(
            (self.weight, self.bias, self.head, self.offset), shapes, strict=True
        ):
            if a.shape != shape or a.dtype != np.float32 or not np.isfinite(a).all():
                raise ValueError("bad checkmark weights")

    def scores(self, x):
        z = x @ self.weight + self.bias
        y = z / (1.0 + np.exp(-np.clip(z, -40, 40))) @ self.head + self.offset
        out = np.exp(y - y.max(axis=1, keepdims=True))
        return out / out.sum(axis=1, keepdims=True)

    def detect(self, gray, cancel=lambda: False, *, threshold=0.85):
        proposals, complete = candidates(gray, cancel)
        if not complete or not len(proposals):
            return []
        p = self.scores(patches(gray, proposals))
        check(cancel)
        choice = p[:, 1:].argmax(axis=1) + 1
        score = p[np.arange(len(p)), choice]
        _suppress_interior(gray, proposals, choice, score, threshold)
        chosen = []
        for i in np.argsort(-score, kind="stable"):
            if score[i] < threshold:
                break
            x, y, w, h = map(int, proposals[i])
            name = "check" if choice[i] < 3 else "radio"
            flag = bool(choice[i] % 2 == 0)
            item = Box(x, y, x + w, y + h, name, flag, float(score[i]))
            a, b = item.centre
            if not any(
                max(abs(a - v.centre[0]), abs(b - v.centre[1])) < max(5, w * 0.54)
                for v in chosen
            ):
                chosen.append(item)
            if len(chosen) > 128:
                return []
        return sorted(chosen, key=lambda p: (p.centre[1], p.centre[0]))
