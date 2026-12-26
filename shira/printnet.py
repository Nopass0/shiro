"""Compact CPU screen reader, CTC index zero is the blank."""

from __future__ import annotations

import numpy as np

ALPHABET = "abcdefghijklmnopqrstuvwxyzабвгдежзийклмнопрстуфхцчшщъыьэюя0123456789 "
TABLE = {c: i + 1 for i, c in enumerate(ALPHABET)}


def label(s):
    seq = " ".join(
        "".join(
            c if c in TABLE else " " for c in s.casefold().replace("ё", "е")
        ).split()
    )
    return [TABLE[c] for c in seq]


def greedy(scores):
    out = []
    for row in scores:
        ids = row.argmax(-1)
        chosen = (ids != 0) & (ids != np.r_[0, ids[:-1]])
        text = "".join(ALPHABET[i - 1] for i in ids[chosen]).strip()
        out.append((text, float(row.max(1)[chosen].mean()) if chosen.any() else 0.0))
    return out


def crop(gray, box, max_height=22):
    """Estimate paper tone and fit the contrasting glyphs, retaining proportions."""
    import cv2

    x, y, r, b = box
    h, w = gray.shape
    a = gray[max(0, y) : min(b, h), max(0, x) : min(r, w)]
    out = np.zeros((32, 192), np.uint8)
    if a.size < 15:
        return out
    # Use a median edge reference so dark-mode controls normalize identically.
    edge = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    bg = float(np.median(edge))
    diff = np.abs(a.astype("f") - bg)
    hi = float(
        np.partition(diff.ravel(), -max(2, diff.size // 50))[-max(2, diff.size // 50)]
    )
    if hi < 13:
        return out
    foreground = (diff >= max(12, hi * 0.36)).astype("B")
    foreground[foreground.mean(1) > 0.85] = 0
    foreground[:, foreground.mean(0) > 0.89] = 0
    x, y, w, h = cv2.boundingRect(foreground)
    if min(w, h) < 2:
        return out
    scale = min(max_height / h, 180 / w)
    ww, hh = max(1, round(w * scale)), max(2, round(h * scale))
    top = (32 - hh) // 2
    out[top : top + hh, 5 : 5 + ww] = cv2.convertScaleAbs(
        cv2.resize(
            diff[y : y + h, x : x + w], (ww, hh), interpolation=cv2.INTER_LINEAR
        ),
        alpha=255 / hi,
    )
    return out


class PrintReader:
    def __init__(self, path, threads=1):
        from .ocr import session

        self.net = session(path, threads)

    def read(self, gray, boxes):
        if not boxes:
            return []
        x = np.stack([crop(gray, b) for b in boxes])[:, None].astype("f") / 255
        logits = self.net.run(None, {"ink": x})[0]
        p = np.exp(logits - logits.max(2, keepdims=True))
        return greedy(p / p.sum(2, keepdims=True))


def lines(gray, limit=260):
    """Find groups of narrow vertical edges without assuming a UI theme.

    Suppress long horizontal strokes and separate the ink by the median
    distance between adjoining components. Do not include reference regions.
    """
    import cv2

    if gray.ndim != 2 or gray.dtype != np.uint8:
        raise ValueError("8-bit gray frame")
    h, w = gray.shape
    edge = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
    edge = cv2.convertScaleAbs(edge)
    boxes = []
    for low, high, radius in ((5, 16, 4), (15, 42, 8)):
        mask = cv2.threshold(edge, 88, 255, cv2.THRESH_BINARY)[1]
        if low == 5:
            long = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((22, 1), np.uint8))
            mask = cv2.subtract(mask, long)
        dil = cv2.morphologyEx(
            mask, cv2.MORPH_CLOSE, np.ones((3, radius + 1), np.uint8)
        )
        dil = cv2.dilate(dil, np.ones((1, radius * 2 + 1), np.uint8))
        contours, _ = cv2.findContours(dil, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            x, y, width, height = cv2.boundingRect(c)
            a = x + radius
            b = x + width - radius
            length = b - a
            if not (
                low <= height <= high
                and (0.7 if height >= 11 else 1.0) * height <= length < height * 16.8
            ):
                continue
            u, v = max(0, y - 2), min(h, y + height + 2)
            m = mask[y : y + height, a:b]
            density = cv2.countNonZero(m) / (height * length)
            if not 0.09 < density < 0.87:
                continue
            score = (
                min(2, length / height) * 0.35
                + 0.25 * min(1, height / 10)
                + min(density, 0.36)
            )
            boxes.append((score, (max(0, a - 2), u, min(w, b + 2), v)))
    picked = []
    # Group likely duplicates in adjacent scales, prioritise readable words.
    seen = set()
    for score, b in sorted(boxes, reverse=True):
        x, y, r, bot = b
        key = ((x + r) // 10, (y + bot) // 8, (r - x) // 7)
        if key in seen:
            continue
        seen.add(key)
        picked.append(b)
        if len(picked) >= limit:
            break
    return picked


def index(bgr, reader, cancel=lambda: False, limit=180):
    import cv2

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    boxes = lines(gray, limit)
    h, w = gray.shape
    view = []
    for j in range(0, len(boxes), 20):
        if cancel():
            return []
        batch = boxes[j : j + 20]
        for (x, y, r, b), (s, confidence) in zip(batch, reader.read(gray, batch)):
            if s and confidence >= 0.53:
                view.append((x / w, y / h, r / w, b / h, s, confidence))
    return view
