"""Locate an alphabetic caption inside a sloping CTC line without a second detector."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .quick_ocr import check, prepare
from .read_target import ALTERNATE, LOOKALIKE, bits, lcs
from .window_units import SYMBOLS

# Only applied to non-numeric search. Never use folded digits as a number.
VISUAL = {**LOOKALIKE, **str.maketrans({"и": "u", "п": "n", "г": "r", "д": "d"})}
INDEX = {c: i + 1 for i, c in enumerate(SYMBOLS)}


def visual(text):
    return text.casefold().translate(VISUAL).translate(ALTERNATE)


def aliases():
    groups = {}
    for key, index in INDEX.items():
        groups.setdefault(visual(key), []).append(index)
    return tuple(np.intp(keys) for keys in groups.values() if len(keys) > 1)


GROUPS = aliases()


@dataclass(frozen=True, slots=True)
class Span:
    box: tuple
    raw: str
    score: float
    literal: bool
    boundary: bool
    repeated: bool


def project(ribbon, shape, first, last):
    """Back-project the inferred part, preserving its vertical displacement."""
    h, w = shape
    x = ribbon.cosine * ribbon.w
    y = ribbon.sine * ribbon.w
    centre = 0.5 * (first + last - 1)
    dx = 0.5 * (abs(x) * (last - first) + abs(ribbon.sine) * ribbon.h)
    dy = 0.5 * (abs(y) * (last - first) + abs(ribbon.cosine) * ribbon.h)
    cx = ribbon.x + centre * x
    cy = ribbon.y + centre * y
    return (
        max(0.0, (cx - dx) / (w - 1)),
        max(0.0, (cy - dy) / (h - 1)),
        min(1.0, (cx + dx) / (w - 1)),
        min(1.0, (cy + dy) / (h - 1)),
    )


def span(probabilities):
    """Local start, global query alignment. Each step consumes a letter."""
    m, n = probabilities.shape
    costs = [0.0] * (m + 1)
    origins = list(range(m + 1))
    for row in probabilities.T:
        step = [costs[0] - 0.57]
        start = [origins[0]]
        for j, amount in enumerate(row.tolist()):
            advance = costs[j] + 1.32 * amount - 0.32
            extra = step[j] - 0.43
            missing = costs[j + 1] - 0.57
            if advance >= extra and advance >= missing:
                step.append(advance)
                start.append(origins[j])
            elif extra >= missing:
                step.append(extra)
                start.append(start[j])
            else:
                step.append(missing)
                start.append(origins[j + 1])
        costs, origins = step, start
    end = int(np.argmax(costs))
    return origins[end], end, costs[end] / max(1, n)


@dataclass(frozen=True, slots=True)
class Pattern:
    literal: str
    code: tuple[int, ...]
    mask: dict
    short: str


def pattern(text):
    plain = "".join(c for c in text.casefold().replace("ё", "е") if c.isalnum())
    if not plain.isalpha() or len(plain) < 4 or any(c not in INDEX for c in plain):
        return None
    key = visual(plain)
    return Pattern(plain, tuple(INDEX[c] for c in plain), bits(key), key)


@dataclass(frozen=True, slots=True)
class Stripe:
    source: object
    shape: tuple
    raw: str
    positions: np.ndarray
    letters: list
    visual: str
    score: float
    likelihood: np.ndarray

    def align(self, needle: Pattern):
        n, m = len(needle.code), len(self.letters)
        if m < max(3, 0.72 * n) or lcs(needle.mask, self.visual) * 3 < n:
            return None
        start, end, fit = span(self.likelihood[:, needle.code])
        if fit < 0.32 or end <= start:
            return None
        left = self.letters[start]
        right = self.letters[end - 1]
        raw = self.raw[left : right + 1]
        before = self.raw[left - 1] if left else ""
        after = self.raw[right + 1 : right + 2]
        boundary = not before.isalnum() and not after.isalnum()
        simple = "".join(c for c in raw if c.isalnum())
        exact = simple == needle.literal and boundary
        if simple.isdecimal():
            return None
        first = (
            0 if left == 0 else 0.5 * (self.positions[left - 1] + self.positions[left])
        )
        last = (
            1
            if right == len(self.raw) - 1
            else 0.5 * (self.positions[right] + self.positions[right + 1])
        )
        box = project(self.source, self.shape, float(first), float(last))
        if not box[0] < box[2] or not box[1] < box[3]:
            return None
        overlap = 2 * lcs(needle.mask, self.visual[start:end]) / (n + end - start)
        score = (
            0.63 * fit + 0.21 * overlap + 0.12 * self.score + 0.04 * self.source.score
        )
        if before.isalnum():
            score -= 0.025
        if after.isalnum():
            score -= 0.025
        # Multiple full occurrences on a single ribbon are not one point.
        repeated = self.visual.count(needle.short) > 1
        return Span(box, raw, float(score), exact, boundary, repeated)


def collapse(ribbon, shape, logits):
    top = logits.argmax(1)
    emit = (top != 0) & (top != np.r_[0, top[:-1]])
    ids = top[emit]
    raw = "".join(SYMBOLS[c - 1] for c in ids)
    indices = [i for i, c in enumerate(raw) if c.isalnum()]
    if not indices:
        return "", 0.0, None
    scores = logits[emit]
    scores -= scores.max(1, keepdims=True)
    avg = float((1 / np.exp(scores).sum(1)).mean())
    if len(indices) < 3 or avg < 0.3:
        return raw.strip(), avg, None
    steps = np.flatnonzero(emit)
    unit = (steps - steps[0]) / (steps[-1] - steps[0])
    prob = np.exp(0.55 * scores[indices])
    for ids in GROUPS:
        prob[:, ids] = prob[:, ids].max(1, keepdims=True)
    key = visual("".join(raw[i] for i in indices))
    stripe = Stripe(ribbon, shape, raw, unit, indices, key, avg, prob)
    return raw.strip(), avg, stripe


def read(reader, shape, ribbons, patches, cancel):
    """Batch equal-height patches and retain only emitted scores in this frame."""
    out = [("", 0.0, None)] * len(patches)
    cells = []
    for i, im in enumerate(patches):
        if i % 12 == 0:
            check(cancel)
        data = prepare(im, (0, 0, *im.shape[::-1]), 22, 372)
        if data is not None:
            cells.append((i, data))
    cells.sort(key=lambda v: v[1].shape[1])
    for j in range(0, len(cells), 10):
        check(cancel)
        batch = cells[j : j + 10]
        width = min(384, ((batch[-1][1].shape[1] + 31) // 16) * 16)
        x = np.zeros((len(batch), 1, 32, width), np.float32)
        for k, (_, im) in enumerate(batch):
            h, w = im.shape
            y = (32 - h) // 2
            x[k, 0, y : y + h, 5 : 5 + w] = im / 255.0
        logits = reader.net.run(None, {"ink": x})[0]
        for (i, im), scores in zip(batch, logits, strict=True):
            out[i] = collapse(ribbons[i], shape, scores[: (im.shape[1] + 15) // 4])
    check(cancel)
    return out
