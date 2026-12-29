"""Read-only camera search. Every query is evaluated on one fresh photograph.

All text proposals, confidence values and matching evidence are short-lived.
The API returns a single approximate location or None. It is unsuitable for
click authorization, calibration, identity or unattended data entry.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .panel import photo_box, rectify
from .quick_ocr import check, detailed_lines
from .read_target import Word, bits, lcs
from .watch import same
from .window_panel import WindowPanel
from .window_paper import amount, normalize
from .window_ribbon import RibbonDetector
from .window_units import CaptionReader

MAX_PATCHES = 150


@dataclass(frozen=True, slots=True)
class LensHit:
    box: tuple[float, float, float, float]
    text: str
    confidence: float
    literal: bool


@dataclass(frozen=True, slots=True)
class Observation:
    views: tuple
    complete: bool

    def search(self, target):
        if not self.complete or not supported(target):
            return None
        pooled = [p for group in self.views for p in group]
        winner = match(pooled, target)
        if winner is None or not any(c.isdecimal() for c in target):
            return winner
        # Two *views* must agree on a number. Multiple proposals from the
        # same detector map at one resolution cannot supply two votes.
        votes = 0
        for group in self.views:
            hit = match(group, target)
            if hit and same(winner.box, hit.box):
                votes += 1
                if votes == 2:
                    return winner
        return None


def monetary(text):
    # A documented amount syntax is the only place where comma and dot are
    # equivalent. A numerical suffix, sign, number of decimals, or currency
    # must never be ignored when selecting a complete numeric caption.
    if not any(c.isdecimal() for c in text):
        return None
    return amount(text)


def canonical(text):
    return " ".join(text.strip().casefold().replace("ё", "е").split())


def supported(text):
    if not isinstance(text, str) or len(text) > 72 or not text.isprintable():
        return False
    return 3 <= sum(c.isalnum() for c in text) <= 48


def marks(text):
    return tuple((i, c) for i, c in enumerate("".join(text.split())) if not c.isalnum())


def match(parts, target):
    """Require a unique site, with stricter comparison when digits are visible."""
    if not supported(target):
        return None
    query = Word.parse(target)
    signs = marks(target)
    exact = canonical(target)
    value = monetary(target)
    n = len(query.look)
    candidates = []
    rivals = []
    mask = bits(query.look)
    for p in parts:
        raw = p[4]
        seen = Word.parse(raw)
        if not seen.look:
            continue
        strict = exact == canonical(raw)
        amount_match = value is not None and value == monetary(raw)
        strong = strict or amount_match
        if amount_match:
            score = 1.0
        elif query.digit != seen.digit or signs != marks(raw):
            continue
        else:
            m = len(seen.look)
            if abs(m - n) > max(1, n // 6):
                continue
            overlap = lcs(mask, seen.look)
            score = 2 * overlap / (m + n)
        if score >= 0.75 or query.alt == seen.alt:
            rivals.append(p)
        if p[5] < 0.58:
            continue
        if value is not None and not amount_match:
            continue
        if query.digit and not amount_match and query.look != seen.look:
            continue
        if not strong and (score < 0.82 or n < 5 and score != 1):
            continue
        confidence = 0.60 * score + 0.37 * p[5] + 0.03 * strong
        if confidence >= 0.82:
            candidates.append((confidence, p, strict))
    if not candidates:
        return None
    confidence, p, strict = max(candidates, key=lambda v: v[0])
    if any(not same(p, other) for other in rivals):
        return None
    return LensHit(tuple(p[:4]), p[4], float(confidence), strict)


def packed(crops):
    if not crops:
        return np.zeros((1, 1), np.uint8), []
    shapes = [c.shape for c in crops]
    canvas = np.zeros(
        (sum(h + 2 for h, _ in shapes), max(w for _, w in shapes)), np.uint8
    )
    y = 0
    boxes = []
    for patch in crops:
        h, w = patch.shape
        canvas[y : y + h, :w] = patch
        boxes.append((0, y, w, y + h))
        y += h + 2
    return canvas, boxes


class WindowLens:
    """A small detector and two CTC readers. Predictions never persist to disk."""

    def __init__(self, models="models", *, panel=None):
        root = Path(models)
        cv2.setNumThreads(1)
        self.panel = panel or WindowPanel(root)
        self.detector = RibbonDetector(root / "window_ribbon.onnx")
        self.reader = CaptionReader(root / "window_lens.onnx")
        self.backup = CaptionReader(root / "window_caption.onnx")

    def _read(self, gray, cancel):
        h, w = gray.shape
        ribbons, complete = self.detector.detect(gray, cancel, limit=MAX_PATCHES)
        if not complete:
            return None
        boxes = []
        crops = []
        for i, item in enumerate(ribbons):
            if i % 16 == 0:
                check(cancel)
            xy = item.points()
            box = np.r_[xy.min(0), xy.max(0)] / [w - 1, h - 1, w - 1, h - 1]
            box = box.clip(0, 1)
            if box[0] >= box[2] or box[1] >= box[3]:
                continue
            boxes.append(tuple(map(float, box)))
            crops.append(item.cut(gray, pad=0.19))
        canvas, regions = packed(crops)
        lines = self.reader.read_all(canvas, regions, cancel)
        primary = []
        confirm = []
        for i, (box, (name, p)) in enumerate(zip(boxes, lines, strict=True)):
            if name and p >= 0.43:
                primary.append((*box, name, p))
                if len(name) >= 3 and (p < 0.91 or any(c.isdecimal() for c in name)):
                    confirm.append(i)
        secondary = []
        if confirm:
            ids = [regions[i] for i in confirm]
            extra = self.backup.read_all(canvas, ids, cancel)
            for i, (name, p) in zip(confirm, extra, strict=True):
                if name and p >= 0.43:
                    secondary.append((*boxes[i], name, p))
        return primary, secondary

    def _display(self, frame, q, cancel, width):
        screen, inv = rectify(frame, q, width)
        gray = normalize(cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY))
        h, w = gray.shape
        check(cancel)
        boxes = detailed_lines(gray, MAX_PATCHES + 1)
        if len(boxes) > MAX_PATCHES:
            return []
        lines = self.reader.read_all(gray, boxes, cancel)
        return [
            (*photo_box(inv, [x / w, y / h, r / w, b / h]), s, p)
            for (x, y, r, b), (s, p) in zip(boxes, lines, strict=True)
            if s and p >= 0.43
        ]

    def observe(self, frame, cancel=lambda: False):
        check(cancel)
        if (
            not isinstance(frame, np.ndarray)
            or frame.dtype != np.uint8
            or frame.ndim != 3
            or frame.shape[2] != 3
            or min(frame.shape[:2]) < 32
            or min(frame.shape[:2]) > 1080
            or max(frame.shape[:2]) > 1920
        ):
            raise ValueError("Expected BGR camera frame")
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.size > 1024 * 1024:
            scale = (1024 * 1024 / gray.size) ** 0.5
            gray = cv2.resize(
                gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
        lines = self._read(gray, cancel)
        if lines is None:
            return Observation((), False)
        groups = list(lines)
        q = self.panel.find(frame, cancel)
        if q is None:
            alternative = self.panel.find(np.ascontiguousarray(frame[:, ::-1]), cancel)
            if alternative is not None:
                q = alternative[[1, 0, 3, 2]]
                q[:, 0] = 1 - q[:, 0]
        if q is not None:
            groups.append(self._display(frame, q, cancel, 720))
            groups.append(self._display(frame, q, cancel, 904))
        check(cancel)
        return Observation(tuple(groups), True)

    def locate(self, frame, query, cancel=lambda: False):
        check(cancel)
        if not supported(query):
            return None
        result = self.observe(frame, cancel).search(query)
        check(cancel)
        return result
