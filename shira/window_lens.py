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
from .window_ink import surface
from .window_panel import WindowPanel
from .window_paper import amount, normalize
from .window_ribbon import RibbonDetector
from .window_stripe import pattern, project, read
from .window_units import CaptionReader

MAX_PATCHES = 192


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
    stripes: tuple = ()

    def search(self, target):
        if not self.complete or not supported(target):
            return None
        pooled = [p for group in self.views for p in group]
        winner, conflict = _match(pooled, target)
        if conflict:
            return None
        needle = pattern(target)
        if needle is not None and self.stripes:
            return aligned(self.stripes, needle, target, pooled, winner)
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


def aligned(stripes, needle, target, pooled, strict):
    # Competing sites count even when a caption has no complete greedy
    # decode. Repeated readings of the same crop are a single possible site.
    hits = []
    slots = []
    for group in stripes:
        slot = []
        for stripe in group:
            result = stripe.align(needle)
            if result is not None and result.score >= 0.60:
                hits.append(result)
                slot.append(result)
        slots.append(slot)
    if not hits:
        return strict
    best = max(hits, key=lambda h: h.score)
    score = best.score
    if best.repeated:
        return None
    if strict and not same(best.box, strict.box):
        if score >= 0.70:
            return None
        return strict
    if any(
        v.score >= max(0.67, score - 0.13) and not same(v.box, best.box) for v in hits
    ):
        return None
    if strict and strict.literal:
        return strict
    exact = canonical(best.raw) == canonical(target) and best.boundary
    agreed = (
        sum(
            any(same(h.box, best.box) and h.score >= score - 0.09 for h in group)
            for group in slots
        )
        >= 2
    )
    if not exact and not best.boundary and score < (0.82 if agreed else 0.91):
        return None
    if not exact and len(needle.code) <= 4 and score < 0.91:
        return None
    if not exact and score < (0.73 if agreed and len(needle.code) >= 8 else 0.78):
        return None
    # Software titles may include a slash or punctuation interpreted
    # as a glyph. Only preview the approximate reading when the two
    # crops agree. This route is never entered for a digit query.
    if (
        not exact
        and marks(target) != marks(best.raw)
        and (marks(target) or not agreed or score < 0.81 or len(needle.code) < 7)
    ):
        return None
    if any(c.isdecimal() for c in best.raw):
        return None
    # Avoid reinserting a direct match when another full caption already
    # reads as the same label, e.g. a result inside and outside the panel.
    for p in pooled:
        if (
            p[5] >= 0.50
            and canonical(p[4]) == canonical(target)
            and not same(p, best.box)
        ):
            return None
    return LensHit(best.box, best.raw, best.score, exact)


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
    if not isinstance(text, str) or len(text) > 72:
        return False
    if not text.replace("\xa0", " ").replace("\u202f", " ").isprintable():
        return False
    return 3 <= sum(c.isalnum() for c in text) <= 48


def marks(text):
    return tuple((i, c) for i, c in enumerate("".join(text.split())) if not c.isalnum())


def match(parts, target):
    """Require a unique site, with stricter comparison when digits are visible."""
    return _match(parts, target)[0]


def _match(parts, target):
    if not supported(target):
        return None, False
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
        return None, False
    confidence, p, strict = max(candidates, key=lambda v: v[0])
    if any(not same(p, other) for other in rivals):
        return None, True
    return LensHit(tuple(p[:4]), p[4], float(confidence), strict), False


class WindowLens:
    """A small detector and two compact CTC readers. Predictions never persist to disk."""

    def __init__(self, models="models", *, panel=None):
        root = Path(models)
        cv2.setNumThreads(1)
        self.panel = panel or WindowPanel(root)
        self.detector = RibbonDetector(root / "window_ribbon.onnx")
        self.reader = CaptionReader(root / "window_lens.onnx")
        self.ink = CaptionReader(root / "window_ink.onnx")

    def _read(self, gray, cancel):
        h, w = gray.shape
        ribbons, complete = self.detector.detect(gray, cancel, limit=MAX_PATCHES)
        if not complete:
            return None
        stripes = []
        groups = []
        for name, pad, net in (("slim", 0.12, self.reader), ("ink", 0.19, self.ink)):
            crops = []
            for i, item in enumerate(ribbons):
                if i % 12 == 0:
                    check(cancel)
                crop = item.cut(gray, pad=pad)
                crops.append(surface(crop) if name == "ink" else crop)
            output = read(net, (h, w), ribbons, crops, cancel)
            group = []
            strands = []
            for item, (line, p, stripe) in zip(ribbons, output, strict=True):
                if stripe:
                    strands.append(stripe)
                if line and p >= 0.43:
                    box = project(item, (h, w), 0.0, 1.0)
                    if box[0] < box[2] and box[1] < box[3]:
                        group.append((*box, line, p))
            groups.append(group)
            stripes.append(strands)
        return groups, tuple(stripes)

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
        groups, stripes = lines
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
        return Observation(tuple(groups), True, stripes)

    def locate(self, frame, query, cancel=lambda: False):
        check(cancel)
        if not supported(query):
            return None
        result = self.observe(frame, cancel).search(query)
        check(cancel)
        return result
