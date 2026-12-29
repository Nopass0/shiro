"""One-frame, read-only search with bounded local re-reading of faint labels.

The extra passes share the original caption networks. They never run for
unseen digits, incomplete observations or a successful first response. Re-reading a
different crop cannot make a duplicated location unique. No frame cache or
external OCR is used.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from .panel import polygon
from .quick_ocr import check
from .watch import same
from .window_ink import surface
from .window_lens import (
    MAX_PATCHES,
    Observation,
    WindowLens,
    _match,
    canonical,
    monetary,
    supported,
)
from .window_panel import WindowPanel
from .window_ribbon import RibbonDetector
from .window_stripe import pattern, project, read
from .window_units import CaptionReader

MAX_REGIONS = 8
MAX_LINES = 256


class SwiftDetector(RibbonDetector):
    """Use the faster network to read dense scenes fully or abstain."""

    def detect(self, gray, cancel=lambda: False, *, limit=MAX_PATCHES):
        # WindowLens asks for a standard frame budget. Do not trim an
        # overfull detector map or feed incomplete sets into the matcher.
        return super().detect(
            gray,
            cancel,
            limit=MAX_LINES if limit == MAX_PATCHES else min(MAX_LINES, limit),
        )


def candidates(views, needle):
    """Favour plausible text spans and decline repeated or ambiguous sites."""
    regions = {}
    confident = []
    for group in views.stripes:
        for stripe in group:
            span = stripe.align(needle)
            if span is None or span.score < 0.36:
                continue
            if span.repeated:
                return []
            if span.score >= 0.60:
                confident.append(span)
            regions[stripe.source] = max(span.score, regions.get(stripe.source, 0.0))
    if not regions or len(regions) > MAX_REGIONS:
        return []
    if confident:
        first = max(confident, key=lambda p: p.score)
        if any(not same(p.box, first.box) for p in confident):
            return []
    return sorted(regions, key=regions.get, reverse=True)


def rerun(gray, seeds, reader, cancel, *, tight):
    patches, boxes = [], []
    for seed in seeds:
        check(cancel)
        if tight:
            # Reduce the influence of a nearby bright edge or the next row.
            region = replace(seed, w=seed.w - 0.12 * seed.h, h=0.88 * seed.h)
            im = surface(region.cut(gray, pad=0.12))
        else:
            region = seed
            crop = region.cut(gray, pad=0.05)
            im = cv2.addWeighted(
                crop, 1.65, cv2.GaussianBlur(crop, (5, 5), 1.1), -0.65, 0
            )
        patches.append(im)
        boxes.append(region)
    output = read(reader, gray.shape, boxes, patches, cancel)
    lines, stripes = [], []
    for item, (text, p, stripe) in zip(boxes, output, strict=True):
        if stripe is not None:
            stripes.append(stripe)
        if text and p >= 0.43:
            box = project(item, gray.shape, 0.0, 1.0)
            if box[0] < box[2] and box[1] < box[3]:
                lines.append((*box, text, p))
    return lines, stripes


def digits(s):
    return "".join(c for c in s if c.isdecimal())


def exact_value(target, raw):
    value = monetary(target)
    return canonical(target) == canonical(raw) or (
        value is not None and monetary(raw) == value
    )


def retry_number(frame, target, winner):
    """Both original heads must already agree on all digits and one label.

    A second rendering can verify a letter confusable with a different glyph.
    It cannot add or delete a digit, repair an amount or introduce a new site.
    """
    if winner is None or not exact_value(target, winner.text):
        return None
    expected = digits(target)
    if len(expected) < 3 or len(frame.base.stripes) != 2:
        return None
    seed = None
    exact = False
    for group in frame.base.stripes:
        local = []
        for stripe in group:
            box = project(stripe.source, frame.gray.shape, 0.0, 1.0)
            if not same(box, winner.box):
                continue
            if digits(stripe.raw) != expected or stripe.score < 0.80:
                return None
            if exact_value(target, stripe.raw):
                exact = True
            local.append(stripe.source)
        if len(local) != 1 or seed is not None and seed != local[0]:
            return None
        seed = local[0]
    if not exact:
        return None
    for engine, tight in ((frame.slim, False), (frame.ink, True)):
        lines, _ = rerun(frame.gray, [seed], engine, frame.cancel, tight=tight)
        if len(lines) != 1:
            return None
        item = lines[0]
        if (
            item[5] < 0.88
            or not exact_value(target, item[4])
            or not same(item, winner.box)
        ):
            return None
    check(frame.cancel)
    return winner


def lit_screen(gray):
    """Recover a single bright quadrangle after the panel model abstains."""
    h, w = gray.shape
    w, h = max(w // 3, 32), max(h // 3, 32)
    small = cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)
    for cutoff in (145, 188):
        _, mask = cv2.threshold(small, cutoff, 255, cv2.THRESH_BINARY)
        quads = []
        for path in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
            0
        ]:
            area = cv2.contourArea(path)
            if not 0.04 * w * h < area < 0.78 * w * h:
                continue
            poly = cv2.approxPolyDP(path, 0.021 * cv2.arcLength(path, True), True)
            if len(poly) != 4 or not cv2.isContourConvex(poly):
                continue
            if abs(area / cv2.contourArea(poly) - 1) > 0.09:
                continue
            coords = poly.reshape(-1, 2)
            points = coords / [w - 1, h - 1]
            if np.any((points <= 0.004) | (points >= 0.996)):
                continue
            dx, dy = (coords - np.mean(coords, 0)).T
            points = points[np.argsort(np.arctan2(dy, dx))]
            choices = []
            for rotation in range(4):
                try:
                    q = polygon(np.roll(points, rotation, 0))
                except ValueError:
                    continue
                a, b, c, d = q * np.array([w, h])
                x = (b - a) + (c - d)
                y = (d - a) + (c - b)
                alignment = x[0] / np.linalg.norm(x) + y[1] / np.linalg.norm(y)
                if alignment > 1.3:
                    choices.append((alignment, q))
            if choices:
                quads.append(max(choices, key=lambda pair: pair[0])[1])
        if quads:
            return quads[0] if len(quads) == 1 else None
    return None


def verified(answer, target, view, *, retry=False):
    if answer is None:
        return None
    if digits(target):
        # Different readings of the same identifier can agree in two
        # projections yet contradict the larger direct crop. Reject ties.
        number = digits(target)
        head = canonical(target).rstrip("0123456789").strip()
        for group in view.views[:2]:
            for other in group:
                if other[5] < 0.88 or not same(other, answer.box):
                    continue
                raw = other[4]
                observed = digits(raw)
                if len(observed) != len(number) or observed == number:
                    continue
                if (
                    monetary(target) is not None
                    and monetary(raw) is not None
                    or canonical(raw).rstrip("0123456789").strip() == head
                ):
                    return None
        return answer
    if answer.literal:
        return answer
    needle = pattern(target)
    if needle is None:
        return answer
    if len(needle.code) <= 4:
        # A fragment of a longer token often looks like a short command.
        # Only accept a fuzzy reading with a boundary in both original
        # readers and a strong confirmation in the close-up.
        if not retry or len(view.stripes) < 4 or answer.confidence < 0.93:
            return None
        for group in view.stripes[:2]:
            if not any(
                (span := s.align(needle)) is not None
                and span.boundary
                and not span.repeated
                and span.score >= 0.72
                and not digits(span.raw)
                and same(span.box, answer.box)
                for s in group
            ):
                return None
        return answer
    if not retry:
        return answer
    # A speculative close-up cannot by itself justify fuzzy text elsewhere.
    # Require supporting evidence from the other reader or the original.
    supporting = 0
    for group in view.stripes:
        for stripe in group:
            span = stripe.align(needle)
            if (
                span is not None
                and span.score >= 0.55
                and not span.repeated
                and same(span.box, answer.box)
            ):
                supporting += 1
                break
    return answer if supporting >= 2 else None


@dataclass(frozen=True, slots=True)
class Frame:
    base: Observation
    gray: np.ndarray
    slim: CaptionReader
    ink: CaptionReader
    cancel: Callable[[], bool]

    @property
    def complete(self):
        return self.base.complete

    def search(self, target):
        check(self.cancel)
        found = self.base.search(target)
        if found is not None or not self.complete or not supported(target):
            return verified(found, target, self.base)
        winner, conflict = _match(
            [v for group in self.base.views for v in group], target
        )
        if conflict:
            return None
        if digits(target):
            return retry_number(self, target, winner)
        needle = pattern(target)
        if needle is None:
            return None
        seeds = candidates(self.base, needle)
        if not seeds:
            return None
        extra = []
        for net, tight in ((self.slim, False), (self.ink, True)):
            extra.append(rerun(self.gray, seeds, net, self.cancel, tight=tight))
        # Keep every original proposal, including non-winning competitors.
        augmented = Observation(
            self.base.views + tuple(v[0] for v in extra),
            True,
            self.base.stripes + tuple(v[1] for v in extra),
        )
        answer = verified(augmented.search(target), target, augmented, retry=True)
        check(self.cancel)
        return answer


class SwiftLens(WindowLens):
    def __init__(self, models="models", *, panel=None):
        root = Path(models)
        cv2.setNumThreads(1)
        self.panel = panel or WindowPanel(root)
        self.detector = SwiftDetector(root / "window_swift.onnx")
        self.reader = CaptionReader(root / "window_lens.onnx")
        self.ink = CaptionReader(root / "window_ink.onnx")

    def observe(self, frame, cancel=lambda: False):
        view = super().observe(frame, cancel)
        check(cancel)
        # Compute a fresh grayscale plane on the same grid as WindowLens.
        # Keeping it on the result avoids retaining pixels in the long-lived model.
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if gray.size > 1024 * 1024:
            scale = (1024 * 1024 / gray.size) ** 0.5
            gray = cv2.resize(
                gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
            )
        check(cancel)
        if view.complete and len(view.views) == 2:
            q = lit_screen(gray)
            if q is not None:
                extra = tuple(
                    self._display(frame, q, cancel, width) for width in (720, 904)
                )
                view = Observation(view.views + extra, True, view.stripes)
        check(cancel)
        return Frame(view, gray, self.reader, self.ink, cancel)


def allow_preview(view, target, answer):
    """Veto contradictory numbers and distinct occurrences inside longer lines.

    This is a post-evaluation safeguard for the camera UI. It may only
    withdraw a proposal. Neither reading nor location is repaired.
    """
    import re

    if answer is None or not view.complete:
        return False
    # Apply the existing digit veto symmetrically to the rectified views.
    if digits(target) and len(view.views) > 2:
        rectified = Observation(view.views[2:], True)
        if verified(answer, target, rectified) is None:
            return False
    literal = re.compile(r"(?<!\w)" + re.escape(canonical(target)) + r"(?!\w)")
    for group in view.views:
        for item in group:
            if item[5] < 0.58:
                continue
            text = canonical(item[4])
            matches = literal.findall(text)
            if not matches:
                continue
            if len(matches) > 1:
                return False
            if same(item, answer.box):
                continue
            # A full line can enclose an aligned substring at the *same*
            # visual site. Its size by itself does not constitute a repeat.
            x = (answer.box[0] + answer.box[2]) * 0.5
            y = (answer.box[1] + answer.box[3]) * 0.5
            if not item[0] <= x <= item[2] or not item[1] <= y <= item[3]:
                return False
    return True


class PreviewLens(SwiftLens):
    """Read-only preview with additional post-evaluation abstentions."""

    def locate(self, frame, query, cancel=lambda: False):
        if not supported(query):
            return None
        view = self.observe(frame, cancel)
        answer = view.search(query)
        if not allow_preview(view.base, query, answer):
            answer = None
        check(cancel)
        return answer
