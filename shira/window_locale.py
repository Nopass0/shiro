"""Local variants of a find/replace field name, guarded by visible context.

This wrapper never changes the exact-label path. Its optional translations
use the same frozen image scorer as an ordinary explicit field request.
"""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from .quick_ocr import check
from .window_control import route
from .window_features import _match
from .window_select import WindowSelect
from .window_text import Cue, _unit

# Caption sets in the English and Russian resources of common dialogs.
FIND = ("что", "образец", "find what")
REPLACE = ("чем", "заменить на", "replace with")
CONTEXT = tuple(
    tuple(_unit(s) for s in group)
    for group in (
        ("найти далее", "find next"),
        ("заменить все", "replace all"),
        ("с учетом регистра", "учитывать регистр", "match case"),
        ("только слово целиком", "слово целиком", "match whole word only"),
    )
)


def family(cue):
    if route(cue) != "field" or cue.anchor:
        return ()
    if cue.primary in (*FIND, "поиск", "поиска", "что найти", "искомое слово"):
        return FIND
    if cue.primary in (*REPLACE, "замена", "замены", "текст замены", "заменить"):
        return REPLACE
    return ()


def search_context(frame):
    """Require at least two independent visible lines from a search dialog."""
    matched = []
    if not frame.n:
        return False
    for aliases in CONTEXT:
        scores = _match(aliases, frame.words)
        overlap = 0.74 * scores[:, 9] + 0.26 * scores[:, 10]
        idx = int(overlap.argmax())
        if overlap[idx] >= 0.78 and all(
            np.max(np.abs(frame.points[idx] - p)) > 8 for p in matched
        ):
            matched.append(frame.points[idx])
            if len(matched) >= 2:
                return True
    return False


def edit_surface(gray, hint):
    """A wide white edit interior helps reject raised Find/Replace buttons."""
    h, w = gray.shape
    l, t, r, b = np.rint(np.asarray(hint.box) * [w, h, w, h]).astype(int)
    if r - l < 3 * (b - t) or b - t < 8:
        return False
    inner = gray[t + 2 : b - 2, l + 2 : r - 2]
    return bool(inner.size and np.mean(inner >= 248) >= 0.5)


class WindowLocale:
    def __init__(self, models="models", *, choices=None):
        self.choices = choices if choices is not None else WindowSelect(models)
        self.base = self.choices.base

    def clear(self):
        self.choices.clear()

    def suggest(self, bgr, query, *, threshold=None, cancel=lambda: False):
        cue = Cue.parse(query)
        names = family(cue)
        if not names:
            return self.choices.suggest(bgr, query, threshold=threshold, cancel=cancel)
        if threshold is None:
            threshold = self.base.scorer.threshold
        if not 0 <= threshold <= 1:
            raise ValueError("Threshold must lie in [0,1]")
        try:
            control = self.choices.control
            # Warm up and validate through the public path. Reuse only the
            # OCR index built synchronously for this image and this query.
            direct = self.choices.suggest(bgr, query, threshold=0, cancel=cancel)
            check(cancel)
            frame = (
                control._cache[2]
                if control._cache is not None
                else control._edits(np.ascontiguousarray(bgr), cancel)
            )
            supported = search_context(frame)
            check(cancel)
            if not supported:
                return direct if direct and direct.confidence >= threshold else None
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            candidates = {}
            for caption in names:
                check(cancel)
                candidate = control.scorer.field(
                    frame, gray, Cue.parse(f'Click the "{caption}" field')
                )
                if not candidate or not edit_surface(gray, candidate):
                    continue
                existing = candidates.get(candidate.point)
                if existing is None or candidate.confidence > existing.confidence:
                    candidates[candidate.point] = candidate
            check(cancel)
            if not candidates:
                return None
            best = max(candidates.values(), key=lambda h: h.confidence)
            # Do not let a translation break a tie between two visible fields.
            if (
                sum(
                    h.confidence >= self.base.scorer.threshold
                    for h in candidates.values()
                )
                > 1
            ):
                best = replace(best, confidence=0.0)
            return best if best.confidence >= threshold else None
        except Exception:
            self.clear()
            raise
        finally:
            if not self.base.ttl:
                self.clear()
