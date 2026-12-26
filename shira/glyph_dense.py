"""Optional contour selection for small buttons among large text fragments."""

from __future__ import annotations

import cv2
import numpy as np

from .glyph_contours import regions
from .glyphs import (
    Glyphs,
    _color_plane,
    _color_regions,
    _deduplicate,
    _describe_pixels,
    _glyphs,
    _gray,
    _tile,
)


def _priorities(gray, boxes):
    """Estimate how well each shape is separated from neighbouring strokes."""
    h, w = gray.shape
    edge = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    _, mask = cv2.threshold(edge, 24, 1, cv2.THRESH_BINARY)
    integral = cv2.integral(mask)
    x, y, r, b = np.asarray(boxes, dtype=np.int32).T

    def ink(left, top, right, bottom):
        return (
            integral[bottom, right]
            - integral[top, right]
            - integral[bottom, left]
            + integral[top, left]
        )

    # Text tends to have neighbours in the immediate horizontal margins.
    # A toolbar can have a rule just above/below it, hence the smaller weight.
    left = ink(np.maximum(0, x - 4), y, x, b)
    right = ink(r, y, np.minimum(w, r + 4), b)
    above = ink(x, np.maximum(0, y - 3), r, y)
    below = ink(x, b, r, np.minimum(h, b + 3))
    l = r - x
    t = b - y
    border = 0.65 * (left + right) / np.maximum(1, 8 * t) + 0.35 * (
        above + below
    ) / np.maximum(1, 6 * l)
    isolation = np.clip(1.0 - 2.6 * border, 0, 1.0)
    compact = np.minimum(l, t) / np.maximum(l, t)
    size = np.minimum(1.0, np.minimum(l, t) / 18.0)
    return 0.65 * isolation + 0.12 * compact + 0.23 * size


def _dense_boxes(gray, plane):
    raw = regions(gray, limit=1250)
    color = _color_regions(plane)
    if not raw and not color:
        return []
    # Keep a quota of the usual large controls and detached stroke clusters.
    # The remaining budget is shared by isolated compact and colored glyphs.
    candidates = raw + color
    priority = _priorities(gray, candidates)
    priority[: min(len(raw), 96)] += 1.0
    priority[len(raw) :] += 0.14
    seen = set()
    kept = []
    for i in np.argsort(-priority, kind="stable"):
        box = candidates[i]
        x, y, r, b = box
        key = ((x + r) // 10, (y + b) // 10, (r - x) // 12, (b - y) // 12)
        if key in seen:
            continue
        seen.add(key)
        kept.append(box)
        if len(kept) >= 320:
            break
    return kept


def dense_candidates(engine: Glyphs, bgr, limit=180):
    """Use the same encoder and API while prioritizing isolated strokes."""
    gray = _gray(bgr)
    if limit <= 0 or min(gray.shape) < 6:
        return []
    plane = _color_plane(bgr)
    boxes = _dense_boxes(gray, plane)
    if not boxes:
        return []
    p, desc = _describe_pixels(engine.net, [_tile(gray, plane, b) for b in boxes])
    return _deduplicate(_glyphs(boxes, gray.shape, p, desc), limit)
