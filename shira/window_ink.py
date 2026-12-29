"""Normalise camera crops where dim text sits beside a high contrast border."""

from __future__ import annotations

import cv2
import numpy as np


def side_ink(gray):
    """Use a per-column background and preserve the direction of contrast."""
    h, w = gray.shape
    if min(h, w) < 5:
        return None
    margin = max(1, h // 9)
    edges = np.r_[gray[:margin], gray[-margin:]].astype(np.float32)
    bg = np.median(edges, axis=0)
    blur = cv2.GaussianBlur(bg[None, :], (0, 0), max(1.15, h * 0.32))[0]
    centred = gray.astype(np.float32) - blur
    area = centred[h // 4 : h - h // 4, max(1, w // 13) : w - max(1, w // 13)].ravel()
    q = max(1, len(area) // 11)
    ordered = np.partition(area, [q, -q])
    dark, light = -float(ordered[q]), float(ordered[-q])
    strength = max(dark, light)
    if strength < 10:
        return None
    if dark > light:
        centred = -centred
    high = max(strength * 1.1, 18.0)
    out = cv2.convertScaleAbs(np.maximum(0, centred - high * 0.075), alpha=255 / high)
    return out


def surface(gray):
    """Erase narrow border rules outside the writing on one deskewed crop."""
    ink = side_ink(gray)
    if ink is None:
        return gray
    h, w = ink.shape
    threshold = ink >= 105
    lines = threshold.mean(1)
    start = max(1, h // 4)
    stop = h - start
    for row in range(start):
        if lines[row] >= 0.79:
            ink[: row + 1] = 0
    for row in range(stop, h):
        if lines[row] >= 0.79:
            ink[row:] = 0
    side = min(w // 6, max(1, h // 3))
    vertical = threshold.mean(0)
    for col in range(side):
        if vertical[col] >= 0.77:
            ink[:, : col + 1] = 0
    for col in range(w - side, w):
        if vertical[col] >= 0.77:
            ink[:, col:] = 0
    # Neutral one-pixel border keeps the standard glyph transform from
    # reversing the foreground when contrast is low at the crop edges.
    return cv2.copyMakeBorder(ink, 1, 1, 1, 1, cv2.BORDER_CONSTANT)
