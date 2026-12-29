"""Fast deskewed caption proposals from one unrectified grayscale frame."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .quick_ocr import check
from .window_units import session

STRIDE = 2
HEIGHT = 12.0
LIMIT = 150


def contrast(gray):
    """Centre small strokes around zero and apply a local, bounded gain."""
    local = cv2.boxFilter(gray, -1, (13, 13), borderType=cv2.BORDER_REFLECT101)
    diff = cv2.subtract(gray, local, dtype=cv2.CV_32F)
    amp = cv2.boxFilter(np.abs(diff), -1, (15, 15), borderType=cv2.BORDER_REFLECT101)
    out = diff / (amp * 1.85 + 12.0)
    return out.clip(-2.0, 2.0)


@dataclass(frozen=True, slots=True)
class Ribbon:
    x: float
    y: float
    w: float
    h: float
    cosine: float
    sine: float
    score: float

    def points(self):
        a = self.cosine * self.w * 0.5
        b = self.sine * self.w * 0.5
        c = -self.sine * self.h * 0.5
        d = self.cosine * self.h * 0.5
        return np.float32(
            [
                [self.x - a - c, self.y - b - d],
                [self.x + a - c, self.y + b - d],
                [self.x + a + c, self.y + b + d],
                [self.x - a + c, self.y - b + d],
            ]
        )

    def cut(self, gray, pad=0.25):
        height = int(max(12, min(50, self.h * (1 + 2 * pad))))
        width = int(
            max(8, min(680, (self.w / self.h + 2 * pad) * height / (1 + 2 * pad)))
        )
        sx = (self.w + 2 * pad * self.h) / width
        sy = self.h * (1 + 2 * pad) / height
        dx, dy = -(width - 1) * 0.5, -(height - 1) * 0.5
        a, b = self.cosine * sx, self.sine * sx
        c, d = -self.sine * sy, self.cosine * sy
        matrix = np.float32(
            [[a, c, self.x + dx * a + dy * c], [b, d, self.y + dx * b + dy * d]]
        )
        return cv2.warpAffine(
            gray,
            matrix,
            (width, height),
            flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )


def decode(z, *, threshold=0.43, limit=LIMIT):
    prob = 1 / (1 + np.exp(-z[0].clip(-30, 30)))
    mask = (prob >= threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return [], True
    # Bound CPU work on hostile patterns before processing individual regions.
    ids = np.flatnonzero((stats[:, 4] >= 4) & (stats[:, 2] >= 3))
    ids = ids[ids > 0]
    if len(ids) > limit * 4:
        return [], False
    ribbons = []
    for i in ids:
        x, y, w, h, area = map(int, stats[i])
        row, col = np.nonzero(labels[y : y + h, x : x + w] == i)
        row += y
        col += x
        weights = prob[row, col]
        mean = float(weights.mean())
        if mean < max(0.70, threshold + 0.05):
            continue
        heights = HEIGHT * np.exp(z[2, row, col].clip(-1.65, 1.70))
        height = float(np.median(heights))
        slope = z[3, row, col] * 0.45
        sx = float(np.median(slope))
        u = STRIDE * col + (STRIDE - 1) / 2
        v = STRIDE * row + (STRIDE - 1) / 2 - heights * z[1, row, col]
        cx = float(u.mean())
        cy = float(v.mean())
        dx, dy = u - cx, v - cy
        guard = height**2 * area * 0.40
        # Ridge regression with the measured text slope as a local prior.
        slope = float(np.clip((dx @ dy + guard * sx) / (dx @ dx + guard), -0.83, 0.83))
        cos = (1.0 + slope**2) ** -0.5
        sin = slope * cos
        span = dx * cos + dy * sin
        left, right = float(span.min()), float(span.max())
        width = right - left + 2.0 + height * 0.77
        if not 1.0 <= width / height <= 36 or width < 8:
            continue
        centre = 0.5 * (left + right)
        ribbons.append(
            Ribbon(cx + centre * cos, cy + centre * sin, width, height, cos, sin, mean)
        )
    ribbons.sort(key=lambda item: -item.score)
    return ribbons[:limit], len(ribbons) <= limit


class RibbonDetector:
    def __init__(self, path):
        self.net = session(path)
        if self.net.get_inputs()[0].name != "light":
            raise ValueError("Unexpected line detector")

    def detect(self, gray, cancel=lambda: False, *, limit=LIMIT):
        check(cancel)
        h, w = gray.shape
        if (
            gray.dtype != np.uint8
            or min(h, w) < 32
            or max(h, w) > 2304
            or h * w > 3_145_728
        ):
            raise ValueError("bad grayscale image")
        plane = contrast(gray)
        padded = cv2.copyMakeBorder(plane, 0, -h % 8, 0, -w % 8, cv2.BORDER_CONSTANT)
        check(cancel)
        z = self.net.run(None, {"light": padded[None, None]})[0][0]
        check(cancel)
        result = decode(z[:, : h // 2, : w // 2], limit=limit)
        check(cancel)
        return result
