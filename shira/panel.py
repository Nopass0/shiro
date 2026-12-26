"""Single-frame screen geometry, normalized TL, TR, BR, BL in photograph space."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .ocr import session

SIZE = (256, 160)
UNIT = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)


def polygon(quad):
    q = np.asarray(quad, np.float32)
    if q.shape != (4, 2) or not np.isfinite(q).all() or q.min() < 0 or q.max() > 1:
        raise ValueError("corners")
    edges = np.roll(q, -1, axis=0) - q
    nxt = np.roll(edges, -1, axis=0)
    cross = edges[:, 0] * nxt[:, 1] - edges[:, 1] * nxt[:, 0]
    if (cross < 0.008).any() or np.linalg.norm(edges, axis=1).min() < 0.06:
        raise ValueError("degenerate panel")
    if (
        cv2.contourArea(q) < 0.035
        or q[0, 0] + q[3, 0] >= q[1, 0] + q[2, 0]
        or q[0, 1] + q[1, 1] >= q[2, 1] + q[3, 1]
    ):
        raise ValueError("panel order")
    return q


def decode(z):
    h, w = z.shape[1:]
    x, y = np.meshgrid(np.arange(w), np.arange(h))
    xy = np.stack([x, y], -1).reshape(-1, 2)
    logits = z[:4].reshape(4, -1).astype(np.float64)
    peak = xy[logits.argmax(1)]
    support = np.abs(xy[None] - peak[:, None]).max(-1) <= 2
    probs = np.exp(1.12 * (logits - logits.max(1, keepdims=True)))
    sums = (probs * support).sum(1)
    mass = sums / probs.sum(1)
    quad = (((probs * support) @ xy / sums[:, None] + 0.5) / [w, h]).astype(np.float32)
    return quad, mass


def mask_iou(quad, mask):
    h, w = mask.shape
    poly = np.zeros((h * 4, w * 4), np.uint8)
    cv2.fillConvexPoly(
        poly, np.int32(np.rint((quad * [w, h] * 4 - 0.5) * 16)), 255, shift=4
    )
    poly = cv2.resize(poly, (w, h), interpolation=cv2.INTER_AREA) > 127
    return float(np.count_nonzero(mask & poly) / max(1, np.count_nonzero(mask | poly)))


@dataclass
class Estimate:
    quad: np.ndarray
    agreement: float
    mass: float

    def trusted(self):
        try:
            polygon(self.quad)
        except ValueError:
            return False
        return self.agreement >= 0.77 and self.mass > 0.43


class Panel:
    def __init__(self, path, threads=1):
        self.net = session(path, threads)

    def maps(self, photo):
        small = cv2.resize(photo, SIZE, interpolation=cv2.INTER_AREA)
        x = small.transpose(2, 0, 1)[None].astype(np.float32) / 127.5 - 1
        return self.net.run(None, {"frame": x})[0][0]

    def estimate(self, photo):
        z = self.maps(photo)
        q, mass = decode(z)
        return Estimate(q, mask_iou(q, z[4] > 0), float(mass.min()))

    def find(self, photo):
        pick = self.estimate(photo)
        return pick.quad if pick.trusted() else None


def rectify(photo, quad, width=1440, aspect=16 / 9):
    q = polygon(quad)
    h, w = photo.shape[:2]
    if not (240 <= width <= 1920 and 0.38 <= aspect <= 3.65):
        raise ValueError("screen size")
    width = min(width, round(aspect * 1920))
    height = round(width / aspect)
    dst = UNIT * [width - 1, height - 1]
    points = q * [w - 1, h - 1]
    mat = cv2.getPerspectiveTransform(points.astype(np.float32), dst.astype(np.float32))
    screen = cv2.warpPerspective(
        photo,
        mat,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return screen, cv2.getPerspectiveTransform(UNIT, q)


def photo_box(inv, box):
    x, y, r, b = box
    corners = np.float32([[x, y], [r, y], [r, b], [x, b]])[None]
    pts = cv2.perspectiveTransform(corners, inv)[0].clip(0, 1)
    return np.concatenate([pts.min(0), pts.max(0)]).tolist()
