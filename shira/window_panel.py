"""Jointly verify monitor corners proposed by the small display heatmap network.

This component estimates geometry only. It has no translation, OCR, interaction
or device access. No information from preceding frames enters a prediction.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import cv2
import numpy as np

from .panel import SIZE, Panel, polygon
from .quick_ocr import check

FORMAT = 1
PEAKS = 3
CHOICES = np.asarray(list(product(range(PEAKS), repeat=4)), dtype=np.int32)
CORNERS = np.arange(4)
SUPPORT = np.stack(np.meshgrid(np.arange(-2, 3), np.arange(-2, 3)), -1).reshape(25, 2)
STEPS = np.linspace(0.06, 0.94, 24, dtype=np.float32)[None, None, :, None]
RING = np.array([-0.095, -0.045, -0.017, 0.017, 0.045, 0.095], np.float32)
HIDDEN = 24


def _peaks(maps):
    """At most three separated local modes per corner, with the old mode first."""
    _, h, w = maps.shape
    xy = np.empty((4, PEAKS, 2), dtype=np.int32)
    kernel = np.ones((5, 5), np.uint8)
    valid = np.zeros((4, PEAKS), dtype=bool)
    for i, plane in enumerate(maps):
        y, x = np.where(plane == cv2.dilate(plane, kernel))
        take = np.argsort(-plane[y, x], kind="stable")[:PEAKS]
        xy[i] = [x[take[0]], y[take[0]]]
        xy[i, : len(take)] = np.column_stack([x[take], y[take]])
        valid[i, : len(take)] = True
    points = xy[:, :, None, :] + SUPPORT
    x, y = points[..., 0], points[..., 1]
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    weights = maps[CORNERS[:, None, None], y.clip(0, h - 1), x.clip(0, w - 1)]
    heights = weights[:, :, 12]
    masses = np.exp((weights - heights[:, :, None]) * 1.12) * inside
    sums = masses.sum(-1)
    refined = ((masses[..., None] * points).sum(-2) / sums[..., None] + 0.5) / [w, h]
    probs = (
        sums / np.exp((maps - heights[:, 0, None, None]) * 1.12).sum((1, 2))[:, None]
    )
    probs *= np.exp((heights - heights[:, :1]) * 1.12)
    return refined.astype(np.float32), heights, probs, valid


def _quads(z, shape):
    peaks, heights, probs, valid = _peaks(z[:4])
    indices = CHOICES[valid[CORNERS, CHOICES].all(1)]
    q = peaks[CORNERS, indices]
    # Same convexity, minimum area and ordering checks as the final homography.
    vec = np.roll(q, -1, axis=1) - q
    nxt = np.roll(vec, -1, axis=1)
    cross = vec[..., 0] * nxt[..., 1] - vec[..., 1] * nxt[..., 0]
    ok = (cross.min(1) >= 0.008) & (np.linalg.norm(vec, axis=2).min(1) >= 0.06)
    ok &= (cross[:, 0] + cross[:, 2]) >= 0.07
    ok &= q[:, 0, 0] + q[:, 3, 0] < q[:, 1, 0] + q[:, 2, 0]
    ok &= q[:, 0, 1] + q[:, 1, 1] < q[:, 2, 1] + q[:, 3, 1]
    px = vec * np.float32(shape)
    lengths = np.maximum(1.0, np.linalg.norm(px, axis=2))
    unit = px / lengths[:, :, None]
    cosine = np.abs((unit * np.roll(unit, -1, axis=1)).sum(-1))
    ok &= cosine.max(1) < 0.89
    ok &= np.abs(unit[:, ::2, 0]).min(1) > 0.38
    ok &= np.abs(unit[:, 1::2, 1]).min(1) > 0.38
    pick = indices[ok]
    return (
        q[ok],
        heights[CORNERS, pick],
        probs[CORNERS, pick],
        heights[:, :1].T,
        cosine[ok],
        lengths[ok],
        unit[ok],
    )


def _sample(image, grid):
    shape = grid.shape[:-1]
    points = grid * np.float32(image.shape[1::-1]) - 0.5
    return cv2.remap(
        image,
        points.reshape(-1, 24, 2),
        None,
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    ).reshape(shape)


def candidates(photo, z):
    """Features for compact corner groups, no OCR calls or text coordinates."""
    h, w = photo.shape[:2]
    q, heights, mass, best, cosine, lengths, unit = _quads(z, (w, h))
    if not len(q):
        return q, np.empty((0, WIDTH), np.float32)
    sides = np.roll(q, -1, axis=1) - q
    along = q[:, :, None, :] + STEPS * sides[:, :, None, :]
    middle = q.mean(axis=1, keepdims=True)
    offsets = middle - (q + 0.5 * sides)
    normal = np.stack([-unit[..., 1], unit[..., 0]], -1)
    distance = (normal * offsets * np.float32([w, h])).sum(-1).clip(1)
    movement = normal * distance[..., None] * 2 / np.float32([w, h])
    ring = (
        along[:, :, None]
        + movement[:, :, None, None, :] * RING[None, None, :, None, None]
    )
    mask = 1 / (1 + np.exp(-np.clip(z[4], -20, 20)))
    on = _sample(mask, ring).mean(-1)
    center = _sample(mask, (along + middle[:, :, None, :]) * 0.5).mean(-1)
    gray = cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY)
    ink = _sample(gray, ring).astype(np.float32) / 255.0
    edge = np.abs(ink[:, :, 2:] - ink[:, :, :-2])
    contrast = edge.max(2)
    strength = contrast.mean(-1)
    support = (contrast > 0.12).mean(-1)
    interior = ink[:, :, 4:].mean(axis=(2, 3))
    exterior = ink[:, :, :2].mean(axis=(2, 3))
    energy = (heights - best) * 0.125
    extent = q.max(1) - q.min(1)
    aspect = np.log((lengths[:, 0] + lengths[:, 2]) / (lengths[:, 1] + lengths[:, 3]))
    pair = np.abs(np.log(lengths[:, :2] / lengths[:, 2:]))
    slope = np.abs(
        np.stack((unit[:, 0, 1], unit[:, 1, 0], unit[:, 2, 1], unit[:, 3, 0]), 1)
    )
    spread = unit[:, :2, :] + unit[:, 2:, :]
    kink = np.linalg.norm(spread, axis=2)
    limits = np.minimum(q, 1.0 - q)
    margin = limits.min(axis=(-2, -1))
    border = (limits < 0.025).sum(axis=(-2, -1))
    corners = (limits.min(-1) < 0.025).sum(-1)
    # A bright keyboard can supply a plausible lower edge. A true screen
    # border usually produces a coherent step at one common offset along a
    # whole side, including both ends. Sample this separately from the mask.
    polarity = ink[:, :, 3:, :] - ink[:, :, :3, :]
    strongest = np.abs(polarity.mean(-1)).max(2)
    contrast_floor = np.partition(contrast, 5, axis=-1)[:, :, 5]
    half = np.abs(polarity.reshape(len(q), 4, 3, 2, 12).mean(-1)).min(-1).max(-1)
    columns = [
        extent,
        aspect[:, None],
        np.abs(aspect[:, None] - 0.46),
        pair,
        kink,
        margin[:, None],
        border[:, None],
        corners[:, None],
    ]
    for val in (
        mass,
        heights * 0.1,
        energy,
        cosine,
        slope,
        center,
        on[:, :, 0],
        on[:, :, 2],
        on[:, :, 3],
        on[:, :, 5],
        on[:, :, 5] - on[:, :, 0],
        strength,
        support,
        interior,
        exterior,
        interior - exterior,
        strongest,
        contrast_floor,
        half,
    ):
        columns.append(np.stack([val.min(1), val.mean(1), val.max(1)], axis=1))
    x = np.column_stack(columns).astype(np.float32)
    return q, x


WIDTH = 68


def scores(weights, features):
    x = ((features - weights["mean"]) * weights["scale"]).clip(-6, 6)
    z = x @ weights["w"] + weights["b"]
    h = z / (1 + np.exp(-np.clip(z, -40.0, 40.0)))
    logits = h @ weights["head"] + weights["bias"]
    return 1.0 / (1 + np.exp(-np.clip(logits, -40.0, 40.0)))


@dataclass(frozen=True, slots=True)
class Proposal:
    quad: np.ndarray
    score: float


class WindowPanel:
    """Estimate a display rectangle with one optional crop on uncertain frames."""

    def __init__(self, root=Path("models"), *, panel=None):
        root = Path(root)
        self.panel = panel or Panel(root / "panel.onnx")
        with np.load(root / "window_panel.npz", allow_pickle=False) as bank:
            if int(bank["version"]) != FORMAT:
                raise ValueError("unknown corner verifier")
            shapes = {
                "mean": (WIDTH,),
                "scale": (WIDTH,),
                "w": (WIDTH, HIDDEN),
                "b": (HIDDEN,),
                "head": (HIDDEN,),
                "bias": (),
                "threshold": (),
            }
            self.weights = {key: bank[key] for key in shapes}
        for name, shape in shapes.items():
            a = self.weights[name]
            if a.dtype != np.float32 or a.shape != shape or not np.isfinite(a).all():
                raise ValueError("invalid panel weights")
        self.threshold = float(self.weights["threshold"])
        if not 0.0 < self.threshold <= 1.0:
            raise ValueError("invalid threshold")

    def check_maps(self, photo, maps):
        quads, x = candidates(photo, maps)
        if not len(quads):
            return None
        confidence = scores(self.weights, x)
        best = int(np.argmax(confidence))
        try:
            q = polygon(quads[best])
        except ValueError:
            return None
        return Proposal(q, float(confidence[best]))

    def find(self, photo, cancel=lambda: False):
        check(cancel)
        z = self.panel.maps(photo)
        check(cancel)
        proposal = self.check_maps(photo, z)
        check(cancel)
        if proposal is None:
            return None
        if proposal.score >= self.threshold:
            return proposal.quad
        if proposal.score < 0.12:
            return None
        # A keyboard or a wallpaper can attract a distant bottom corner.
        # Check a doubtful group at a larger scale, once. Both predictions
        # must still agree in the original photograph's coordinate system.
        h, w = photo.shape[:2]
        low, high = proposal.quad.min(0), proposal.quad.max(0)
        pad = (high - low) * 0.36
        x, y = np.int32(np.maximum(0, (low - pad) * [w, h]))
        r, b = np.int32(np.minimum([w, h], (high + pad) * [w, h]))
        if (r - x) * (b - y) > 0.95 * w * h or min(r - x, b - y) < 80:
            return None
        patch = photo[y:b, x:r]
        second = self.check_maps(patch, self.panel.maps(patch))
        check(cancel)
        if second is None or second.score < 0.95:
            return None
        result = (
            second.quad * np.float32([r - x - 1, b - y - 1]) + np.float32([x, y])
        ) / np.float32([w - 1, h - 1])
        if np.linalg.norm((result - proposal.quad) * SIZE, axis=1).max() > 10:
            return None
        try:
            return polygon(result)
        except ValueError:
            return None
