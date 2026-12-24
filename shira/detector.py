"""Compact one-pass candidate detector. Returns boxes without inventing names."""

from __future__ import annotations

import cv2
import numpy as np

from .language import Element
from .ocr import session
from .roles import ROLES

WIDTH = 960
HEIGHT = 480
STRIDE = 4


def iou(a, b):
    x, y, r, f = a
    u, v, t, z = b
    size = max(0.0, min(r, t) - max(x, u)) * max(0.0, min(f, z) - max(y, v))
    return size / max(1.0e-10, (r - x) * (f - y) + (t - u) * (z - v) - size)


def decode(pred, threshold=0.23, limit=180):
    logits = pred[0]
    score = 1 / (1 + np.exp(-np.clip(logits, -45.0, 45.0)))
    peaks = cv2.dilate(score, np.ones((3, 3), np.uint8))
    idx = np.flatnonzero((peaks == score) & (score >= threshold))
    if not len(idx):
        return []
    idx = idx[np.argsort(-score.reshape(-1)[idx])[: limit * 2]]
    height, width = score.shape
    points = np.column_stack(np.unravel_index(idx, (height, width)))
    y, x = points.T
    z = pred[:, y, x].T
    centers = (points[:, ::-1] + z[:, 1:3].clip(-0.25, 1.25)) / [width, height]
    sizes = np.exp(z[:, 3:5].clip(-1.0, 6.0)) / [width, height]
    boxes = np.clip(
        np.concatenate((centers - sizes * 0.5, centers + sizes * 0.5), 1), 0.0, 1.0
    )
    classes = np.argmax(z[:, 5:], axis=1)
    out = []
    for box, k, s in zip(boxes, classes, score[y, x]):
        if box[2] - box[0] < 0.002 or box[3] - box[1] < 0.003:
            continue
        b = tuple(map(float, box))
        if any(iou(b, old[0]) > 0.62 for old in out):
            continue
        out.append((b, int(k), float(s)))
        if len(out) >= limit:
            break
    return out


class Detector:
    def __init__(self, path, threads=3):
        self.net = session(path, threads)

    def __call__(self, image, threshold=0.23):
        x = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        pred = self.net.run(
            None,
            {"image": (x.transpose(2, 0, 1)[None].astype(np.float32) - 127.5) / 127.5},
        )[0][0]
        return [
            (Element("", ROLES[k], box, source="detector"), conf)
            for box, k, conf in decode(pred, threshold)
        ]


def fuse(nodes, regions):
    """Join an anonymous region only to compatible OCR text at its own center."""
    from dataclasses import replace

    result = []
    seen = set()
    for node in nodes:
        if node.source != "ocr":
            result.append(node)
            continue
        a, b, c, d = node.box
        x, y = (a + c) / 2, (b + d) / 2
        options = []
        for i, (el, conf) in enumerate(regions):
            u, v, r, s = el.box
            if (
                u <= x <= r
                and v <= y <= s
                and conf > 0.31
                and (r - u) < max(0.07, 5 * (c - a))
                and (s - v) < max(0.06, 4 * (d - b))
            ):
                options.append((conf + iou(el.box, node.box), i, el))
        if options:
            _, i, el = max(options)
            seen.add(i)
            node = replace(node, role=el.role)
        result.append(node)
    return result + [
        el for i, (el, conf) in enumerate(regions) if i not in seen and conf > 0.52
    ]
