"""Fast classification of candidate screen regions, including their context."""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from .ocr import session

ROLES = ("link", "button", "entry", "menu", "text", "check", "icon")


def patch(image, box):
    x, y, r, b = box
    h, w = image.shape[:2]
    left, top, right, bottom = [round(a * l) for a, l in zip(box, [w, h, w, h])]
    width = max(1, right - left)
    height = max(1, bottom - top)
    start = max(0, left - width // 8)
    stop = min(w, right + width // 8)
    up = max(0, top - height // 2)
    down = min(h, bottom + height // 2)
    area = image[up:down, start:stop]
    if not area.size:
        raise ValueError("empty proposal")
    geom = np.array(
        [
            (x + r) / 2,
            (y + b) / 2,
            r - x,
            b - y,
            min(1.0, width / 460.0),
            min(1.0, height / 80.0),
            np.log(max(0.025, width / height)) / 4.0,
        ],
        np.float32,
    )
    return cv2.resize(area, (48, 24), interpolation=cv2.INTER_AREA), geom


class Roles:
    def __init__(self, path, threads=1):
        self.net = session(path, threads)

    def map(self, image, nodes):
        if not nodes:
            return []
        pairs = [patch(image, n.box) for n in nodes]
        x, g = map(np.stack, zip(*pairs))
        z = self.net.run(
            None,
            {
                "image": x.astype(np.float32).transpose(0, 3, 1, 2) / 127.5 - 1.0,
                "geo": g,
            },
        )[0]
        probs = np.exp(z - z.max(1, keepdims=True))
        probs /= probs.sum(1, keepdims=True)
        return [(ROLES[row.argmax()], float(row.max())) for row in probs]

    def refine(self, image, nodes, confidence=0.70):
        return [
            replace(n, role=r) if n.source == "ocr" and p >= confidence else n
            for n, (r, p) in zip(nodes, self.map(image, nodes))
        ]
