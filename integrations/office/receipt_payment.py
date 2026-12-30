"""Роль подписи на строке кассового чека, независимо от буквенного OCR и QR."""

from __future__ import annotations

import numpy as np

from shira.window_units import session

from .thermal import WIDTH, patch

SCALES = ((18, 1.0), (22, 1.0), (23, 0.91))


class Payment:
    def __init__(self, weights):
        self.net = session(weights)
        info = self.net.get_inputs()[0]
        if (
            info.name != "ink"
            or info.shape[1:] != [1, 28, WIDTH]
            or self.net.get_outputs()[0].shape[-1] != 3
        ):
            raise ValueError("Неверная модель назначения строки")

    def read(self, gray, boxes):
        if not 0 <= len(boxes) <= 24:
            raise ValueError("Слишком много подписей")
        if not boxes:
            return []
        n = len(SCALES)
        batch = np.zeros((n * len(boxes), 1, 28, WIDTH), np.float32)
        present = np.zeros(n * len(boxes), bool)
        for i, box in enumerate(boxes):
            for j, (height, factor) in enumerate(SCALES):
                ink = patch(gray, box, height, factor)
                if ink is not None:
                    h, w = ink.shape
                    x = (WIDTH - w) // 2
                    y = (28 - h) // 2
                    batch[n * i + j, 0, y : y + h, x : x + w] = ink
                    present[n * i + j] = True
        logits = self.net.run(None, {"ink": batch})[0]
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        p[~present] = (1.0, 0.0, 0.0)
        return np.median(p.reshape(-1, n, 3), axis=1)
