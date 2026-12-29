"""Read complete numeric crops, including separators, without a language prior."""

from __future__ import annotations

import numpy as np

from .quick_ocr import check, prepare
from .window_units import session

# '#' is a rejection glyph, never a wildcard or a substitute digit.
SYMBOLS = "0123456789 .,+-₽$€/%:#"
WIDTH = 176


def decode(logits):
    """Report the weakest non-blank CTC glyph. A mean can hide a bad digit."""
    ids = np.argmax(logits, axis=2)
    first = ids != 0
    first[:, 1:] &= ids[:, 1:] != ids[:, :-1]
    rows, steps = np.nonzero(first)
    codes = ids[rows, steps]
    scores = logits[rows, steps]
    scores -= scores[np.arange(len(codes)), codes, None]
    confidences = 1.0 / np.exp(scores).sum(axis=1)
    confidence = np.ones(len(logits), np.float32)
    np.minimum.at(confidence, rows, confidences)
    counts = np.bincount(rows, minlength=len(logits))
    chars = "".join(SYMBOLS[c - 1] for c in codes)
    result = []
    i = 0
    for count, p in zip(counts, confidence, strict=True):
        result.append((chars[i : i + count].strip(), float(p) if count else 0.0))
        i += count
    return result


class Numbers:
    def __init__(self, model):
        self.net = session(model)
        info = self.net.get_inputs()[0]
        if (
            info.name != "ink"
            or info.shape[1:] != [1, 32, WIDTH]
            or self.net.get_outputs()[0].shape[-1] != 1 + len(SYMBOLS)
        ):
            raise ValueError("Incompatible numeric reader")

    def read(self, gray, boxes, cancel=lambda: False, heights=(20, 24)):
        check(cancel)
        if not 1 <= len(boxes) <= 10 or not 1 <= len(heights) <= 4:
            raise ValueError("Numeric crop budget")
        x = np.zeros((len(boxes), len(heights), 1, 32, WIDTH), np.float32)
        for i, box in enumerate(boxes):
            for j, size in enumerate(heights):
                patch = prepare(gray, box, size, WIDTH - 12)
                if patch is not None:
                    h, w = patch.shape
                    y = (32 - h) // 2
                    x[i, j, 0, y : y + h, 5 : 5 + w] = patch / 255
            check(cancel)
        results = decode(self.net.run(None, {"ink": x.reshape(-1, 1, 32, WIDTH)})[0])
        check(cancel)
        return [
            results[i : i + len(heights)] for i in range(0, len(results), len(heights))
        ]
