"""A standalone verifier for a single token in a document list."""

import numpy as np

ALPHABETS = ("abcdefghijklmnopqrstuvwxyz", "абвгдеёжзийклмнопрстуфхцчшщъыьэюя")
SYMBOLS = "".join(ALPHABETS) + "0123456789#"
WIDTH = 160


def decode(logits):
    """Use the least confident visible glyph, never average over a typo."""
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
        result.append((chars[i : i + count], float(p) if count else 0.0))
        i += count
    return result


class Names:
    def __init__(self, model):
        from shira.window_units import session

        self.net = session(model)
        if (
            self.net.get_inputs()[0].shape[1:] != [1, 32, WIDTH]
            or self.net.get_outputs()[0].shape[-1] != len(SYMBOLS) + 1
        ):
            raise ValueError("Incompatible token reader")

    def read(self, gray, boxes, heights=(19, 22, 25), *, lang=None):
        from shira.quick_ocr import prepare

        if not 1 <= len(boxes) <= 32 or not 1 <= len(heights) <= 4:
            raise ValueError("Token crop budget")
        x = np.zeros((len(boxes), len(heights), 1, 32, WIDTH), np.float32)
        for i, box in enumerate(boxes):
            for j, height in enumerate(heights):
                im = prepare(gray, box, height, WIDTH - 12)
                if im is None:
                    continue
                h, w = im.shape
                a = (32 - h) // 2
                x[i, j, 0, a : a + h, 5 : 5 + w] = im / 255
        logits = self.net.run(None, {"ink": x.reshape(-1, 1, 32, WIDTH)})[0]
        readings = decode(logits) if lang is None else script_consensus(logits, lang)
        return [
            readings[i : i + len(heights)]
            for i in range(0, len(readings), len(heights))
        ]


def script_consensus(logits, lang):
    """Constrain only the writing system, never the expected word.

    Roman and Cyrillic alphabets share several shapes. Permit only the
    requested script in the candidate reading. Non-letters and the
    rejection glyph retain their probabilities.
    """
    restricted = logits.copy()
    start = 1 if lang else 1 + len(ALPHABETS[0])
    restricted[:, :, start : start + len(ALPHABETS[1 - lang])] = -1000.0
    return decode(restricted)
