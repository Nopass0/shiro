"""Disambiguate е / ё using the pixels aligned to an observed CTC emission.

Never respell a name using the most frequent dictionary entry. The base OCR
does not distinguish these graphemes. The head only restores visible dots.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .printnet import ALPHABET, crop


def letters(scores):
    seq = scores.argmax(-1)
    selected = (seq != 0) & (seq != np.r_[0, seq[:-1]])
    indices = np.flatnonzero(selected)
    text = "".join(ALPHABET[seq[i] - 1] for i in indices)
    return text.strip(), indices[len(text) - len(text.lstrip()) : len(text.rstrip())]


def tile(canvas, step):
    # One CTC output spans four columns. Preserve the top margin for capitals.
    start = int(step) * 4 + 2 - 12
    out = np.zeros((22, 24), np.uint8)
    left = max(0, start)
    right = min(canvas.shape[1], start + 24)
    if right > left:
        out[:, left - start : right - start] = canvas[:22, left:right]
    return out


class Dots:
    def __init__(self, root=Path("models")):
        with np.load(root / "dots.npz", allow_pickle=False) as weights:
            self.w = dict(weights)

    def predict(self, patches):
        x = np.asarray(patches, np.float32).reshape(-1, 528) / 255
        for i in (0, 1, 2):
            x = x @ self.w[f"w{i}"] + self.w[f"b{i}"]
            if i != 2:
                np.maximum(x, 0, out=x)
        return 1 / (1 + np.exp(-np.clip(x[:, 0], -30, 30)))

    def restore(self, model, gray, box, text):
        import unicodedata

        if not text or not text.isalpha() or "е" not in text.casefold():
            return text
        ink = crop(gray, box)
        scores = model.run(None, {"ink": ink[None, None].astype("f") / 255})[0][0]
        word, slots = letters(scores)
        if len(word) != len(text) or word != text.casefold().replace("ё", "е"):
            return text
        ids = [i for i, ch in enumerate(word) if ch == "е"]
        peaks = self.predict([tile(ink, slots[i]) for i in ids])
        out = list(text)
        for i, p in zip(ids, peaks, strict=True):
            if p >= 0.85:
                out[i] = "Ё" if out[i].isupper() else "ё"
        return unicodedata.normalize("NFC", "".join(out))
