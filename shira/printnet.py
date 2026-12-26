"""Compact CPU screen reader, CTC index zero is the blank."""

from __future__ import annotations

import numpy as np

ALPHABET = "abcdefghijklmnopqrstuvwxyzабвгдежзийклмнопрстуфхцчшщъыьэюя0123456789 "
TABLE = {c: i + 1 for i, c in enumerate(ALPHABET)}


def label(s):
    seq = " ".join(
        "".join(
            c if c in TABLE else " " for c in s.casefold().replace("ё", "е")
        ).split()
    )
    return [TABLE[c] for c in seq]


def greedy(scores):
    out = []
    for row in scores:
        ids = row.argmax(-1)
        chosen = (ids != 0) & (ids != np.r_[0, ids[:-1]])
        text = "".join(ALPHABET[i - 1] for i in ids[chosen]).strip()
        out.append((text, float(row.max(1)[chosen].mean()) if chosen.any() else 0.0))
    return out
