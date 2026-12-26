"""Quantized multilabel reader for short Russian office instructions.

Input is a single instruction or clause. Features are generated in memory.
The format contains no sentences, screen data, vocabulary or executable pickle.
"""

from __future__ import annotations

import re
import zlib
from pathlib import Path

import numpy as np

TAGS = (
    "brief",
    "identity",
    "mail",
    "newest",
    "approved",
    "download",
    "pair",
    "verify",
    "recover",
    "summary",
    "revision",
    "accepted",
    "zone",
    "team",
    "descending",
    "book",
    "report",
    "draft",
    "attach",
    "export",
    "review",
    "local",
    "stop",
    "click",
    "find",
    "mail_query",
    "sort",
    "up",
    "down",
    "back",
    "unsafe",
    "other",
)
BUCKETS = 16384
MAX_WORDS = 90
WORD = re.compile(r"[а-яёa-z]+|\d+", re.IGNORECASE)


def features(line):
    """Hashed, signed and length-normalized lexical and character n-grams."""
    words = WORD.findall(line.lower().replace("ё", "е"))[:MAX_WORDS]
    values = {}

    def put(term, gain):
        digest = zlib.crc32(term.encode("utf8"))
        k = digest % BUCKETS
        v = -gain if digest & (1 << 28) else gain
        values[k] = values.get(k, 0.0) + v

    prev = ""
    for word in words:
        if word[0].isdigit():
            word = "#"
        if prev:
            put("b" + prev + " " + word[:4], 0.8)
        prev = word[:4]
        put("w" + word, 1.1)
        if len(word) > 3:
            put("p" + word[:4], 1.05)
            put("s" + word[:6], 0.75)
        text = "^" + word + "$"
        for i in range(len(text) - 2):
            put("c" + text[i : i + 3], 0.55)
            if i < len(text) - 3:
                put("g" + text[i : i + 4], 0.4)
    ids = np.fromiter(values, dtype=np.int32, count=len(values))
    x = np.fromiter(values.values(), dtype=np.float32, count=len(values))
    return ids, x * (4.0 / max(1.0, float(np.linalg.norm(x))))


class Reader:
    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as w:
            if (
                w.files != ["version", "tags", "weights", "scale", "bias"]
                or w["version"].shape != ()
                or int(w["version"]) != 1
                or w["tags"].tolist() != list(TAGS)
            ):
                raise ValueError("Несовместимая версия модели поручений.")
            self.w, self.scale, self.bias = w["weights"], w["scale"], w["bias"]
        n = len(TAGS)
        if (
            self.w.shape != (BUCKETS, n)
            or self.w.dtype != np.int8
            or self.scale.shape != (n,)
            or self.bias.shape != (n,)
            or self.scale.dtype != np.float32
            or self.bias.dtype != np.float32
            or not np.isfinite(self.bias).all()
            or not np.isfinite(self.scale).all()
            or np.any(self.scale <= 0)
            or np.any(self.scale > 2.0)
        ):
            raise ValueError("Не удалось проверить веса модели поручений.")
        for arr in (self.w, self.scale, self.bias):
            arr.flags.writeable = False

    def scores(self, text):
        ids, x = features(text)
        logits = self.bias + (x @ self.w[ids]) * self.scale
        p = 1 / (1 + np.exp(-np.clip(logits, -30, 30)))
        return dict(zip(TAGS, p.tolist(), strict=True))
