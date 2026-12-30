"""Bounded, local fact extraction on an eligible, single chat message.

Weights only produce two tags and literal offsets into the current input.
No dialogue tokens, other records or system instructions are involved.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL = "recollect.onnx"
NAMES = ["none", "storage", "time", "place", "owner", "pet", "name", "likes", "home"]
MODES = ["other", "tell", "ask", "erase"]
FIELDS = len(NAMES) + len(MODES) + 4
MAX_TOKENS = 54
MAX_TEXT = 200


@dataclass(frozen=True)
class Reading:
    kind: str
    mode: str
    subject: str
    value: str
    kind_gap: float
    mode_gap: float
    subject_gap: float
    value_gap: float


def read_input(tok, line):
    if not isinstance(line, str) or not 1 <= len(line) <= MAX_TEXT:
        return None
    encoded = tok.encode(line)
    if not 3 <= len(encoded.ids) <= MAX_TOKENS:
        return None
    return encoded


def indices(encoded, span, body):
    if not span:
        return 0, 0
    i = body.index(span)
    j = i + len(span)
    ids = [k for k, (a, b) in enumerate(encoded.offsets) if b > i and a < j]
    if not ids or encoded.offsets[ids[0]][0] != i or encoded.offsets[ids[-1]][1] != j:
        return None
    return ids[0], ids[-1]


def winner(logits):
    k = int(logits.argmax())
    peak = float(logits[k])
    if len(logits) < 2:
        return k, 0.0
    m = np.partition(logits, -2)
    return k, round(peak - float(m[-2]), 4)


def decode(encoded, line, y):
    n = len(encoded.ids)
    if n < 3 or y.shape != (n, FIELDS) or not np.isfinite(y).all():
        return None
    a, kg = winner(y[0, : len(NAMES)])
    b, mg = winner(y[0, len(NAMES) : -4])
    intervals = []
    for k in (-4, -2):
        l, gl = winner(y[:-1, k])
        r, gr = winner(y[:-1, k + 1])
        if bool(l) != bool(r) or l > r or r - l > 22:
            return None
        begin = encoded.offsets[l][0]
        end = encoded.offsets[r][1]
        if (begin and line[begin - 1].isalnum() and line[begin].isalnum()) or (
            end and end < len(line) and line[end - 1].isalnum() and line[end].isalnum()
        ):
            return None
        intervals.append((begin, end, line[begin:end], min(gl, gr)))
    (lo, hi, subject, sg), (i, j, value, vg) = intervals
    if max(lo, i) < min(hi, j):
        return None
    return Reading(NAMES[a], MODES[b], subject, value, kg, mg, sg, vg)


class Reader:
    def __init__(self, base: Path, models: Path, *, shared=None):
        from .ocr import session
        from .span_reader import tokenizer

        if (
            shared is not None
            and (
                not shared.tok.truncation
                or shared.tok.truncation["max_length"] > MAX_TOKENS
            )
            and not shared.tok.padding
        ):
            # The router drops input beyond 96. Our check requires <=54, so
            # a truncated utterance cannot turn into a valid span. Never
            # change the other consumer's padding/truncation configuration.
            self.tok, self.table, self.scale = shared.tok, shared.table, shared.scale
        else:
            self.tok = tokenizer(base / "ru_tokens.json")
            self.table = np.load(
                base / "ru_table.npy", allow_pickle=False, mmap_mode="r"
            )
            self.scale = np.load(
                base / "ru_scale.npy", allow_pickle=False, mmap_mode="r"
            )
        self.net = session(models / MODEL, 1)

    def read(self, line):
        data = read_input(self.tok, line)
        if data is None:
            return None
        ids = np.asarray([data.ids])
        x = self.table[ids].astype(np.float32) * self.scale[ids]
        y = self.net.run(None, {"x": x, "mask": (ids != 0).astype(np.float32)})[0]
        return decode(data, line, y[0])
