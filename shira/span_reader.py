"""A fixed-size, extractive question reader. The only possible output is a slice of the input."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WINDOW = 192
QUERY = 52
OVERLAP = 48
MAX_PIECE = 44
MAX_WINDOWS = 13
MODEL = "span.onnx"


@dataclass
class Window:
    ids: list[int]
    start: int
    offsets: list[tuple[int, int]]

    def targets(self, ranges):
        out = []
        for begin, end in ranges:
            if self.offsets[0][0] <= begin < end <= self.offsets[-1][1]:
                left = next(
                    (i for i, (_, v) in enumerate(self.offsets) if v > begin), -1
                )
                right = next(
                    (
                        i
                        for i in range(len(self.offsets) - 1, -1, -1)
                        if self.offsets[i][0] < end
                    ),
                    -1,
                )
                if left >= 0 and left <= right < left + MAX_PIECE:
                    out.append((self.start + left, self.start + right))
        return sorted(set(out))


def tokenizer(path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(path))
    tok.no_truncation()
    tok.no_padding()
    return tok


def windows(tok, query, context):
    question = tok.encode(query, add_special_tokens=False).ids
    if not question or len(question) > QUERY:
        return []
    data = tok.encode(context, add_special_tokens=False)
    ids, offsets = data.ids, data.offsets
    prefix = [tok.token_to_id("[CLS]"), *question, tok.token_to_id("[SEP]")]
    remain = WINDOW - len(prefix) - 1
    if len(ids) > remain + (MAX_WINDOWS - 1) * (remain - OVERLAP):
        return []
    out = []
    for i in range(0, len(ids), remain - OVERLAP):
        out.append(
            Window(
                prefix + ids[i : i + remain] + prefix[-1:],
                len(prefix),
                offsets[i : i + remain],
            )
        )
        if i + remain >= len(ids):
            break
    return out


def arrays(rows):
    width = max(len(w.ids) for w in rows)
    ids = np.zeros((len(rows), width), np.int64)
    segment = np.zeros_like(ids)
    for i, w in enumerate(rows):
        ids[i, : len(w.ids)] = w.ids
        segment[i, w.start : len(w.ids) - 1] = 1
    return ids, segment


def expand(text, a, b):
    """Do not truncate a name, date or inflected word at a subword boundary."""
    while a > 0 and text[a - 1].isalnum() and text[a].isalnum():
        a -= 1
    while b < len(text) and text[b - 1].isalnum() and text[b].isalnum():
        b += 1
    return a, b


@dataclass(frozen=True)
class Evidence:
    begin: int
    end: int
    score: float
    margin: float
    boundary: float = 0.0
    certainty: float = 0.0

    def quote(self, source):
        return source[self.begin : self.end]


def rank(text, windows, logits):
    """Compare each window to its own abstention score, then merge overlapping spans."""
    if not len(windows):
        return None
    candidates = {}
    for w, log in zip(windows, logits, strict=True):
        if log.ndim != 2 or log.shape[1] != 2 or len(log) < len(w.ids):
            raise ValueError("span logits")
        if not np.isfinite(log[: len(w.ids)]).all():
            return None
        length = len(w.offsets)
        scores = log[w.start : w.start + length]
        if scores.shape != (length, 2):
            raise ValueError("span logits")
        grid = scores[:, 0, None] + scores[:, 1][None, :] - float(log[0].sum())
        rows, cols = np.ogrid[:length, :length]
        grid[(cols < rows) | (cols >= rows + MAX_PIECE)] = -np.inf
        flat = grid.ravel()
        count = min(len(flat), 12)
        for i in np.argpartition(flat, -count)[-count:]:
            if not np.isfinite(flat[i]):
                continue
            start, stop = divmod(int(i), length)
            a = w.offsets[start][0]
            b = w.offsets[stop][1]
            if not 0 <= a < b <= len(text):
                continue
            a, b = expand(text, a, b)
            value = text[a:b]
            if not re.search(r"\w", value):
                continue
            value = value.casefold().replace("ё", "е")
            item = (float(flat[i]), a, b)
            if value not in candidates or item[0] > candidates[value][0]:
                candidates[value] = item
    if not candidates:
        return None
    best = sorted(candidates.values(), reverse=True)
    score, a, b = best[0]
    other = next((v for v, x, y in best[1:] if x >= b or y <= a), -100.0)
    # A competing *overlap* tests the chosen boundaries rather than its topic.
    # Keeping this separate avoids e.g. treating a missing last name as certainty.
    next_score = best[1][0] if len(best) > 1 else -100.0
    certainty = -np.log(
        np.exp(np.clip(np.asarray([v[0] for v in best]) - score, -100, 0)).sum()
    )
    return Evidence(a, b, score, score - other, score - next_score, float(certainty))


class Reader:
    def __init__(self, base, models, *, filename=MODEL, short_context=None):
        from .ocr import session

        base = Path(base)
        self.short = short_context is not None
        if self.short:
            self.tok, self.table, self.scale = (
                short_context.tok,
                short_context.table,
                short_context.scale,
            )
            # This branch is reserved for a pair of short utterances. The
            # normal document reader still uses all its overlapping windows.
            if self.tok.padding or (
                self.tok.truncation and self.tok.truncation["max_length"] <= 54
            ):
                raise ValueError("unsafe tokenizer for short pairs")
        else:
            self.tok = tokenizer(base / "ru_tokens.json")
            self.table = np.load(
                base / "ru_table.npy", mmap_mode="r", allow_pickle=False
            )
            self.scale = np.load(
                base / "ru_scale.npy", mmap_mode="r", allow_pickle=False
            )
        self.model = session(Path(models) / filename, 1)

    def predict(self, query, text, cancel=lambda: False):
        if len(text) > 1536 or len(query) > 320 or cancel():
            return None
        rows = windows(self.tok, query, text)
        if self.short and (len(rows) != 1 or len(rows[0].offsets) > 54):
            return None
        if not rows:
            return None
        output = []
        for w in rows:
            if cancel():
                return None
            ids, segment = arrays([w])
            x = self.table[ids].astype(np.float32) * self.scale[ids]
            result = self.model.run(
                None,
                {"x": x, "segment": segment, "mask": (ids != 0).astype(np.float32)},
            )[0]
            output.append(result[0])
        return None if cancel() else rank(text, rows, output)
