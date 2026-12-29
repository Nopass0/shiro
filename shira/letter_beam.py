"""Small Russian CTC decoder. No fixed command grammar and no word substitution.

Every returned sequence was actually visited in the acoustic lattice. A path
with a repeated label may only grow across a blank. All scores in one frame
share a positive scaling constant that cancels when comparing hypotheses.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

ALPHABET = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя "
SPACE, BLANK = 33, 34
SYM = tuple(bytes([i]) for i in range(BLANK))
NORMALIZE = bytes.maketrans(bytes([6]), bytes([5]))


def text(path):
    return "".join(ALPHABET[i] for i in path).strip()


def paths(rows, width=10, cutoff=7.0):
    """Return (encoded labels, log-likelihood relative to acoustic best)."""
    if not 0 < width <= 64 or len(rows) > 1100:
        raise ValueError("beam bounds")
    scores = np.asarray(rows, dtype=np.float64)
    if (
        scores.ndim != 2
        or scores.shape[1] != BLANK + 1
        or not np.isfinite(scores).all()
    ):
        raise ValueError("invalid log probabilities")
    scores = scores - scores.max(axis=1, keepdims=True)
    # Clip only during candidate selection. An existing label or blank can
    # always stay, even when its likelihood drops below the branching limit.
    probs = np.exp(scores)
    emissions = [[] for _ in range(len(scores))]
    yy, xx = np.nonzero(scores[:, :BLANK] >= -cutoff)
    for t, c in zip(yy.tolist(), xx.tolist()):
        emissions[t].append(c)
    # key -> (total, mass ending in a blank)
    beam = {b"": (1.0, 1.0)}
    for row, labels in zip(probs.tolist(), emissions):
        p_blank = row[BLANK]
        if not labels:
            beam = {s: (v[0] * p_blank, v[0] * p_blank) for s, v in beam.items()}
            continue
        if len(labels) > 6:
            labels = sorted(labels, key=row.__getitem__, reverse=True)[:6]
        advanced = {}
        for seq, (total, blank) in beam.items():
            n = total * p_blank
            same = (total - blank) * row[seq[-1]] if seq else 0.0
            add = advanced.get(seq)
            advanced[seq] = [n + same + (add[0] if add else 0.0), n]
            for c in labels:
                src = blank if seq and seq[-1] == c else total
                if src:
                    formed = seq + SYM[c]
                    px = src * row[c]
                    current = advanced.get(formed)
                    if current is None:
                        advanced[formed] = [px, 0.0]
                    else:
                        current[0] += px
        ranked = sorted(advanced, key=lambda s: advanced[s][0], reverse=True)[:width]
        peak = advanced[ranked[0]][0]
        if not peak:
            raise ValueError("zero acoustic mass")
        floor = peak * 1e-8
        beam = {
            s: (advanced[s][0] / peak, advanced[s][1] / peak)
            for s in ranked
            if advanced[s][0] > floor
        }
    combined = {}
    for s, (tot, _) in beam.items():
        key = s.translate(NORMALIZE).strip(SYM[SPACE])
        combined[key] = combined.get(key, 0.0) + tot
    value = max(combined.values())
    return sorted(
        ((s, math.log(p / value)) for s, p in combined.items()), key=lambda x: -x[1]
    )


class AcousticLanguage:
    """Character MLP scores only the contexts in this particular beam."""

    def __init__(self, model):
        with np.load(Path(model), allow_pickle=False) as z:
            emb, w1, b1, w2, b2, w3, b3 = (
                z[f"p{i}"].astype(np.float32) for i in range(7)
            )
        if (
            emb.shape != (35, 20)
            or w1.shape != (128, 180)
            or b1.shape != (128,)
            or w2.shape != (96, 128)
            or b2.shape != (96,)
            or w3.shape != (34, 96)
            or b3.shape != (34,)
        ):
            raise ValueError("unexpected letter model")
        self.b1, self.w2, self.b2, self.w3, self.b3 = b1, w2.T, b2, w3.T, b3
        self.table = np.stack([emb @ w.T for w in np.split(w1, 9, axis=1)], axis=0)

    def evaluate(self, seqs):
        if not seqs:
            return np.empty(0)
        contexts = {}
        choices = []
        lens = [0]
        blank = bytes([BLANK]) * 9
        for line in seqs:
            whole = blank + line + SYM[SPACE]
            for i in range(9, len(whole)):
                prefix = whole[i - 9 : i]
                idx = contexts.setdefault(prefix, len(contexts))
                choices.append(idx * 34 + whole[i])
            lens.append(len(choices))
        keys = np.frombuffer(b"".join(contexts), dtype=np.uint8).reshape(-1, 9)
        x = self.table[np.arange(9), keys].sum(1) + self.b1
        y = np.maximum(x, 0.0) @ self.w2 + self.b2
        z = np.maximum(y, 0.0) @ self.w3 + self.b3
        z -= z.max(1, keepdims=True)
        z -= np.log(np.exp(z).sum(1, keepdims=True))
        costs = z.reshape(-1)[choices]
        return np.add.reduceat(costs, lens[:-1], dtype=np.float64)
