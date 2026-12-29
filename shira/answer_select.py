"""Decide whether a *family* of examples supports an answer, on one CPU."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from .reply_match import feature, view

DIMS = 29
HIDDEN = 16
FOREIGN = re.compile(
    r"^(?:линукс|linux|убунту|ubuntu|айфон|iphone|mac|макбук|макос|macos|андроид|android|телефон|планшет|"
    r"автомобил|мотоцикл|самокат|лыж|велосипед)"
)
NONSPECIFIC = re.compile(
    r"^(?:нужн|делат|сдела|появ|случи|явля|будет|проси|можн|обычн|такое|происход|"
    r"завис|станов|котор|сам|разни|удобн|означа|объясн|отлич|прида|берет|назыв|"
    r"лучш|получае|перв|таки|очень|делаю|другой|между|одно|помог|может|проще|"
    r"использ|тоже|дают|компьютер|расска|вообщ|давай|так|функц|этот|како|каки|разн|"
    r"прихо|ведь|мест|игра|выгляд|дают|значи|быват|быва|стоит|потом|подскаж)"
)


def content(v):
    return {s[:4] for s in v[2] if len(s) >= 3 and not NONSPECIFIC.search(s)}


class Families:
    def __init__(self, keys, examples):
        self.keys = list(dict.fromkeys(keys))
        self.examples = [view(q) for q in examples]
        self.starts = np.array([keys.index(key) for key in self.keys])
        self.race = np.array([k.startswith("race.") for k in self.keys])
        self.last = {k: i for i, k in enumerate(keys)}
        self.index = [
            np.arange(i, self.last[k] + 1)
            for i, k in zip(self.starts, self.keys, strict=True)
        ]
        self.n = np.cumsum([len(ix) for ix in self.index])
        self.freq = []
        self.important = []
        for ids in self.index:
            tokens = Counter(w for idx in ids for w in content(self.examples[idx]))
            self.freq.append(tokens)
            self.important.append({k for k, v in tokens.items() if v >= 2})
        self.idf = Counter(t for f in self.freq for t in f)

    def features(self, x, v, embeddings, verifier, active=False, skip=-1, full=False):
        sims = embeddings @ v
        if skip >= 0:
            sims[skip] = -2
        peak = np.maximum.reduceat(sims, self.starts)
        if not active:
            peak[self.race] = -2
        top = np.argsort(-peak)[:5]
        roots = content(x)
        if len(top) < 2 or not roots or peak[top[0]] < 0.44:
            return []
        rows = []
        for i in top[:3]:
            if peak[i] < 0.44:
                break
            ids = self.index[i]
            if skip >= 0:
                ids = ids[ids != skip]
            matches = sorted(ids, key=lambda j: -sims[j])
            if len(matches) < 2:
                continue
            heads = sims[matches]
            views = [self.examples[j] for j in matches]
            overlap = [len(roots & content(b)) for b in views]
            q = np.asarray(
                [feature(x, b, s) for b, s in zip(views, heads, strict=True)],
                np.float32,
            )
            scores = verifier.score(q)
            terms = self.freq[i]
            essential = self.important[i]
            if skip >= 0 or full:
                terms = Counter(t for b in views for t in content(b))
                essential = {k for k, n in terms.items() if n >= 2}
            common = roots & terms.keys()
            consistent = sum(x[8] == b[8] for b in views)
            ids_unique = sum(1 / max(1, self.idf[t]) for t in common)
            off = sum(1 for t in roots if t not in terms)
            next_best = max(peak[j] for j in top if j != i)
            first, second = heads[:2]
            fields = [
                first,
                second,
                heads[:3].mean(),
                heads.mean(),
                first - next_best,
                second - next_best,
                first - second,
                np.max(scores),
                np.mean(scores),
                scores[0],
                q[:, 1].max(),
                q[:, 4].max(),
                q[:, 7].max(),
                q[:, 10].max(),
                q[:, 13].max(),
                q[:, 19].max(),
                float(len(common)) / max(1, len(roots)),
                len(essential & roots) / max(1, len(essential)),
                len(common),
                max(overlap),
                sum(overlap) / len(views),
                ids_unique / max(1, len(roots)),
                ids_unique,
                min(off, 6),
                consistent / len(views),
                float(any(x[7] == b[7] for b in views)),
                float(any(x[6] == b[6] for b in views)),
                float(any(FOREIGN.search(s) for s in x[1])),
                len(essential & roots),
            ]
            rows.append((i, fields))
        return rows


class Select:
    KEYS = ("center", "scale", "w", "b", "read", "bias")
    SHAPES = ((DIMS,), (DIMS,), (HIDDEN, DIMS), (HIDDEN,), (HIDDEN,), (1,))

    def __init__(self, source):
        with np.load(source, allow_pickle=False) as model:
            self.net = tuple(model[k] for k in self.KEYS)
        if (
            tuple(v.shape for v in self.net) != self.SHAPES
            or np.any(self.net[1] <= 0)
            or not all(v.dtype == np.float32 and np.isfinite(v).all() for v in self.net)
        ):
            raise ValueError("invalid answer selector")

    def scores(self, features):
        mu, sd, w, b, read, bias = self.net
        return np.tanh(((features - mu) / sd).clip(-4, 4) @ w.T + b) @ read + bias[0]

    def choose(self, rows, cut=1.5, eligible=lambda _: True):
        if not rows:
            return None
        x = np.asarray([r[1] for r in rows], np.float32)
        logits = self.scores(x)
        if not np.isfinite(logits).all():
            return None
        # A high cosine by itself is common in a related topic. Require a
        # second example, lexical evidence and an independently trained vote.
        scores = []
        for (k, _), f, score in zip(rows, x, logits, strict=True):
            if f[0] < 0.81 or not f[18] or f[27] or not eligible(k):
                continue
            if score >= cut or f[0] >= 0.875 and f[1] >= 0.80 and f[7] >= -2.6:
                support = float(
                    10 * (f[0] + f[1] - 1.65)
                    + 0.4 * np.tanh(score / 3.0)
                    + 0.4 * np.tanh(f[7] / 2.0)
                )
                scores.append((support, k))
        scores.sort(reverse=True)
        if not scores or len(scores) > 1 and scores[0][0] - scores[1][0] < 0.40:
            return None
        return scores[0][1], scores[0][0]
