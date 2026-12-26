"""Localize a requested *visible label* among noisy OCR lines, without an LLM.

Coordinates remain normalized to the rectified screen. No typed text, dates,
filenames, application identities or target positions are model inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np

# Frequent glyph confusions in the Cyrillic/Latin OCR head, not transliteration.
LOOKALIKE = str.maketrans("авекмнорстухіјзё", "abekmhopctyxij3e")
ALTERNATE = str.maketrans(
    {"0": "o", "1": "l", "i": "l", "5": "s", "8": "b", "|": "l", "6": "б", "ь": "b"}
)


def normalized(s):
    return " ".join(
        "".join(
            c if c.isalnum() else " " for c in s.casefold().replace("ё", "е")
        ).split()
    )


def similarity(needle, string):
    if not needle or not string:
        return 0.0
    if needle == string:
        return 1.0
    if f" {needle} " in f" {string} ":
        return 0.96
    if min(len(needle), len(string)) < 4:
        return 0.0
    match = SequenceMatcher(None, needle, string, autojunk=False)
    if match.real_quick_ratio() < 0.55:
        return 0.0
    return min(0.93, match.ratio())


def bits(word):
    out = {}
    for i, c in enumerate(word):
        out[c] = out.get(c, 0) | (1 << i)
    return out


def lcs(mask, word):
    state = 0
    for c in word:
        hits = mask.get(c, 0) | state
        state = hits & ~(hits - ((state << 1) | 1))
    return state.bit_count()


def bigrams(word):
    return {word[i : i + 2] for i in range(len(word) - 1)}


@dataclass(frozen=True)
class Word:
    raw: str
    plain: str
    look: str
    alt: str
    tokens: frozenset
    pairs: frozenset
    digit: str

    @classmethod
    def parse(cls, s):
        text = normalized(s[:256])
        plain = text.replace(" ", "")
        look = plain.translate(LOOKALIKE)
        return cls(
            text,
            plain,
            look,
            look.translate(ALTERNATE),
            frozenset(text.translate(LOOKALIKE).split()),
            frozenset(bigrams(look)),
            "".join(c for c in plain if c.isdecimal()),
        )


class Candidates:
    def __init__(self, parts):
        self.parts = []
        self.words = []
        for p in parts:
            if p[5] < 0.48:
                continue
            word = Word.parse(p[4])
            if word.plain:
                self.parts.append(p)
                self.words.append(word)

    def compare(self, target):
        q = Word.parse(target)
        if not q.look:
            return []
        n = len(q.look)
        mask = bits(q.look)
        visual = bits(q.alt)
        rows = []
        for i, c in enumerate(self.words):
            m = len(c.look)
            longest = max(n, m)
            common = lcs(mask, c.look)
            alt = lcs(visual, c.alt)
            # A loose retrieval gate, kept independent of ground truth.
            if alt * 2 < min(n, m) or (alt * 4 < longest and not q.tokens & c.tokens):
                continue
            pair = len(q.pairs & c.pairs)
            token = len(q.tokens & c.tokens)
            x, y, r, b, _, confidence = self.parts[i]
            literal = similarity(q.raw, c.raw)
            feat = [
                literal,
                q.raw == c.raw,
                q.plain == c.plain,
                q.look == c.look,
                q.alt == c.alt,
                q.look in c.look,
                c.look in q.look,
                c.look.startswith(q.look),
                c.look.endswith(q.look),
                min(n, m) / longest,
                min(n, 24) / 24,
                min(m, 24) / 24,
                common / n,
                common / m,
                common * 2 / (n + m),
                alt * 2 / (n + m),
                alt / n,
                alt / m,
                n == m,
                n < 4,
                m < 4,
                token / len(q.tokens),
                token / len(c.tokens),
                pair / max(1, len(q.pairs)),
                pair / max(1, len(c.pairs)),
                bool(q.digit),
                bool(c.digit),
                q.digit == c.digit,
                c.look[0] == q.look[0],
                c.look[-1] == q.look[-1],
                confidence,
                confidence > 0.9,
                confidence > 0.75,
                min(1, (r - x) * 5),
                min(1, (b - y) * 24),
                min(1, (r - x) / max(0.001, b - y) / m),
                (x + r) / 2,
                (y + b) / 2,
                y < 0.16,
                b > 0.9,
            ]
            rows.append((i, feat))
        return rows


def forward(data, weights):
    x = data
    for i in range(3):
        x = x @ weights["w" + str(i)] + weights["b" + str(i)]
        if i < 2:
            x = np.maximum(x, 0)
    return x[:, 0]


class ReadTarget:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as z:
            self.weights = {k: z[k] for k in z.files}
        self.threshold = float(self.weights["threshold"].item())

    def rank(self, target, parts):
        seen = Candidates(parts)
        rows = seen.compare(target)
        if not rows:
            return []
        scores = forward(np.float32([v for _, v in rows]), self.weights)
        return sorted(
            [(float(score), seen.parts[i]) for score, (i, _) in zip(scores, rows)],
            key=lambda t: (t[0], t[1][5]),
            reverse=True,
        )
