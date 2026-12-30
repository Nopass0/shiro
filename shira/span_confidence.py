"""Validation of a proposed literal quote in a paragraph of Russian prose."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .reply_match import SKIP, stem

GATE = "reader_quality.npz"
TOKEN = re.compile(r"[^\W_]+")
STARTERS = {
    "какая",
    "каков",
    "какими",
    "какой",
    "какую",
    "какого",
    "какие",
    "котором",
    "каком",
    "какое",
    "каких",
    "кто",
    "кого",
    "когда",
    "почему",
    "где",
    "куда",
    "чего",
    "что",
    "таким",
    "чему",
    "чем",
    "каким",
    "сколько",
    "который",
    "был",
    "была",
    "были",
    "стало",
    "было",
    "быть",
    "будет",
    "считается",
    "назывался",
    "название",
    "называется",
    "время",
    "самый",
    "год",
    "года",
} | set(SKIP)
NUMBER = re.compile(r"\b(?:когда|сколько|скольких|год\w*|век\w*|числ[аоуе])\b")
WHO = re.compile(r"\b(?:кто|кем|кого|кому|чь\w*|чья|звали|зовут|каков[ао]? им[ея])\b")
WHERE = re.compile(r"\b(?:куда|откуда|где|стран\w+|город\w+)\b")
SPLIT = re.compile(r"(?<=[.?!;])\s+(?=[А-ЯЁ0-9«])|\n+")


def words(s):
    return [
        w
        for w in TOKEN.findall(s.casefold().replace("ё", "е"))
        if w not in STARTERS and (len(w) >= 3 or w.isdecimal())
    ]


def roots(seq):
    return {stem(w)[:6] for w in seq}


def portion(a, b):
    return len(a & b) / max(1, len(a))


def indicators(question, text, e):
    """Fixed dimension, independent of article or identity, no string features stored."""
    q = question.casefold().replace("ё", "е")
    a = e.quote(text)
    toks = TOKEN.findall(a)
    left = 0
    right = len(text)
    for split in SPLIT.finditer(text):
        if split.end() <= e.begin:
            left = split.end()
        elif split.start() >= e.end:
            right = split.start()
            break
    sentence = text[left:right]
    before = text[left : e.begin]
    after = text[e.end : right]
    keys = words(q)
    k = set(keys)
    r = roots(keys)
    body = words(text)
    sent = words(sentence)
    ans = words(a)
    outside = words(before + " " + after)
    entities = roots(
        [
            w.casefold().replace("ё", "е")
            for w in TOKEN.findall(question)[1:]
            if w[0].isupper() or w.isdigit()
        ]
    )
    hit = portion(r, roots(sent))
    title = portion(entities, roots(body))
    qr = portion(r, roots(body))
    is_number = bool(NUMBER.search(q))
    is_who = bool(WHO.search(q))
    is_where = bool(WHERE.search(q))
    digit = any(w.isdigit() for w in toks)
    name = any(w[:1].isupper() for w in toks)
    quote_diff = any(
        (a.count(x) != a.count(y)) for x, y in [("(", ")"), ("«", "»"), ("[", "]")]
    )
    return np.asarray(
        [
            np.clip(e.score, -20, 28) / 8,
            np.clip(e.margin, 0, 12) / 5,
            np.clip(e.boundary, 0, 9) / 3,
            max(e.certainty, -6),
            np.log1p(len(text)) / 6,
            np.log1p(len(a)) / 3,
            np.log1p(len(toks)) / 2,
            e.begin / max(1, len(text)),
            len(keys) / 8,
            len(body) / 140,
            portion(k, set(body)),
            qr,
            portion(k, set(sent)),
            hit,
            portion(r, roots(outside)),
            portion(r, roots(words(before[-100:] + " " + after[:100]))),
            portion(roots(ans), r),
            bool(entities),
            title,
            portion(entities, roots(sent)),
            bool(entities) and title < 0.99,
            is_number,
            is_who,
            is_where,
            digit,
            name,
            is_number and digit,
            (is_who or is_where) and name,
            not before.strip(),
            not after.strip(),
            quote_diff,
            len(toks) > 8,
            bool(re.search(r"[!?;]|\.\s+[А-ЯЁ]", a)),
            bool(re.search(r"\d", a[:1])),
            len(toks) == 1,
            len(sent) / 60,
            qr - hit,
            (hit > 0.7 and qr > 0.75),
            len(r - roots(body)),
            len(entities - roots(body)),
            e.score * hit / 10,
        ],
        np.float32,
    )


class Quality:
    def __init__(self, folder):
        with np.load(Path(folder) / GATE, allow_pickle=False) as z:
            self.beta = z["beta"].astype(np.float32)
            self.cut = float(z["cut"].item())
        if (
            self.beta.shape != (42,)
            or not np.isfinite(self.beta).all()
            or not np.isfinite(self.cut)
        ):
            raise ValueError("bad reader confidence weights")

    def score(self, q, doc, p):
        return float(indicators(q, doc, p) @ self.beta[:-1] + self.beta[-1])
