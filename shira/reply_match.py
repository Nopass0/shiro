"""A small symmetric verifier for two short Russian questions.

A positive match can only yield reply text. No operations, plans, or code are
decoded from the labels. The semantic encoder is the same quantized encoder
already loaded by the action router.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np

from .language import clean

FILLER = re.compile(
    r"^(?:(?:широ|shiro|пожалуйста|слушай|скажи|подскажи|объясни|расскажи|"
    r"можешь|мне|напомни|а|ну|ты знаешь|интересно|хочу узнать|простыми словами|кратко) )+"
)
SKIP = frozenset(
    [
        "а",
        "в",
        "с",
        "или",
        "у",
        "и",
        "о",
        "из",
        "во",
        "по",
        "к",
        "за",
        "на",
        "под",
        "как",
        "про",
        "чем",
        "куда",
        "где",
        "от",
        "что",
        "кто",
        "почему",
        "зачем",
        "я",
        "ты",
        "он",
        "она",
        "мне",
        "тебя",
        "это",
        "такой",
        "такой-то",
        "мы",
        "вы",
        "они",
        "так",
        "ли",
        "для",
        "да",
        "же",
        "сейчас",
        "когда",
        "мне",
        "тут",
        "здесь",
        "если",
        "можно",
        "надо",
        "нужно",
        "лучше",
        "при",
        "было",
        "была",
        "быть",
        "будет",
        "будем",
    ]
)
NEGATE = frozenset(("не", "нет", "нельзя", "без", "никогда", "никак", "мимо", "кроме"))
ROLE = (
    frozenset(
        ("когда", "времени", "году", "дата", "котором", "часто", "часов", "долго")
    ),
    frozenset(
        ("где", "куда", "откуда", "расположен", "находится", "адрес", "место", "месте")
    ),
    frozenset(("кто", "кого", "кому", "кем", "имя", "зовут", "чей", "чья", "какого")),
    frozenset(("зачем", "почему", "причина", "чего", "отчего", "вызывает")),
    frozenset(("сколько", "скольких", "цене", "цена", "стоит", "количество")),
    frozenset(("как", "чем", "чтобы", "способ", "сделать")),
)
SUFFIX = re.compile(
    r"(?:иями|ями|ами|его|ого|ыми|ных|ему|ому|ать|ить|ешь|ите|ах|ов|ям|ом|ый|ой|ая|ую|ое|ие|ых|ий|ые|ев|им|ет|ам|ем|но|а|о|е|у|и|ы|я|ю|ь)$"
)
WIDTH = 312
FEATURES = 22
HIDDEN = 24


def normalize(s):
    q = clean(s.replace("\u0301", ""))
    stripped = FILLER.sub("", q).removesuffix(" пожалуйста").strip()
    return stripped or q


def stem(w):
    x = SUFFIX.sub("", w) if len(w) > 4 else w
    return x if len(x) >= 3 else w


def grams(s, n):
    return frozenset(s[i : i + n] for i in range(len(s) - n + 1))


def view(q):
    words = q.split()
    vocab = frozenset(words)
    roots = frozenset(stem(w) for w in words if w not in SKIP)
    prefixes = frozenset(w[:4] for w in roots)
    role = next((i for i, m in enumerate(ROLE, 1) if vocab & m), 0)
    return (
        q,
        vocab,
        roots,
        prefixes,
        grams(" " + q + " ", 3),
        grams(" " + q + " ", 2),
        frozenset(re.findall(r"\d+|[a-z]+", q)),
        bool(vocab & NEGATE),
        role,
        Counter(q.replace(" ", "")),
        frozenset(words[:1]),
    )


def feature(a, b, cosine):
    """Symmetric overlap features. No embeddings or raw tokens are fitted."""
    data = [cosine]
    for x, y in zip(a[1:6], b[1:6], strict=True):
        shared = len(x & y)
        small, large = sorted((len(x), len(y)))
        data.extend(
            (shared / max(1, large), shared / max(1, small), min(shared, 5) / 5)
        )
    d = sum((a[9] & b[9]).values())
    data.extend(
        (
            float(a[6] == b[6]),
            float(a[7] == b[7]),
            float(a[8] == b[8]),
            d / max(len(a[0]), len(b[0]), 1),
            float(a[10] == b[10]),
            min(len(a[0]), len(b[0])) / max(1, len(a[0]), len(b[0])),
        )
    )
    return data


def matrix(texts, encoder, *, batch=32):
    """Sort by length to avoid paying for padding on every passage."""
    out = np.empty((len(texts), WIDTH), np.float32)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for i in range(0, len(texts), batch):
        subset = order[i : i + batch]
        out[subset] = encoder.encode([texts[j] for j in subset])
    return out


class Verifier:
    SHAPES = ((FEATURES,), (FEATURES,), (HIDDEN, FEATURES), (HIDDEN,), (HIDDEN,), (1,))
    KEYS = ("center", "scale", "w", "b", "read", "bias")

    def __init__(self, path):
        with np.load(Path(path), allow_pickle=False) as d:
            self.net = tuple(d[k] for k in self.KEYS)
        if (
            tuple(v.shape for v in self.net) != self.SHAPES
            or not all(v.dtype == np.float32 and np.isfinite(v).all() for v in self.net)
            or np.any(self.net[1] <= 0)
        ):
            raise ValueError("invalid reply matcher")

    def score(self, x):
        mu, sd, w, b, r, p = self.net
        return np.tanh(((x - mu) / sd).clip(-5, 5) @ w.T + b) @ r + p[0]
