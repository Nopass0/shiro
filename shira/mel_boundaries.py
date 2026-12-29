"""Prefer Russian word groups when a speech window has no punctuation."""

from __future__ import annotations

import hashlib
import itertools
import re
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

VERSION = "shiro-pauses-1"
WINDOW = 112
EXTENDED = 149
_WORD = re.compile(r"(?:\+?[а-яё])+")


def _set(text):
    return frozenset(text.split())


_JOIN = _set(
    "а без безо в во где да даже для до за зачем и из изо или как к ко когда "
    "между на над ни но не о об от ото перед по под потому при про с со только "
    "у хоть что чтобы очень лишь обычно сам всю всех каждый через почти совсем "
    "именно практически надо вместе одновременно несколько вся"
)
_CLAUSE = _set(
    "но которые чтобы а как почему когда где что поэтому если или который пока "
    "только иначе потому затем то"
)
_GROUP = _set("и для перед за с при над между под из вместе к не после по через")
_ADJECTIVE = re.compile(r".+(?:ого|его|ию|ий|ом|ым|ый|ая|ое|ые|ую|их|ие|им|ой|ей)")


class Gap(NamedTuple):
    left: str
    right: str
    previous: str
    following: str
    offset: int


def gaps(text):
    """Positions use stressed text offsets. Feature strings have no accents."""
    spans = list(_WORD.finditer(text))
    words = [m[0].replace("+", "").replace("ё", "е") for m in spans]
    space = [text[a.end() : b.start()] == " " for a, b in itertools.pairwise(spans)]
    for i, ok in enumerate(space):
        if not ok:
            continue
        yield Gap(
            words[i],
            words[i + 1],
            words[i - 1] if i and space[i - 1] else "",
            words[i + 2] if i + 1 < len(space) and space[i + 1] else "",
            spans[i].end(),
        )


def features(gap):
    for i, word in enumerate(gap[:4]):
        if not word:
            continue
        key, n = str(i), len(word)
        yield key + "=" + word
        if i < 2:
            yield key + "@" + str(min(n, 8))
            if n >= 4:
                yield key + "#" + word[-2:]
                yield key + "." + word[:2]
            if n >= 5:
                yield key + "!" + word[-3:]
            if n >= 4:
                yield key + "?" + word[:3]
            if n >= 3:
                yield key + "$" + word[-1]
            if n >= 5:
                yield key + ":" + word[-4:]
            if n >= 3:
                yield key + "-" + word[0]
                yield key + "^" + word[0] + word[-1]
        elif n >= 4:
            yield key + "#" + word[-2:]
    yield "&" + gap.left[-2:] + gap.right[:1]
    yield "+" + gap.left + "_" + gap.right
    yield "%" + gap.left[-2:] + "_" + gap.right[-2:]
    yield "*" + gap.left[-1] + "_" + gap.right[:2]


def code(key):
    return int.from_bytes(
        hashlib.blake2b(key.encode(), digest_size=8).digest(), "little"
    )


def preference(gap, length, limit=WINDOW):
    """Bound the chunk length, keeping the shortest function words attached."""
    pos = gap.offset
    cost = (
        0.049 * (limit - pos)
        + 0.092 * max(0, 51 - (length - pos))
        + 0.102 * max(0, 61 - pos)
    )
    if gap.left in _JOIN or gap.right in {"ли", "бы", "же", "либо", "нибудь"}:
        cost += 8
    if gap.right == "то" and gap.left in {
        "кто",
        "какой",
        "что",
        "как",
        "почему",
        "где",
    }:
        cost += 7
    if gap.right == "что" and gap.following in {"нибудь", "то"}:
        cost += 3
    if gap.right in _CLAUSE:
        cost -= 2.2
    elif gap.right in _GROUP:
        cost -= 1.6
    elif _ADJECTIVE.fullmatch(gap.left):
        cost += 1.8
    return -cost


@dataclass(frozen=True)
class Boundaries:
    """Sorted, 8-bit coefficients. Lookups allocate only per candidate gap."""

    source: str
    index: np.ndarray
    coeff: np.ndarray
    bias: float
    step: float

    def __post_init__(self):
        if (
            not re.fullmatch("[0-9a-f]{64}", self.source)
            or self.index.ndim != 1
            or self.index.dtype != np.uint64
            or not 1 <= len(self.index) <= 65536
            or self.coeff.shape != self.index.shape
            or self.coeff.dtype != np.int8
            or not 0 < self.step <= 1.0
            or not abs(self.bias) <= 16.0
            or np.any(self.index[1:] <= self.index[:-1])
        ):
            raise ValueError("invalid pause coefficients")

    @classmethod
    def load(cls, path: Path, source: str):
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as z:
            if z["version"].item() != VERSION or z["source"].item() != source:
                return None
            return cls(
                source,
                z["index"],
                z["coeff"],
                float(z["bias"].item()),
                float(z["step"].item()),
            )

    def logit(self, gap):
        keys = np.fromiter((code(k) for k in features(gap)), dtype=np.uint64)
        hits = self.index.searchsorted(keys).clip(max=len(self.index) - 1)
        same = self.index[hits] == keys
        return self.bias + self.step * int(self.coeff[hits[same]].sum())

    def choose(self, candidates, length, limit=WINDOW):
        def score(gap):
            evidence = max(-5.0, min(4.0, self.logit(gap)))
            return 0.72 * preference(gap, length, limit) + 0.63 * evidence

        return max(candidates, key=score)

    def segment(self, text):
        """Reuse authored punctuation. A generated comma only affects synthesis."""
        while len(text) > WINDOW:
            i = max(text.rfind(m, WINDOW // 3, WINDOW) for m in ".,!?")
            marker = ""
            if i < 0:
                i = next(
                    (
                        j
                        for j in range(WINDOW, min(len(text), EXTENDED))
                        if text[j] in ",.!?:"
                    ),
                    -1,
                )
            if i < 0:
                if len(text) <= EXTENDED:
                    break
                choices = [
                    g
                    for g in gaps(text[: WINDOW + 46])
                    if WINDOW // 3 <= g.offset < WINDOW
                ]
                i = (
                    self.choose(choices, len(text)).offset
                    if choices
                    else text.rfind(" ", 1, WINDOW)
                )
                if i > 0:
                    marker = ","
            if i <= 0:
                i = WINDOW - 1
            if text[i] == "+":
                i -= 1
            piece = text[: i + 1].strip()
            if any(c.isalpha() for c in piece):
                yield piece + marker
            text = text[i + 1 :].lstrip()
        if any(c.isalpha() for c in text):
            yield text
