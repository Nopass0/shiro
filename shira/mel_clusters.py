"""Rare, context-restricted Russian pronunciation corrections for cl15.

Read-only companion to the previous word profiles. Effects are confined to
the pre-flow text embeddings and duration clock. No speech is concatenated.
"""

from __future__ import annotations

import re

import numpy as np

from .mel_diction import WordResidual

VERSION = "shiro-clusters-1"
WORDS = ("анна", "открыла", "исправлю", "уголок")
EDGES = np.r_[0, np.cumsum([len(w) for w in WORDS])]
RULE = re.compile(
    r"^\+анна\b|(?<!\+я )(?<=\bя )откр\+ыла\b|\b(?:испр\+авлю|угол\+ок)(?=[!?.]?$)"
)


def locate(text):
    for match in RULE.finditer(text):
        key = match[0].replace("+", "")
        j = WORDS.index(key)
        start = len(text[: match.start()].replace("+", ""))
        yield key, slice(start, start + len(key)), slice(EDGES[j], EDGES[j + 1])


class Clusters(WordResidual):
    words = WORDS
    version = VERSION
    # «Я открыла …» was recorded only before a following word. At the end
    # of a segment its final consonant and vowel need the base release.
    protect_end = True
    protect_internal = True

    def _closing(self, key, pos, plain):
        if key != "открыла" or not self.protect_end:
            return False
        if pos.stop + 1 >= len(plain):
            return True
        # In «что я открыла? Вот…» an all-word residual weakens the [t]
        # into a gap. Preserve the original rendering of isolated «Я открыла?»
        # and cases followed by a word or comma.
        return (
            self.protect_internal
            and plain[pos.stop] in "?!."
            and pos.start > 3
            and plain[pos.start - 4] not in ".!?"
        )

    def encode(self, text, x):
        out = x
        plain = text.replace("+", "")
        for key, pos, block in locate(text):
            if self._closing(key, pos, plain):
                continue
            if out is x:
                out = x.copy()
            v = out[:, pos]
            delta, pull = {
                "анна": (0.68, 0.37),
                "открыла": (0.75, 0.41),
                "исправлю": (0.77, 0.37),
                "уголок": (0.73, 0.24),
            }[key]
            v += delta * self.delta[block] + pull * (self.centre[block] - v)
        return out

    def timing(self, text, spans, rate):
        out = spans
        plain = text.replace("+", "")
        scale = rate / 1.09
        for key, pos, block in locate(text):
            if out is spans:
                out = spans.copy()
            v = out[pos]
            length = self.frames[block]
            if key == "анна":
                v[:] = np.rint(np.array([13, 7, 6, 8]) * scale)
                if text.startswith("+анна "):
                    out[4] = max(out[4], round(5 * scale))
                continue
            if key == "открыла":
                if self._closing(key, pos, plain):
                    # Keep the duration of «рыла» and the punctuation as
                    # predicted. Limit the correction to «я отк».
                    out[pos.start - 2 : pos.start + 3] = np.rint(
                        np.array([10, 2, 7, 8, 7]) * scale
                    )
                    continue
                # The adjacent unstressed vowel belongs to the same gesture.
                out[pos.start - 2 : pos.start] = np.rint(np.array([9, 2]) * scale)
                length = np.array([10, 5, 8, 6, 9, 4, 8])
                mix = 0.74
            elif key == "исправлю":
                # Keep the final vowel audible even on rapid speech.
                length = np.array([8, 8, 10, 5, 9, 4, 5, 7])
                mix = 0.65
            else:
                mix = 0.32
            v[:] = np.rint(v + mix * (length * scale - v))
        return out
