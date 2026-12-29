"""Optional second cl15 word profile for difficult final consonant clusters.

Corrections belong to the whole word, in the same speaker and sentence.
No replacement audio or phonemes are appended after a word has been spoken.
"""

from __future__ import annotations

import re

import numpy as np

from .mel_diction import WordResidual

VERSION = "shiro-release-1"
WORDS = ("края", "начнём", "искать", "открытку", "спешки", "широ")
EDGES = np.r_[0, np.cumsum([len(w) for w in WORDS])]
# Only genitive кр+ая, never plural кра+я. Keep the original stressed vowel
# in every word. Apart from the name, require utterance-final position.
RULE = re.compile(
    r"\bш\+иро\b|\b(?:кр\+ая|начнём|иск\+ать|откр\+ытку|сп\+ешки)(?=[.!?]?$)"
)


def locate(text):
    for match in RULE.finditer(text):
        key = match[0].replace("+", "")
        i = WORDS.index(key)
        start = len(text[: match.start()].replace("+", ""))
        yield key, slice(start, start + len(key)), slice(EDGES[i], EDGES[i + 1])


class Release(WordResidual):
    version = VERSION
    words = WORDS

    def encode(self, text, x):
        result = x
        for word, part, block in locate(text):
            if result is x:
                result = x.copy()
            y = result[:, part]
            strength, pull = (0.78, 0.20) if word == "широ" else (0.68, 0.28)
            update = strength * self.delta[block] + pull * (self.centre[block] - y)
            # Correcting the onset in начнём sometimes loses the nasal
            # entirely, leaving a different word («очнём»).
            if word == "начнём":
                update[:, :2] = 0
            y += update
        return result

    def timing(self, text, spans, rate):
        result = spans
        for word, part, block in locate(text):
            if result is spans:
                result = spans.copy()
            y = result[part]
            target = self.frames[block]
            if word == "широ":
                target = np.array([16, 13, 7, 6])
            elif word == "начнём":
                target = np.array([14, 8, 8, 6, 6, 4])
            elif word == "края":
                target = np.array([6, 5, 10, 4])
            amount = 0.20 if word == "широ" else 0.38
            y[:] = np.rint(y + amount * (target * rate / 1.09 - y))
            minimum = round(4 * rate / 1.09)
            if word == "начнём":
                y[-2:] = np.maximum(y[-2:], [minimum + 1, minimum])
            elif word == "искать":
                y[-2:] = np.maximum(y[-2:], [minimum, minimum - 2])
            elif word == "широ":
                y[-1] = max(4, y[-1])
            elif word != "края":
                y[-1] = max(minimum, y[-1])
        return result
