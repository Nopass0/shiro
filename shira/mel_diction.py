"""Small contextual pronunciation adapters for rare Russian words in cl15.

The supervised residuals operate on the frozen text encoder. Each word keeps
the same number of positions and all acoustic synthesis uses the same speaker.
An explicit accent in the request bypasses these optional corrections.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np

from .mel_rhythm import alternative

VERSION = "shiro-diction-1"
WORDS = ("сверю", "маяк", "ферзь", "отчёта")
EDGES = np.r_[0, np.cumsum([len(word) for word in WORDS])]
ROWS = int(EDGES[-1])
GENITIVE = re.compile(
    r"(?<![а-яё+])((?:у|\+около|в\+озле|м\+имо|от|до|вдоль|п\+осле|из|"
    r"внутр\+и|вблиз\+и|к\+арта|к\+арте|т\+ема|загол\+ов(?:ок|ке)|разм\+ер|гран\+ицы|"
    r"содерж\+имое|откр\+ытие|цвет|ширин\+а|высот\+а|ширин\+у|высот\+у|центр|"
    r"кр\+ая|кр\+аю|край) "
    r"(?:[а-яё+]+(?:\+?ого|\+?его) )?)"
    r"(кра\+я|\+окна|п\+исьма|берег\+а|остров\+а)\b"
)
READING = {
    "кра+я": "кр+ая",
    "+окна": "окн+а",
    "п+исьма": "письм+а",
    "берег+а": "б+ерега",
    "остров+а": "+острова",
}
RULE = re.compile(r"^сверю(?= )|\bмаяк(?=[.?!]?$)|\bферзь\b|\bотчёта(?=[.?!]?$)")


def spelling(text):
    """The trainer used a stressed vowel for the monosyllabic chess term."""
    text = GENITIVE.sub(lambda m: m[1] + READING[m[2]], text)
    text = re.sub(r"\bвдоль(?= [а-яё+]+ого кр\+ая\b)", "вд+оль", text)
    return re.sub(r"\bферзь\b", "ф+ерзь", text)


def locate(plain):
    for match in RULE.finditer(plain):
        i = WORDS.index(match[0])
        block = slice(EDGES[i], EDGES[i + 1])
        yield match[0], slice(*match.span()), block


@dataclass(frozen=True)
class WordResidual:
    """Checked position-dependent adapter shared by the cl15 word profiles."""

    version: ClassVar[str]
    words: ClassVar[tuple[str, ...]]
    source: str
    delta: np.ndarray
    centre: np.ndarray
    frames: np.ndarray

    def __post_init__(self):
        if not re.fullmatch("[0-9a-f]{64}", self.source):
            raise ValueError("invalid diction source")
        rows = sum(map(len, self.words))
        for array, shape, limit in (
            (self.delta, (rows, 256), 1.75),
            (self.centre, (rows, 256), 8),
            (self.frames, (rows,), 24),
        ):
            if (
                array.shape != shape
                or array.dtype != np.float32
                or not np.all(np.abs(array) <= limit)
            ):
                raise ValueError("invalid diction coefficients")
        if np.any(self.frames < 1):
            raise ValueError("invalid diction duration")

    @classmethod
    def load(cls, path: Path, source: str):
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as z:
            if (
                z["version"].item() != cls.version
                or z["source"].item() != source
                or tuple(z["words"].tolist()) != cls.words
            ):
                return None
            return cls(source, z["delta"], z["centre"], z["frames"])


class Diction(WordResidual):
    version = VERSION
    words = WORDS

    def encode(self, text, style, enc, x):
        plain = text.replace("+", "")
        matches = list(locate(plain))
        if not matches:
            return x
        result = x.copy()
        for key, pos, block in matches:
            strength, pull = {
                "сверю": (1.0, 0.26),
                "маяк": (0.95, 0.32),
                "ферзь": (0.78, 0.86),
                "отчёта": (0.82, 0.17),
            }[key]
            part = result[:, pos]
            part += pull * (self.centre[block] - part)
            if key == "маяк":
                # Most examples of unstressed [a] + stressed [ja] in the
                # original data use the spelling оя. Expose the glide locally.
                y, _ = alternative(text.replace("ма+як", "мо+як"), style, enc)
                part += 0.24 * (y[:, pos] - part)
            part += strength * self.delta[block]
            if key == "маяк" and pos.start and plain[pos.start - 1] == " ":
                # This word's onset often assimilates to [n] following a
                # nasal or a glide. Blend a two-position vowel-to-m context.
                # No punctuation, syllables or waveform samples are inserted.
                pair, _ = alternative("а ма+як.", style, enc)
                onset = result[:, pos.start - 1 : pos.start + 1]
                onset[:, 0] += 0.40 * (pair[:, 1] - onset[:, 0])
                onset[:, 1] += 0.65 * (
                    pair[:, 2] + 0.8 * self.delta[block.start] - onset[:, 1]
                )
        return result

    def timing(self, text, spans, rate):
        plain = text.replace("+", "")
        matches = list(locate(plain))
        edge = re.search(r"\bкр\+ая(?=[.!?]?$)", text)
        if not matches and edge is None:
            return spans
        result = spans.copy()
        if edge is not None:
            # An abnormally slow [kr] can acquire a spurious vowel.
            a = len(text[: edge.start()].replace("+", ""))
            target = np.rint(np.array([7, 6, 9]) * rate / 1.09)
            result[a : a + 3] = np.minimum(result[a : a + 3], target)
            result[a + 3] = max(3, result[a + 3])
        for key, pos, block in matches:
            amount = {"сверю": 0.35, "маяк": 0.24, "ферзь": 0.37, "отчёта": 0.30}[key]
            target = self.frames[block].copy()
            if key == "сверю":
                target[0] = max(13, target[0])
            if key == "ферзь" and pos.stop >= len(plain) - 1:
                target = np.array([10, 12, 5, 4, 3])
            raw = result[pos]
            result[pos] = np.rint(raw + amount * (target * rate / 1.09 - raw))
        return result
