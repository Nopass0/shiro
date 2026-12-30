"""Inference-only corrections for short Russian replies.

Display text and manual stress remain intact. No PCM processing, extra model,
or retained utterances.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from . import mel_stress
from .ru_front import RussianFront

# The automatic dictionary often chooses the ending of a verb in -кроить
# instead of the stressed stem of the common interface verbs in -крыть.
# Leave ambiguous nouns (покрою), other conjugations and вы- forms alone.
_OPEN = re.compile(r"(приот|от|за|при|вс|у)крою(сь)?")
_COMMON = {
    "времени": "вр+емени",
    "готов": "гот+ов",
    "звонок": "звон+ок",
    "после": "п+осле",
    "потом": "пот+ом",
    "джимейл": "джим+ейл",
    "перетащите": "перетащ+ите",
}
# Handle hyphenation before it disappears in RussianFront.normalize().
# «По-мóему» vs «по моемý мнению». Explicit + and Unicode stress bypass
# both rules. «Здорóво!» as a greeting keeps its original dictionary entry.
_ADVERB = re.compile(r"\bпо[-‐‑](м|тв|св)(оему)\b(?!\u0301)", re.IGNORECASE)
_GREAT = re.compile(
    r"\b((?:как|это|очень|просто|звучит|будет|было)\s+)здорово\b(?!\u0301)"
    r"|\bздорово(?=,?\s+что\b)",
    re.IGNORECASE,
)
_SWEAT = re.compile(
    r"\b((?:покрыл(?:ся|ась|ось|ись)|покрыт[аыо]?|залит[аыо]?|облит[аыо]?|"
    r"пахнет|пахло|пропитан[аыо]?|обливаясь|солью\s+и|кровью\s+и)\s+)потом\b(?!\u0301)",
    re.IGNORECASE,
)
_CASE = re.compile(
    r"\b((?:у|вблизи|внутри|снаружи|возле|мимо|от|около|из|до|открытие|"
    r"закрытие|заголовок|заголовке|содержимое|содержание|содержании|тема|темы|тему|"
    r"тексте|текст|границы|границе|края|размер|углу|центре|центра|карта|"
    r"карту|карте|край)\s+)(окна|письма|берега|острова)\b(?!\u0301)",
    re.IGNORECASE,
)
_HAND = re.compile(
    r"\b((?:от|из|возле|касание|кисть|пальцы|правой|левой)\s+)руки\b(?!\u0301)",
    re.IGNORECASE,
)
_NOUN = {
    "окна": "окн+а",
    "письма": "письм+а",
    "берега": "б+ерега",
    "острова": "+острова",
}

# Only an unmarked, stand-alone first-person pronoun before an obstruent in a
# two-word reply. A sonorant, another vowel, or a longer clause is out of scope.
_SHORT = re.compile(r"я [бвгджзкпстфхцчшщ][а-яё+]{1,10}[.!?]?")
_EXCLAMATION = re.compile(r"(?:(?:ур|аг)\+?а|ог\+?о)[,!?] ")
_VOWELS = frozenset("аеёиоуыэюя")


class ArticulatedFront(RussianFront):
    """Use instead of RussianFront at inference. Explicit accents bypass this."""

    def __init__(self, path=None):
        super().__init__(path)
        self.contextual = True
        self.readings = mel_stress.lookup(
            Path(path).with_name("voice_stress.bin") if path else None
        )

    def stress(self, text):
        text = re.sub(r"\bsh(?:í|i\u0301)ro\b", "ш+иро", text, flags=re.IGNORECASE)
        text = _ADVERB.sub(r"по-\1+\2", text)
        text = _GREAT.sub(lambda m: (m[1] or "") + "зд+орово", text)
        text = _SWEAT.sub(r"\1п+отом", text)
        text = _HAND.sub(r"\1рук+и", text)
        text = _CASE.sub(lambda m: m[1] + _NOUN[m[2].lower()], text)
        if self.readings is not None:
            # Expand numbers and interface keys before contextual stress.
            # RussianFront.stress keeps all manual accents left in the result.
            text = mel_stress.normalize(
                self.normalize(text), self.readings, contextual=self.contextual
            )
        return super().stress(text)

    def accent(self, w):
        if w in _COMMON:
            return _COMMON[w]
        match = _OPEN.fullmatch(w)
        if match:
            return match[1] + "кр+ою" + (match[2] or "")
        return super().accent(w)


def _initial(text):
    return bool(
        text.startswith("я ")
        and _SHORT.fullmatch(text)
        and 1 <= sum(c in _VOWELS for c in text[2:]) <= 2
    )


def lead(text: str) -> str:
    """Call on a stressed segment immediately before letters(), after seeding."""
    return ", " + text if _initial(text) else text


def split_intro(text: str) -> tuple[str, ...]:
    """Keep an initial two-word reply independent of the following sentence.

    The text encoder conditions duration on the entire input. A long second
    sentence can stretch the first consonant cluster in «Я здесь. …». A comma
    is not a sentence boundary. Leave all other clause boundaries untouched.
    """
    if text.startswith("я "):
        edge = text.find(" ", 2)
        if edge > 2 and text[edge - 1] in ".?!" and _initial(text[:edge]):
            return text[:edge], text[edge + 1 :]
    return (text,)


def margins(text: str, spans: np.ndarray, *, gap: int = 3) -> np.ndarray:
    """Adjust pause slots at the start of a segment, before stretch().

    The cue itself has zero duration. Four frames of release before the first
    word and at least three at the word boundary protect its vowel transition.
    The model still predicts every letter duration and synthesizes the signal.
    """
    exclamation = _EXCLAMATION.match(text)
    if not exclamation and not (text.startswith(", я ") and _initial(text[2:])):
        return spans
    if (
        not isinstance(spans, np.ndarray)
        or spans.shape != (len(text.replace("+", "")),)
        or spans.dtype.kind not in "iu"
        or (spans < 0).any()
    ):
        raise ValueError("expected nonnegative integer spans per letter")
    result = spans.copy()
    if exclamation:
        # A long introductory exclamation can absorb both the comma and
        # the next short word. Let its vowel release before that word.
        result[3] = max(7, result[3])
        result[4] = max(2, result[4])
        return result
    result[0] = 0
    result[1] = 4
    result[3] = max(gap, result[3])
    return result
