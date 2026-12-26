"""Habituation to classified sound events. No PCM, text, threads or playback."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .events import AMBIENT, GROUPS, SPEECH, WARN

# Adjacent YAMNet windows can alternate between e.g. "rain" and "raindrop".
# Share evidence within a family, but never between microphone and desktop.
FAMILY = {k: group[0] for group in GROUPS for k in group}
ESC_LABELS = frozenset(FAMILY)
CLICKS = (485, 486)
SIGNALS = (475, 476, 497)
for group in (
    WARN,
    range(13, 19),
    (349, 350),
    (383, 384, 385),
    (378, 380),
    CLICKS,
    SIGNALS,
):
    FAMILY.update(dict.fromkeys(group, min(group)))
SOOTHING = {77, 106, 107, 108, 283, 286, 288, 292}
STARTLING = {6, 9, 11, 280, 281, 302, 349, 352, 353, 383, 389, 420, 435, 464}
SOURCES = {"mic": 0, "desktop": 1}


@dataclass(frozen=True)
class Observation:
    kind: str
    novelty: float
    strength: float


def probability(p):
    return isinstance(p, (int, float, np.integer, np.floating)) and 0 <= p <= 1


class Ambience:
    """A saturating exposure trace with exact time decay for each label family."""

    def __init__(self, discounts=(1.0, 1.0)):
        self.discounts = discounts
        self.exposure = np.zeros((2, 521), dtype=np.float64)
        self.last = np.zeros_like(self.exposure)

    def observe(self, sound, now):
        code = sound.get("code")
        source = sound.get("source", "mic")
        if (
            not isinstance(code, (int, np.integer))
            or not 0 <= code < self.exposure.shape[1]
            or not isinstance(source, str)
            or source not in SOURCES
            or sound.get("silent")
            or code in AMBIENT
            or code in SPEECH
        ):
            return None
        p, speech = sound.get("confidence"), sound.get("speech", 0.0)
        if not probability(p) or not probability(speech):
            return None
        p, speech = float(p), float(speech)
        # Only calibrate classes with matching ESC-10 evidence. Open-set labels
        # (notably sirens) never inherit a penalty from a closed vocabulary.
        basis = sound.get("basis")
        if code in ESC_LABELS and basis in ("general", "custom"):
            p *= self.discounts[int(basis == "custom")]
        if p < 0.18 or speech > 0.65:
            return None
        k = FAMILY.get(code, code)
        slot = SOURCES[source], k
        weight = p * (1.0 - speech) * (0.7 if source == "desktop" else 1.0)
        elapsed = max(0.0, now - self.last[slot])
        known = self.exposure[slot] * math.exp(-elapsed / 30.0)
        novelty = float(weight * (1.0 - known))
        self.exposure[slot] = 1.0 - (1.0 - known) * math.exp(-weight / 2.0)
        self.last[slot] = now

        # Repeated ordinary background has a quadratically smaller effect.
        # Warnings preserve a floor on caution, never on actual playback.
        strength = novelty**2
        if code in WARN:
            return Observation("alert", novelty, max(strength, 0.28 * weight**2))
        if k in CLICKS:
            kind = "click"
        elif k in SIGNALS:
            kind = "signal"
        elif k in (19, 20, 21, 22):
            kind = "care"
        elif k in SOOTHING:
            kind = "soft"
        elif k in STARTLING:
            kind = "orient"
        elif k in (13, 58, 61, 62):
            kind = "lively"
        else:
            kind = "other"
        return Observation(kind, novelty, strength)
