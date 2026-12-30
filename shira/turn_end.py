"""A single bounded CTC lookahead on *synthetic* quiet.

The fork shares immutable graph/state references and discards its output state.
The recognizer's actual stream may continue with arbitrary real speech.
"""

from __future__ import annotations

import copy

import numpy as np

from .language import clean

WORDS = frozenset({"стоп", "стой"})
CHUNK = 4800


def isolated(listener, tail, blocks=1):
    if (
        type(blocks) is not int
        or not 1 <= blocks <= 2
        or not isinstance(tail, np.ndarray)
        or tail.ndim != 1
        or tail.dtype != np.dtype("<i2")
        or not 0 <= len(tail) < CHUNK
    ):
        raise ValueError("expected the uncommitted tail and at most two probes")
    fork = copy.copy(listener)
    fork.turn_scores = []
    first = np.zeros(CHUNK, "<i2")
    first[: len(tail)] = tail
    out = []
    for j in range(blocks):
        text = clean(fork.recognize(first if not j else np.zeros_like(first)))
        if text not in WORDS or not fork.turn_scores:
            out.append(("", 0.0, 0.0))
            continue
        # Last nonblank and minimum emitted confidence in the virtual blocks.
        logits = np.concatenate(fork.turn_scores).astype("f")
        winners = logits.argmax(1)
        choose = (winners != 34) & (winners != 33)
        if not choose.any() or not np.isfinite(logits).all():
            out.append(("", 0.0, 0.0))
            continue
        rows = logits[choose]
        confidence = 1.0 / np.exp(rows - rows.max(1, keepdims=True)).sum(1)
        out.append((text, float(confidence[-1]), float(confidence.min())))
    return out


class Offset:
    """Causal hints that an utterance may have just ended, in 32 ms frames."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.top = 0.0
        self.before = 0.0
        self.slope = 0
        self.strong = 0
        self.weak = 0
        self.low = 0
        self.count = 0

    def packet(self, pcm, p):
        level = pcm.astype("f")
        power = float(level @ level) / len(level)
        self.top = max(power, 0.972 * self.top)
        ratio = (power + 6400) / (self.top + 6400)
        self.slope = self.slope + 1 if self.before > power else 0
        self.before = power
        self.strong = self.strong + 1 if ratio < 0.034 else 0
        self.weak = self.weak + 1 if ratio < 0.095 else 0
        self.low = self.low + 1 if p < 0.40 else 0
        self.count += 1
        return ratio


BEACONS = 1 << 52


class Endpoint:
    """One optional speculative block per short turn. No PCM history here."""

    def __init__(self):
        self.hints = Offset()
        self.ticket = None
        self.initial = 0
        self.candidate = 0
        self.prefix = 0

    def clear(self):
        self.ticket = None
        self.hints.reset()
        self.candidate = 0
        self.prefix = 0

    def capture(self, front, race, generation):
        if not (race & BEACONS) or not generation or not front.active:
            self.clear()
            return None
        key = (front.serial, race, generation)
        if front.duration == 1:
            self.clear()
            self.ticket = key
            window = list(front.ring["mic"])
            self.initial = min(len(window), 14)
            for samples in window[-4:-1]:
                self.hints.packet(samples, 1.0)
        if self.ticket != key or front.duration > 17 or front.trigger:
            self.clear()
            return None
        self.hints.packet(front.ring["mic"][-1], front.last_prob)
        blocks = ((self.initial + front.duration - 1) * 512) // CHUNK
        if not self.candidate:
            if (
                6 <= front.duration <= 15
                and not front.echo_ttl
                and blocks in (2, 3)
                and (self.hints.weak >= 3 or self.hints.low >= 2)
            ):
                self.candidate = front.duration
                self.prefix = len(front.wave)
            return None
        # A plosive closure inside a longer word can sound like its end.
        # Wait for two more real packets before making the one T-One probe.
        if front.duration < self.candidate + 2:
            return None
        ready = (
            front.duration == self.candidate + 2
            and blocks in (2, 3)
            and self.hints.weak >= 2
            and front.last_prob < 0.40
            and len(front.wave) == self.prefix + 2 * 512
        )
        # A new CTC block would invalidate the original state. Only the
        # original echo-free prefix reaches ASR. The two later packets
        # (which may contain playback) are used for confirmation alone.
        prefix = self.prefix
        self.clear()
        if ready:
            return (
                "peek",
                key[0],
                (race, generation, blocks, front.wave[:prefix].copy()),
            )
        return None


def quick_stop(listener, tail):
    word, last, _ = isolated(listener, tail)[0]
    return bool(word) and round(last, 6) >= 0.82
