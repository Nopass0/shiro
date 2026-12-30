"""Cl15 residual for an ambiguous /g/ at a fast vowel transition."""

from __future__ import annotations

import re
from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np

from shira.mel_emphasis import SOURCE

VERSION = "shiro-go-1"
_TARGET = re.compile(r"(?<=\bпо)го(?=ди\b)|\bго(?=нк(?:а|у|и|е|ой|ах|ами)\b)")
_BROAD = re.compile(r"(?<=\bпо)го(?=ди\b)|\bго(?=[а-яё]{2,})")


@dataclass(frozen=True)
class Velar:
    source: str
    centre: np.ndarray
    delta: np.ndarray

    def __post_init__(self):
        if self.source != SOURCE:
            raise ValueError("velar profile requires cl15")
        for z in (self.centre, self.delta):
            if (
                z.dtype != np.float32
                or z.shape != (2, 256)
                or not np.isfinite(z).all()
                or np.max(abs(z)) > 24
            ):
                raise ValueError("invalid velar profile")

    @classmethod
    def load(cls, path, source):
        if source != SOURCE or not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as d:
            if d["source"].item() != source or d["version"].item() != VERSION:
                return None
            return cls(source, d["centre"], d["delta"])

    def encode(self, plain, x, *, mode):
        """Apply after the duration head. Do not change adjacent vowels."""
        if mode not in ("mean", "learned", "transfer"):
            raise ValueError("unknown stop correction")
        out = x
        pattern = _BROAD if mode == "transfer" else _TARGET
        for m in pattern.finditer(plain):
            j = m.start()
            row = 0 if j and plain[j - 1].isalpha() else 1
            if out is x:
                out = x.copy()
            value = out[:, j]
            value += 0.66 * (self.centre[row] - value)
            if mode != "mean":
                value += self.delta[row]
        return out

    @contextmanager
    def use(self, voice, mode):
        """Recreate a rejected acoustic experiment without shipping a runtime hook.

        This harness runs one benchmark voice in a single thread. The patch
        is scoped to one call, including exceptions and interrupted streams.
        """
        from shira import mel_stream

        synth = voice.synth
        prior = synth.prior.run
        letters = mel_stream.letters
        plain = ""

        def indexes(text, *args):
            nonlocal plain
            plain = text.replace("+", "")
            return letters(text, *args)

        def inference(names, feed, *args):
            s = synth.settings
            if (
                s.get("clusters")
                and s["clusters"].source == self.source
                and s.get("connected")
                and s.get("profile") is not None
                and s.get("dialogue") is not None
                and not any(
                    s.get(k)
                    for k in (
                        "explicit",
                        "cue",
                        "marked",
                        "entering",
                        "following",
                        "final_clock",
                        "links",
                    )
                )
                and "го" in plain
            ):
                feed = {
                    **feed,
                    "features": self.encode(plain, feed["features"], mode=mode),
                }
            return prior(names, feed, *args)

        with (
            patch.object(mel_stream, "letters", indexes),
            patch.object(synth.prior, "run", inference),
        ):
            yield
