"""Compact, bounded cl15 encoder adaptation for acoustic experiments only.

The neural head consumes the unaltered encoder output, phone identity, stress
and sentence position. It changes acoustic features after the duration head.
Neither a sample, a transcript, nor any per-utterance correction is stored.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bench.voice_prosody import mean
from shira.mel_emphasis import SOURCE

VERSION = "shiro-cl15-actor-1"
BOUNDS = np.array([0.71, 0.93, 0.82, 0.83], "f")
FAMILY = (
    "аеёиоуыэюя",
    "аеёиы",
    "оэуыя",
    "нм",
    "рлй",
    "дтбпкг",
    "хшщфсчц",
    "зжв",
    "ьъ",
    " ",
    ".!?,:",
)
SIZES = {
    "axis": (4, 256),
    "bounds": (4,),
    "base": (4,),
    "map.weight": (20, 37),
    "map.bias": (20,),
    "group.weight": (20, 60),
    "group.bias": (20,),
    "head.weight": (4, 20),
    "head.bias": (4,),
    "lex.weight": (20, 256),
    "extra.weight": (256, 20),
    "extra.bias": (256,),
}


def letter_marks(plain, h, style):
    """37 features, including signed context through six distance decays."""
    if len(plain) < 1 or h.shape != (len(plain), 12) or style.shape != (10,):
        raise ValueError("unmatched letter cues")
    family = np.asarray([[u in group for group in FAMILY] for u in plain], "f")
    edge = np.asarray([[u in ".?!", u in ",:", u == "?", u == "!"] for u in plain], "f")
    n = len(plain)
    index = np.arange(n)
    distances = []
    for marker in (edge[:, 0], edge[:, 1], h[:, 2]):
        left = index - np.maximum.accumulate(np.where(marker, index, -44))
        right = (
            np.minimum.accumulate(np.where(marker, index, n + 44)[::-1])[::-1] - index
        )
        distances.extend((np.exp(-left / 8.0), np.exp(-right / 8.0)))
    return np.column_stack(
        (family, h, edge, *distances, np.repeat(style[None, :4], n, 0))
    ).astype("f")


@dataclass(frozen=True)
class Actor:
    source: str
    weights: dict[str, np.ndarray]

    def __post_init__(self):
        if self.source != SOURCE or set(self.weights) != set(SIZES):
            raise ValueError("unknown actor features")
        for k, shape in SIZES.items():
            x = self.weights[k]
            if x.shape != shape or x.dtype != np.float32 or not np.all(np.abs(x) <= 16):
                raise ValueError(f"invalid actor tensor {k}")
        if not np.array_equal(self.weights["bounds"], BOUNDS):
            raise ValueError("invalid actor controls")

    @classmethod
    def load(cls, path: Path, source: str):
        if source != SOURCE or not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as z:
            if z["version"].item() != VERSION or z["source"].item() != source:
                return None
            return cls(source, {k: z[k] for k in SIZES})

    def delta(self, raw, late, marks, amount):
        """The local action is added to the difference of two global readings."""
        p = self.weights
        if (
            raw.shape != late.shape
            or raw.shape != (1, len(marks), 256)
            or marks.shape != (len(marks), 37)
            or not 0 <= amount <= 1
        ):
            raise ValueError("incompatible encoder shape or strength")

        def linear(k, z):
            out = z @ p[k + ".weight"].T
            return out + p[k + ".bias"] if k + ".bias" in p else out

        x = np.tanh(linear("map", marks) + 0.60 * linear("lex", raw[0]))
        group = np.column_stack((x, mean(x, 2), mean(x, 8)))
        u = x + 0.82 * np.tanh(linear("group", group))
        pressure = np.tanh(linear("head", u)) * BOUNDS * np.float32(amount)
        result = late - raw
        result = result + (0.61 * pressure + 0.36 * mean(pressure, 1)) @ p["axis"]
        result = result + 0.22 * np.tanh(linear("extra", u)) * np.float32(amount)
        return result

    def predict(self, plain, ids, hints, style, raw, run, amount=1.0):
        """Re-encode once at the learned global offset, keeping the old clock."""
        if (
            not 0 <= amount <= 1
            or style.shape != (1, 10)
            or ids.shape != (1, len(plain))
        ):
            raise ValueError("incompatible actor controls")
        marks = letter_marks(plain, hints[0], style[0])
        if not amount:
            return np.zeros_like(raw)
        ctrl = style.copy()
        shift = np.tanh(self.weights["base"]) * BOUNDS * np.float32(amount)
        ctrl[:, :4] = np.clip(ctrl[:, :4] + shift, -2.0, 2.0)
        late, _ = run(None, {"ids": ids, "hints": hints, "style": ctrl})
        return self.delta(raw, late, marks, amount)
