"""NumPy inference for the experimental paired Russian contour profile.

This module consumes a complete bounded cl15 acoustic context (one row per
pair of mel frames). It has no persistent voice state. Gain and pitch changes
are applied to the prior and the flow condition before any noise is drawn.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from shira.mel_dialogue import CENTRES, harmonics
from shira.mel_emphasis import SOURCE

VERSION = "shiro-prosody-pairs-1"
NODES = (
    95,
    180,
    270,
    410,
    610,
    855,
    1130,
    1480,
    1840,
    2320,
    3070,
    3860,
    4660,
    5780,
    6800,
    8320,
    9670,
    11000,
)
PAINT = np.stack([np.interp(CENTRES, NODES, x) for x in np.eye(len(NODES))]).astype("f")
STYLES = ("calm", "joy", "playful", "neutral")
FAMILIES = (
    "ая",
    "оё",
    "иыеэ",
    "ую",
    "дзбжг",
    "хшщсчцф",
    "ктп",
    "мнлрвй",
    "ьъ",
    " ",
    ".!?",
    ",",
)
DIMS = 48
HIDDEN = 24
HEADS = 2 + len(NODES)
SIZES = {
    "map": (HIDDEN, DIMS),
    "left": (HIDDEN, HIDDEN),
    "right": (HIDDEN, HIDDEN),
    "head": (HEADS, HIDDEN),
}


def mean(x, radius, *, repeat=False):
    """Centered means, with explicit training or prediction edge handling."""
    left = np.maximum(0, np.arange(len(x)) - radius)
    right = np.minimum(len(x), np.arange(len(x)) + radius + 1)
    if repeat:
        x = np.pad(x, ((radius, radius), (0, 0)), mode="edge")
        left = np.arange(len(x) - 2 * radius)
        right = left + 2 * radius + 1
    cumulative = np.zeros((len(x) + 1, x.shape[1]), np.float64)
    np.cumsum(x, axis=0, dtype=np.float64, out=cumulative[1:])
    return ((cumulative[right] - cumulative[left]) / (right - left)[:, None]).astype(
        "f"
    )


def gate(q):
    voiced = np.clip((q[:, 1:2] + 0.15) / 0.95, 0, 1)
    return voiced * np.clip((q[:, 2:3] + 0.45) / 0.80, 0, 1)


def design(style, plain, hints, spans, q):
    """Fixed features for the timed and generated clocks.

    The feature clock has 21.33 ms spacing. Sentence and wider-window
    register estimates use voiced mass so a quiet gap cannot pull them down.
    """
    n = len(plain)
    if (
        not 1 <= n <= 2048
        or spans.shape != (n,)
        or hints.shape != (n, 12)
        or spans.dtype.kind not in "iu"
        or np.any(spans < 0)
        or np.any(spans > 2048)
        or not 1 < int(spans.sum()) <= 2048
        or q.shape != ((int(spans.sum()) + 1) // 2, 4)
        or not np.isfinite(hints).all()
        or not np.isfinite(q).all()
    ):
        raise ValueError("incompatible paired acoustic clock")
    idx = np.repeat(np.arange(n), spans.astype("i4"))[::2]
    cls = np.asarray([[c in family for family in FAMILIES] for c in plain], "f")[idx]
    w = gate(q)
    raw = np.column_stack((w, q[:, :1] * w))
    slow = mean(raw, 4, repeat=True)
    slower = mean(raw, 15, repeat=True)
    ref = slower[:, 1:] / np.maximum(sl0 := slower[:, :1], 0.10)
    base = slow[:, 1:] / np.maximum(slow[:, :1], 0.10)
    mid = np.mean(raw[:, 1]) / max(0.1, raw[:, 0].mean())
    flags = tuple(int(style == s) for s in STYLES)
    features = np.column_stack(
        (
            q,
            hints[idx],
            cls,
            np.broadcast_to(flags, (len(q), len(flags))),
            w,
            base,
            ref,
            q[:, :1] - ref,
            sl0,
            mid * np.ones(len(q)),
            q[:, 0] - mid,
            mean(q[:, 1:3], 2, repeat=True),
            mean(q[:, 1:3], 8, repeat=True),
            mean(hints[idx, 1:3], 3, repeat=True),
            mean(cls[:, 5:8], 2, repeat=True),
        )
    )
    return np.clip(features, -2.5, 2.5).astype("f")


@dataclass(frozen=True)
class Prosody:
    source: str
    weights: dict[str, np.ndarray]

    def __post_init__(self):
        if self.source != SOURCE:
            raise ValueError("mismatched cl15 checkpoint")
        shapes = {}
        for name, both in SIZES.items():
            shapes[name + ".weight"] = both
            shapes[name + ".bias"] = both[:1]
        if self.weights.keys() != shapes.keys() or any(
            a.dtype != np.float32
            or a.shape != shapes[k]
            or not np.all(np.abs(a) <= 8.0)
            for k, a in self.weights.items()
        ):
            raise ValueError("invalid contour weights")

    @classmethod
    def load(cls, path, source):
        if source != SOURCE or not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as z:
            if str(z["source"].item()) != source or str(z["version"].item()) != VERSION:
                return None
            return cls(
                source, {k: z[k] for k in z.files if k not in ("source", "version")}
            )

    def predict(self, x, q):
        def linear(tag, a):
            return a @ self.weights[tag + ".weight"].T + self.weights[tag + ".bias"]

        h = np.tanh(linear("map", x))
        y = np.tanh(h + linear("left", mean(h, 2)) + linear("right", mean(h, 9)))
        s = linear("head", y)
        pitch = 0.58 * np.tanh(mean(s[:, :1], 4)) * gate(q)
        level = (
            0.20
            * np.tanh(mean(s[:, 1:2], 2))
            * np.clip((q[:, 2:3] + 1.25) / 1.35, 0, 1)
        )
        bands = mean(s[:, 2:], 1)
        bands = bands - 0.80 * bands.mean(-1, keepdims=True)
        bands = 0.44 * np.tanh(bands) * np.clip((q[:, 2:3] + 1.4) / 1.48, 0, 1)
        return pitch, level, bands

    @staticmethod
    def apply(dialogue, cond, prior, q, pitch, level, bands):
        target = q.copy()
        target[:, :1] += pitch
        drift = np.clip(
            (harmonics(target) - harmonics(q)) @ dialogue.response, -1.3, 1.3
        )
        curve = drift[None, :, :256]
        lower = drift[:, 256:].reshape(-1, 100)
        pad = np.pad(lower, ((0, 0), (4, 4)), mode="edge")
        avg = np.lib.stride_tricks.sliding_window_view(pad, 9, axis=1).mean(axis=2)
        lower = (0.94 * lower - 0.16 * avg).reshape(prior.shape)
        delta = np.tile((bands @ PAINT + level) * 0.5, (1, 2))
        return cond + 0.94 * curve, prior + lower + delta[None]

    def adjust(
        self, dialogue, style, plain, hints, spans, cond, prior, *, mix=1.0, colour=1.0
    ):
        """Factor controls keep the unmodified, original clock and noise."""
        if not 0 <= mix <= 1 or not 0 <= colour <= 1:
            raise ValueError("weights must lie in [0,1]")
        if not (mix or colour) or dialogue.source != self.source:
            return cond, prior
        if cond.shape != (1, prior.shape[1], 256) or prior.shape != (
            1,
            cond.shape[1],
            200,
        ):
            raise ValueError("incompatible cl15 shape")
        q = dialogue.estimate(cond)
        x = design(style, plain, hints, spans, q)
        pitch, level, bands = self.predict(x, q)
        return self.apply(
            dialogue, cond, prior, q, mix * pitch, colour * level, colour * bands
        )
