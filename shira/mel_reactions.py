"""Short emotional openings generated in the same mel stream as the sentence.

A time-conditioned two-layer network models a small closed set of vocal
gestures. The main speech model sees the entire utterance. Only an explicit
unquoted opening can be replaced, and only before the first content word.
No recordings, speaker lookup, randomness, external tools or PCM joins.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .mel_dialogue import CENTRES, ROLL, SIZE

VERSION = "shiro-gesture-1"
HIDDEN = 120
KINDS = ("laugh", "giggle", "thought", "query", "surprise", "sigh", "gasp", "ack")
# Duration at the default speaking rate, log level trim and broad pitch prior.
SHAPE = {
    "laugh": (0.93, 0.13, 277),
    "giggle": (0.98, 0.13, 344),
    "thought": (0.92, 0.10, 256),
    "query": (0.99, 0.10, 268),
    "surprise": (0.90, 0.04, 245),
    "sigh": (0.82, 0.03, 260),
    "gasp": (0.92, 0.05, 322),
    "ack": (0.68, 0.07, 216),
}
FIELDS = {
    "input_weight": (HIDDEN, len(KINDS) + 25),
    "input_bias": (HIDDEN,),
    "hidden_weight": (HIDDEN, HIDDEN),
    "hidden_bias": (HIDDEN,),
    "head_weight": (100, HIDDEN),
    "head_bias": (100,),
    "means": (100,),
    "std": (100,),
    "frames": (len(KINDS),),
}
OPEN = re.compile(
    r"^\s*(ха[- ‑]ха|хи[- ‑]хи|хм|ой|ах|угу)\s*([,.!…])\s+"
    r"(?=[а-яё])",
    re.IGNORECASE,
)
# In a warning, a quotation, or a discussion of a sound, keep the ordinary
# voiced text. In particular, never make a nonverbal decision from voice mood.
LITERAL = re.compile(
    r"(?:[«»„“”\"]|(?:^|\s)(?:не смейся|не смешно|не до шуток|слово|цитат\w*|"
    r"запиш\w*|напиши|введи|удали\w*|парол\w*|опасн\w*|пожар\w*|трагеди\w*|"
    r"умер\w*|горе|угроз\w*|паник\w*|авари\w*|больно|плохо|боюсь|помогите)\b)",
    re.IGNORECASE,
)


def select(text, kind):
    """Classify a written opening once, before text normalisation or splitting."""
    mark = OPEN.match(text)
    if not mark or "+" in text or "\u0301" in text or LITERAL.search(text):
        return None
    word = re.sub("[- ‑]", " ", mark[1].casefold())
    if word in ("ха ха", "хи хи") and kind in ("playful", "joy"):
        return "laugh" if word == "ха ха" else "giggle"
    if word == "хм" and kind in ("neutral", "curious", "calm", "playful"):
        return "query" if kind == "playful" else "thought"
    if word == "ой" and kind == "calm":
        return "surprise"
    if word == "ах" and kind in ("surprised", "calm"):
        return "gasp" if kind == "surprised" else "sigh"
    if word == "угу" and kind in ("calm", "playful", "neutral"):
        return "ack"
    return None


def features(i, t):
    """Continuous phase basis shared with bench.voice_reactions."""
    x = t[:, None] * np.arange(1, 13)[None] * np.pi
    one = np.zeros((len(t), len(KINDS)))
    one[:, i] = 1
    return np.concatenate((one, t[:, None], np.cos(x), np.sin(x)), axis=1).astype("f")


def surprise_clock(plain, spans, rate):
    """A brief spoken «ой» with its own pause. Keep both letters in cl15."""
    match = OPEN.match(plain)
    if not match or match[1] != "ой" or match[2] != "," or match.end() != 4:
        return spans
    if spans[4:].sum() < 12:
        return spans
    out = spans.copy()
    scale = rate / 1.09
    gap = round(0.30 * int(spans[2:4].sum()) + 0.70 * 12 * scale) + 2
    out[:4] = round(14 * scale), round(12 * scale), gap // 2, gap - gap // 2
    return out


# Average broad-band shape with level removed. The concentration of adjacent
# mel filters approximates their relative width in Hz.
BANDS = np.array(
    [120, 238, 360, 500, 700, 980, 1450, 2100, 2650, 3400, 4600, 6000, 7700, 9900]
)
EDGES = np.r_[80, np.sqrt(BANDS[1:] * BANDS[:-1]), 11900]
BANK = ((CENTRES[:, None] >= EDGES[:-1]) & (CENTRES[:, None] < EDGES[1:])).astype(
    "f"
) / np.gradient(CENTRES).astype("f")[:, None]


def broad(x):
    z = 10 * np.log10(np.maximum(1e-10, np.exp(2 * x) @ BANK)).mean(0)
    return z - np.mean(z[2:8])


def warp(y, delta):
    # Follow the next voice in the low harmonics. Leave high noise intact.
    drop = (CENTRES.clip(2000, 7500) - 2000) / 5500
    shift = CENTRES * np.exp(-delta * (1 - drop))
    bins = np.interp(shift, CENTRES, np.arange(100))
    k = np.minimum(98, np.floor(bins).astype("i"))
    f = (bins - k).astype("f")
    return y[:, k] * (1 - f) + y[:, k + 1] * f


def power(x):
    return np.quantile(
        np.log(np.maximum(1e-9, np.sum(np.exp(2 * x), axis=1))) * 0.5, 0.76
    )


@dataclass(frozen=True)
class Intro:
    cut: int
    mel: np.ndarray
    attack: int
    # For a spoken «ой» the decoder contributes a short breath only.
    # The word and its pause still live on the original flow timeline.
    spoken_edge: int | None = None

    @property
    def shift(self):
        return len(self.mel) - self.cut

    @property
    def speech_boundary(self):
        if self.spoken_edge is not None:
            return self.spoken_edge + self.shift
        return len(self.mel)

    def soften(self, mel, pos):
        """Short attack trim on speech, independent of the render block size."""
        if pos >= self.attack:
            return
        end = min(len(mel), self.attack - pos)
        fade = np.clip((self.attack - pos - np.arange(end)) / 25.0, 0, 1)
        mel[:end] -= (1.35 * SIZE * fade[:, None]).astype("f")


@dataclass(frozen=True)
class Reactions:
    source: str
    params: dict[str, np.ndarray]

    def __post_init__(self):
        if not re.fullmatch("[0-9a-f]{64}", self.source):
            raise ValueError("invalid source for voice reactions")
        if self.params.keys() != FIELDS.keys():
            raise ValueError("incomplete voice reaction model")
        for key, shape in FIELDS.items():
            a = self.params[key]
            if key == "frames":
                valid = a.dtype.kind in "iu" and np.all((a >= 16) & (a <= 180))
            else:
                valid = a.dtype == np.float32 and np.all(np.abs(a) <= 24)
            if a.shape != shape or not valid:
                raise ValueError(f"invalid gesture layer {key}")
        if np.any(self.params["std"] <= 0):
            raise ValueError("invalid gesture normalizer")

    @classmethod
    def load(cls, path: Path, source: str):
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as z:
            if z["version"].item() != VERSION or z["source"].item() != source:
                return None
            if tuple(z["kinds"].tolist()) != KINDS:
                return None
            return cls(source, {k: z[k] for k in FIELDS})

    def decode(self, i, n, phase=0.0):
        def block(v, key):
            return v @ self.params[key + "_weight"].T + self.params[key + "_bias"]

        t = np.linspace(0.0, 1.0, n)
        t += phase * np.sin(np.pi * t)
        h = np.sin(3.7 * block(features(i, t), "input"))
        z = np.sin(2.7 * block(h, "hidden"))
        y = block(z, "head") * self.params["std"] + self.params["means"]
        return np.clip(y, -11.625, 5.375)

    def plan(self, kind, plain, spans, q, prior, rate, *, inhale=False):
        """Fit to the first 30 reliably voiced frames after the written cue."""
        match = OPEN.match(plain)
        if not match or kind not in KINDS:
            return None
        boundary = match.start(2)
        head = int(spans[:boundary].sum())
        body = int(spans[: match.end()].sum())
        n = int(spans.sum())
        if head < 3 or body + 12 > n:
            return None
        p = prior.reshape(-1, 100)[:n] * 2 - 2
        mid = (head + body) // 2
        first = max(head - 3, min(mid, body - 5))
        last = max(first, min(body - 1, mid + 8))
        cut = first + int(np.argmin(np.max(p[first : last + 1], axis=1)))
        # The head may be shorter than the prescribed letter timing. Never
        # cross into the next word or choose an unrelated sentence boundary.
        if cut > body:
            return None
        estimate = q[np.arange(n) // 2]
        indices = np.flatnonzero(
            (estimate[:, 1] > 0.58) & (estimate[:, 2] > 0.38) & (np.arange(n) >= body)
        )[:30]
        if len(indices) < 4:
            return None
        u = np.median(estimate[indices[:18]], axis=0)
        intensity = float(np.clip((u[2] - 1) * 2.1, -1, 1))
        pitch = float(np.clip(u[0], -0.6, 1.1))
        hz = 245 * np.exp(pitch / 4)
        speed, offset, center = SHAPE[kind]
        index = KINDS.index(kind)
        speed *= (1 - 0.048 * pitch - 0.05 * intensity) * (rate / 1.09) ** 0.65
        length = max(16, round(self.params["frames"][index] * speed))
        phase = np.clip(0.045 * np.log(hz / center), -0.020, 0.020)
        delta = np.clip(0.45 * np.log(hz / center), -0.075, 0.075)
        y = warp(self.decode(index, length, phase), delta)
        active = y[y.max(1) > y.max() - 1.3]
        body_mel = np.clip(p[indices], -11.625, 5.375)
        diff = np.clip(power(body_mel) - power(active), -0.55, 0.9)
        y += 0.84 * diff + offset
        a = y.max(1) > np.quantile(y.max(1), 0.90) - 1
        a &= y[:, :24].max(1) > y[:, 58:].max(1) + 0.2
        shape = broad(body_mel) - broad(y[a] if a.any() else y)
        shape = np.convolve(
            np.pad(shape, 2, mode="symmetric"),
            [0.055, 0.245, 0.4, 0.245, 0.055],
            "valid",
        )
        colour = np.interp(CENTRES, BANDS, np.clip(shape, -6, 6))
        roll = 0.75 * ROLL - 0.4 * np.clip((CENTRES - 2000) / 3000, 0, 1)
        y += (SIZE * (0.39 * colour + roll)).astype("f")
        if inhale and kind == "surprise" and match[1] == "ой":
            # Just the initial aspiration. The vowel and glide come from the
            # same Euler solve as the whole reply. Two frames are preroll.
            size = max(4, round(0.25 * length))
            breath = y[2:size].copy() - np.float32(4 * SIZE)
            breath[-1] = np.minimum(breath[-1], p[2])
            return Intro(2, np.clip(breath, -11.625, 5.375), 12, mid)
        gap = max(0, (2 if match[2] == "," else 5) - (body - cut) // 3)
        if gap:
            bridge = np.linspace(y[-1], p[cut], gap + 2)[1:-1]
            bridge = (
                np.minimum(bridge, -6) - np.sin(np.linspace(0.1, 3.0, gap))[:, None] * 2
            )
            y = np.concatenate((y, bridge.astype("f")))
        return Intro(cut, np.clip(y, -11.625, 5.375), int(indices[0] + 25))
