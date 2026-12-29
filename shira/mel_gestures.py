"""A local coordinate MLP for standalone vocal gestures in the cl15 client.

Only explicit commands select a sound. The caller supplies the same style,
tone and clock as for speech. Each decoder evaluation produces log-mel
frames, never audio or offsets into a recording. Streaming Vocos is shared.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .mel_dialogue import CENTRES, SIZE

VERSION = "shiro-vocal-1"
KINDS = (
    "whistle",
    "woo",
    "swoop",
    "tut",
    "clicks",
    "trill",
    "sigh",
    "ahem",
    "sniff",
    "puff",
    "effort",
    "grunt",
    "groan",
    "chuckle",
    "burst",
    "gasp",
    "ack",
    "scream",
)
COMMANDS = (*KINDS, "whistle_low", "warble")
HIDDEN = 164
BINS = 20
FIELDS = {
    "i_weight": (HIDDEN, len(KINDS) + 4 * BINS + 1),
    "i_bias": (HIDDEN,),
    "h_weight": (HIDDEN, HIDDEN),
    "h_bias": (HIDDEN,),
    "o_weight": (100, HIDDEN),
    "o_bias": (100,),
    "mu": (100,),
    "sigma": (100,),
    "frames": (len(KINDS),),
}
PERCUSSIVE = ("clicks", "tut")
NOISE = (*PERCUSSIVE, "ahem", "sniff", "puff")


def coordinates(index, t, frames):
    """One-hot kind, phase, rhythm-relative and seconds-relative harmonics."""
    one = np.zeros((len(t), len(KINDS)), "f")
    one[:, index] = 1
    u = t[:, None] * np.arange(1, BINS + 1)[None] * np.pi
    phase = u * (frames * 256 / 24000) * 1.7
    return np.concatenate(
        (one, t[:, None], np.cos(u), np.sin(u), np.cos(phase), np.sin(phase)), axis=1
    ).astype("f")


def _warp(y, delta):
    """Move the bottom harmonics, leave the air band in place."""
    if not delta:
        return y
    warp = np.clip((6500 - CENTRES) / 4700, 0, 1)
    freq = CENTRES * np.exp(-float(delta) * warp)
    bins = np.interp(freq, CENTRES, np.arange(100))
    i = bins.astype("i").clip(max=98)
    w = (bins - i).astype("f")
    z = y[:, i] + w * (y[:, i + 1] - y[:, i])
    # Preserve local power across narrow interpolated peaks. Don't lift
    # silence, and bound the correction even for very narrow whistles.
    rms = np.log(np.sum(np.exp(2 * y), axis=1) / np.sum(np.exp(2 * z), axis=1))
    z += np.clip(0.5 * rms, -0.10, 0.28)[:, None]
    return z


def _percussion(mel, count, bend):
    """Change timing by skipping or copying weak intervals between attacks.

    A 10 ms transient can disappear entirely under a faster nearest-neighbour
    clock. Each edit gets a disjoint time slot, with the quietest interior
    frame preferred. Preserve the centre of a sharp attack in both directions.
    """
    n = len(mel)
    changes = abs(count - n)
    if changes == 0:
        return mel
    phase = (np.arange(n) + 0.5) / n
    t = phase - bend * np.sin(np.pi * phase)
    slot = t * changes - np.arange(changes)[:, None]
    power = np.log(np.sum(np.exp(2 * mel), axis=1))
    cost = power + (slot - 0.5) ** 2
    indices = np.argmin(np.where((slot >= 0) & (slot < 1), cost, np.inf), axis=1)
    copies = np.ones(n, dtype="i")
    copies[indices] = 0 if count < n else 2
    return np.repeat(mel, copies, axis=0)


def _warble(t, spread, bend, jitter):
    """Reverse the phase of one learned whistle without turning off the air.

    Each interval uses a half cosine, so the first derivative is zero on both
    sides of a turn. Keep the time warp monotone within each interval and stay
    inside the trained whistle, clear of its quiet onset and release.
    """
    u, _, w = jitter
    if u + 0.36 * spread > 0.46:
        knots = (0.65, 0.25, 0.56, 0.25, 0.52, 0.15)
    elif u + 0.38 * spread < -0.53:
        knots = (0.71, 0.30, 0.59, 0.17, 0.54)
    else:
        knots = (0.58, 0.16, 0.47, 0.19, 0.58)
    p = np.asarray(knots)
    # The first and last eighth are spent opening and closing the air valve.
    x = np.clip((t + bend * np.sin(np.pi * t) - 0.125) / 0.75, 0, 1) * (len(p) - 1)
    i = x.astype("i").clip(0, len(p) - 2)
    mix = 0.5 - 0.5 * np.cos(np.pi * (x - i))
    phase = p[i] + mix * (p[i + 1] - p[i])
    span = 1.0 + 0.18 * w + 0.12 * spread
    return np.clip(0.36 + (phase - 0.36) * span + 0.028 * u, 0.13, 0.72)


def _groan_release(y):
    """Fade the glide of «ой» before its training example's next word."""
    n = max(4, round(0.12 * len(y)))
    t = np.linspace(0, 1, n, dtype="f")[:, None]
    high = np.clip((CENTRES - 500) / 2600, 0, 1).astype("f")
    loss = 16.5 * (t**1.2 + t**2.1) + 4 * high * (1 - np.exp(-4 * t**2))
    y[-n:] -= np.float32(SIZE) * loss


@dataclass(frozen=True)
class Gestures:
    source: str
    params: dict[str, np.ndarray]

    def __post_init__(self):
        if not re.fullmatch("[0-9a-f]{64}", self.source):
            raise ValueError("invalid vocal source")
        if self.params.keys() != FIELDS.keys():
            raise ValueError("missing vocal weights")
        for k, expected in FIELDS.items():
            x = self.params[k]
            if k == "frames":
                valid = x.dtype.kind in "iu" and np.all((x >= 16) & (x <= 240))
            else:
                valid = x.dtype == np.float32 and np.all(np.abs(x) <= 24)
            if x.shape != expected or not valid:
                raise ValueError(f"invalid vocal tensor {k}")
        if not np.all((self.params["sigma"] >= 1) & (self.params["sigma"] <= 4)):
            raise ValueError("invalid normalizer")

    @classmethod
    def load(cls, path: Path, source: str):
        if not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as z:
            if (
                z["version"].item() != VERSION
                or z["source"].item() != source
                or tuple(z["kinds"].tolist()) != KINDS
            ):
                return None
            return cls(source, {k: z[k] for k in FIELDS})

    def decode(self, index, phase):
        def layer(x, key):
            return x @ self.params[key + "_weight"].T + self.params[key + "_bias"]

        frames = int(self.params["frames"][index])
        x = coordinates(index, phase, frames)
        h = np.sin(3.25 * layer(x, "i"))
        z = np.sin(2.1 * layer(h, "h"))
        y = layer(z, "o") * self.params["sigma"] + self.params["mu"]
        return np.clip(y, -11.625, 5.375)

    def render(self, name, controls, rate=1.0, variant=0):
        """Continuous time and register controls, clipped at the network input."""
        if name not in COMMANDS:
            raise ValueError("unknown vocal request")
        index = KINDS.index("whistle" if name in ("whistle_low", "warble") else name)
        frames = int(self.params["frames"][index])
        if name == "warble":
            frames = int(self.params["frames"][KINDS.index("swoop")])
        ctrl = np.asarray(controls, "f")
        if ctrl.shape != (4,) or not np.isfinite(ctrl).all() or not np.isfinite(rate):
            raise ValueError("invalid gesture controls")
        if not isinstance(variant, int) or not 0 <= variant < 2**64:
            raise ValueError("expected an unsigned gesture variant")
        # Each token gets a reproducible, bounded variation. Zero selects
        # the unperturbed trajectory. Nothing changes between audio chunks.
        jitter = np.zeros(3)
        if variant:
            jitter = np.random.default_rng(variant).uniform(-1, 1, 3)
        pitch, spread, energy, pace = np.clip(ctrl, -1.65, 1.65)
        speed = np.clip(rate * np.exp(0.085 * pace + 0.038 * jitter[0]), 0.79, 1.24)
        n = max(14, round(frames / speed))
        bend = 0.013 * spread + 0.009 * jitter[1]
        if name in PERCUSSIVE:
            y = self.decode(index, np.linspace(0.0, 1.0, frames))
            y = _percussion(y, n, bend)
        else:
            t = np.linspace(0.0, 1.0, n)
            phase = (
                _warble(t, spread, bend, jitter)
                if name == "warble"
                else t + bend * np.sin(np.pi * t)
            )
            y = self.decode(index, phase)
        if name not in NOISE:
            shift = np.clip(0.064 * pitch + 0.020 * jitter[2], -0.095, 0.095)
            if name == "whistle_low":
                shift -= 0.295
            y = _warp(y, shift)
            if name == "whistle_low":
                y -= np.float32(3.0 * SIZE) * np.clip((CENTRES - 1700) / 1200, 0, 1)
            elif name == "warble":
                envelope = np.minimum(t * 5.5, (1 - t) * 4.95).clip(0, 1)
                y += np.asarray(2.42 * SIZE - 4 * (1 - envelope) ** 1.5, "f")[:, None]
            elif name == "groan":
                _groan_release(y)
        gain = np.clip(2.5 * energy + 0.4 * jitter[1], -3.0, 1.8)
        if name in ("burst", "scream", "puff"):
            gain -= 2.5
        elif name == "tut":
            gain -= 1.35
        y += np.float32(gain * SIZE)
        return np.clip(y, -11.625, 5.375)
