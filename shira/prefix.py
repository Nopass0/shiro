"""Incremental 32 ms command preview. No command is executed here."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .acoustic import FRAME, MELS, filters

HOP = 128
PACKET = 512
DIM = 2 * MELS + 4
EPS = np.float32(1e-9)


@lru_cache(maxsize=1)
def bank():
    m = filters()[1][::2].copy()
    return m / (m.sum(0, keepdims=True) + EPS)


class Mel:
    """Four causal STFTs. The caller can batch them during training."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.tail = np.zeros(FRAME - HOP + 1, "f")

    def frames(self, pcm):
        if np.ndim(pcm) != 1 or len(pcm) == 0 or len(pcm) % PACKET:
            raise ValueError("expected 32 ms packets at 16 kHz")
        x = np.concatenate((self.tail, np.asarray(pcm, np.float32) / 32768))
        self.tail = x[-len(self.tail) :].copy()
        d = x[1:] - 0.97 * x[:-1]
        windows = (
            np.lib.stride_tricks.sliding_window_view(d, FRAME)[::HOP] * filters()[0]
        )
        power = np.abs(np.fft.rfft(windows, 512)).astype("f") ** 2
        return np.log((power @ bank()).reshape(-1, 4, MELS) + EPS)


def features(frames):
    """Local shape, slope and contrast. No normalization across packets."""
    mean = frames.mean(axis=-1, keepdims=True)
    x = (frames - mean) * 0.25
    strength = 0.1 * mean.squeeze(-1) + 1.0
    return np.concatenate(
        (
            x.mean(-2),
            (x[..., 3, :] + x[..., 2, :] - x[..., 1, :] - x[..., 0, :]) * 0.5,
            strength,
        ),
        axis=-1,
    ).astype("f")


WIDTH = 56
LAYERS = 4
CLASSES = 13


def shapes():
    s = {
        "enter": (WIDTH, DIM),
        "bias": (WIDTH,),
        "read": (CLASSES, WIDTH),
        "out": (CLASSES,),
    }
    for i in range(LAYERS):
        s[f"w{i}"] = (WIDTH, 3, WIDTH)
        for k in "bst":
            s[f"{k}{i}"] = (WIDTH,)
    return s


class Step:
    """Exact causal convolution via a bounded ring per layer."""

    def __init__(self, params):
        for name, size in shapes().items():
            value = params[name]
            if (
                value.dtype != np.float32
                or value.shape != size
                or not np.isfinite(value).all()
            ):
                raise ValueError("invalid preview network")
        self.enter, self.bias = params["enter"], params["bias"]
        self.read, self.out = params["read"], params["out"]
        self.layers = [
            (
                np.zeros((2 << i, WIDTH), "f"),
                params[f"w{i}"].reshape(WIDTH, -1),
                params[f"b{i}"],
                params[f"s{i}"],
                params[f"t{i}"],
            )
            for i in range(LAYERS)
        ]
        self.scratch = np.empty((3, WIDTH), "f")
        self.reset()

    def reset(self):
        self.count = 0
        for ring, *_ in self.layers:
            ring.fill(0)
        self.scratch.fill(0)

    def push(self, features):
        z = self.enter @ features + self.bias
        for ring, w, b, s, t in self.layers:
            j = self.count % len(ring)
            self.scratch[0] = ring[j]
            self.scratch[1] = ring[j - len(ring) // 2]
            self.scratch[2] = z
            ring[j] = z
            v = w @ self.scratch.reshape(-1) + b
            v -= v.sum() * (1.0 / WIDTH)
            v = v * (1.0 / np.sqrt(v @ v * (1.0 / WIDTH) + 1e-5)) * s + t
            z = z + v / (1.0 + np.exp(-v))
        self.count += 1
        logits = self.read @ z + self.out
        p = np.exp(logits - logits.max())
        return p / p.sum()


class Preview:
    """A short-lived subtitle only. The stop path and final transcript are separate."""

    def __init__(self, path):
        self.mel = Mel()
        with np.load(path, allow_pickle=False) as z:
            n = int(z["count"].item())
            self.hold = int(z["hold"].item())
            self.cut = float(z["cut"].item())
            if (
                not 1 <= n <= 3
                or not 1 <= self.hold <= 5
                or not 0.92 <= self.cut <= 1.0
            ):
                raise ValueError("invalid preview policy")
            self.ensemble = [
                Step({k: z[f"m{i}_{k}"] for k in shapes()}) for i in range(n)
            ]
        self.reset()

    def reset(self):
        self.mel.reset()
        for m in self.ensemble:
            m.reset()
        self.streak = self.last = 0
        self.sent = False

    def push(self, pcm, eligible):
        if self.sent:
            return None
        x = features(self.mel.frames(pcm))[0]
        p = self.ensemble[0].push(x)
        for model in self.ensemble[1:]:
            p = np.minimum(p, model.push(x))
        self.last, self.streak, proposal = accept(
            p, self.cut, self.hold, self.last, self.streak, eligible
        )
        if proposal:
            self.sent = True
        return proposal


def accept(p, cut, hold, last, streak, eligible):
    k = int(p.argmax()) if eligible else 0
    if k < 2 or p[k] < cut:
        return 0, 0, None
    streak = streak + 1 if k == last else 1
    return k, streak, (k, float(p[k])) if streak >= hold else None
