"""A small stop-only streaming detector for the isolated movement test.

All features are causal. No device or OS control is attached to this module.
One state per stream, never shared between the desktop, voice and demo.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from .prefix import DIM, Mel, features

WIDTH = 32
FILE = "brake.npz"
DELAYS = (1, 2, 4)


def dimensions():
    yield "head", (WIDTH, DIM)
    yield "bias", (WIDTH,)
    yield "out", (2, WIDTH)
    yield "end", (2,)
    for i in range(len(DELAYS)):
        yield f"w{i}", (WIDTH, 3, WIDTH)
        for key in "bst":
            yield f"{key}{i}", (WIDTH,)


def scalar(z, key, kind, lo, hi):
    a = z[key]
    if a.shape != () or a.dtype != np.dtype(kind) or not lo <= a.item() <= hi:
        raise ValueError("Invalid acoustic command policy")
    return a.item()


class Step:
    def __init__(self, z, index):
        params = {}
        for key, shape in dimensions():
            a = z[f"m{index}_{key}"]
            if (
                a.shape != shape
                or a.dtype != np.dtype("f")
                or not np.isfinite(a).all()
                or np.abs(a).max() > 40
            ):
                raise ValueError("Invalid stop weights")
            params[key] = a
        self.project = params["head"]
        self.bias = params["bias"]
        self.read = params["out"][1] - params["out"][0]
        self.end = params["end"][1] - params["end"][0]
        self.layers = [
            (
                np.zeros((2 * d, WIDTH), "f"),
                params[f"w{i}"].reshape(WIDTH, -1),
                params[f"b{i}"],
                params[f"s{i}"],
                params[f"t{i}"],
            )
            for i, d in enumerate(DELAYS)
        ]
        self.scratch = np.empty((3, WIDTH), "f")
        self.reset()

    def reset(self):
        self.index = 0
        for ring, *_ in self.layers:
            ring.fill(0.0)
        self.scratch.fill(0.0)

    def push(self, x):
        state = self.project @ x + self.bias
        for ring, w, b, scale, offset in self.layers:
            ix = self.index % len(ring)
            self.scratch[0] = ring[ix]
            self.scratch[1] = ring[ix - len(ring) // 2]
            self.scratch[2] = state
            ring[ix] = state
            v = w @ self.scratch.reshape(-1) + b
            v -= v.sum() * (1.0 / WIDTH)
            v *= 1 / np.sqrt((v @ v) / WIDTH + 1.0e-5)
            v = v * scale + offset
            state = state + v / (1 + np.exp(-np.clip(v, -80.0, 80.0)))
        self.index += 1
        return float(self.read @ state + self.end)


class Brake:
    def __init__(self, file):
        path = Path(file)
        if path.stat().st_size > 200000:
            raise ValueError("Unexpected acoustic file")
        with np.load(path, allow_pickle=False) as z:
            scalar(z, "rev", "i4", 1, 1)
            count = scalar(z, "count", "i4", 1, 2)
            self.minimum = bool(scalar(z, "method", "i4", 0, 1))
            self.hold = scalar(z, "hold", "i4", 1, 4)
            self.cut = scalar(z, "cut", "f4", 1.5, 30)
            self.nets = [Step(z, i) for i in range(count)]
        self.mel = Mel()
        self.pending = deque(maxlen=self.hold)
        self.reset()

    @classmethod
    def optional(cls, folder):
        try:
            return cls(Path(folder) / FILE)
        except (ValueError, KeyError, TypeError, EOFError, OSError, BadZipFile):
            return None

    def reset(self):
        self.mel.reset()
        self.pending.clear()
        self.sent = False
        for net in self.nets:
            net.reset()

    def step(self, pcm):
        if (
            not isinstance(pcm, np.ndarray)
            or pcm.shape != (512,)
            or pcm.dtype != np.dtype("<i2")
        ):
            raise ValueError("Expected 32ms mono int16")
        return self.score(features(self.mel.frames(pcm))[0])

    def score(self, x):
        a = self.nets[0].push(x)
        if len(self.nets) == 1:
            return a
        b = self.nets[1].push(x)
        return min(a, b) if self.minimum else 0.5 * (a + b)

    def trigger(self, score, active):
        if self.sent:
            return False
        if not active or not np.isfinite(score) or score < self.cut:
            self.pending.clear()
            return False
        self.pending.append(score)
        self.sent = len(self.pending) >= self.hold
        return self.sent
