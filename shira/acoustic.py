"""Waveform front-end and tiny fast command network (100 ms stride)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .ocr import session
from .policy import softmax

COMMANDS = (
    "other",
    "stop",
    "no",
    "yes",
    "up",
    "down",
    "backward",
    "forward",
    "left",
    "right",
    "on",
    "off",
    "go",
)
WORDS = (
    "",
    "стой",
    "нет",
    "да",
    "вверх",
    "вниз",
    "назад",
    "вперед",
    "налево",
    "направо",
    "включи",
    "выключи",
    "иди",
)
SR = 16000
FRAME = 400
HOP = 160
MELS = 40


@lru_cache(maxsize=1)
def filters():
    hz = np.arange(513) * SR / 1024
    lo, hi = 1127 * np.log(1 + np.array([70, 7650]) / 700)
    points = 700 * np.expm1(np.linspace(lo, hi, MELS + 2) / 1127)
    side = hz[None, :] - points[:, None]
    rise = side[:-2] / (points[1:-1] - points[:-2])[:, None]
    fall = -side[2:] / (points[2:] - points[1:-1])[:, None]
    mel = np.maximum(0.0, np.minimum(rise, fall))
    return np.hanning(FRAME).astype(np.float32), np.ascontiguousarray(
        (mel / (mel.sum(1, keepdims=True) + 1.0e-8)).T, dtype=np.float32
    )


def spectrum(x):
    window, mel = filters()
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 1 or not FRAME <= len(x) <= SR * 30:
        raise ValueError("wrong sample count")
    x = np.diff(x, prepend=np.float32(0.0)) + 0.03 * np.roll(x, 1)
    frames = np.lib.stride_tricks.sliding_window_view(x, FRAME)[::HOP] * window
    p = np.abs(np.fft.rfft(frames, 1024)).astype(np.float32)
    return np.log(np.maximum((p * p) @ mel, 1.0e-7))


def cmvn(x):
    z = x - x.max(axis=(-1, -2), keepdims=True)
    z = np.maximum(z, -15.0)
    return (z - z.mean(axis=(-1, -2), keepdims=True)) / (
        z.std(axis=(-1, -2), keepdims=True) + 0.1
    )


class Spotter:
    def __init__(self, path):
        self.net = session(path, 1)
        self.reset()

    def reset(self):
        self.tail = np.zeros(FRAME - HOP, np.float32)
        self.history = np.full((100, MELS), np.log(1.0e-7), dtype=np.float32)

    def push(self, pcm):
        if len(pcm) != 1600:
            raise ValueError("100 ms mono 16k expected")
        x = np.concatenate([self.tail, np.asarray(pcm, np.float32) / 32768])
        self.tail = x[-(FRAME - HOP) :].copy()
        self.history[:-10] = self.history[10:]
        self.history[-10:] = spectrum(x)
        logits = self.net.run(None, {"mel": cmvn(self.history)[None, None]})[0][0]
        prob = softmax(logits)
        k = int(prob.argmax())
        return k, float(prob[k])


class Activity:
    def __init__(self, path):
        self.net = session(path, 1)
        self.rate = np.array(SR, dtype=np.int64)
        self.reset()

    def reset(self):
        self.state = np.zeros((2, 1, 128), np.float32)
        self.tail = np.zeros(64, np.float32)

    def probability(self, pcm):
        if len(pcm) != 512:
            raise ValueError("32 ms mono 16k expected")
        x = np.concatenate((self.tail, np.asarray(pcm, np.float32) / 32768))
        self.tail = x[-64:].copy()
        p, self.state = self.net.run(
            None, {"input": x[None], "state": self.state, "sr": self.rate}
        )
        return float(p.item())
