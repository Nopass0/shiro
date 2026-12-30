"""Frame-local optical estimates and a bounded history, no input hook or game API."""

from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from bench.motion_periphery import alignment
from bench.motion_periphery_fit import apply, areas

HERE = Path(__file__).resolve().parent
KEYS = ("W", "S", "A", "D", "SPACE", "CTRL", "SHIFT")
CODES = ("fwd", "back", "left", "right", "jump", "sprint", "sneak")
HOLD = ("readout", "forecast")
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)


class Guess:
    def __init__(self, turn=None, p=0.0, keys=0):
        self.turn = turn
        self.score = float(p)
        self.keys = keys


class Frame:
    def __init__(self, reason="start"):
        self.reason = reason
        self.actual = Guess()
        self.forecast = Guess()
        self.center = np.zeros(2, "f")
        self.vote = np.zeros(2, "f")
        self.ratio = 0.0
        self.spread = 0.0
        self.valid = False


class Weights:
    def __init__(self, root, profile):
        self.policy = profile
        self.blob = (root / profile["name"]).read_bytes()
        if hashlib.sha256(self.blob).hexdigest() != profile["sha256"]:
            raise ValueError("Повреждены веса Ши́ро")
        self.width = profile["hidden"]
        self.threshold = np.array(profile["thresholds"], "f")

    def predict(self, x, visible):
        xy, p = apply(self.blob, x, hidden=self.width)
        a = xy[0]
        flags = p[0, 3:] >= self.threshold
        for i, j in [(0, 1), (2, 3), (5, 6)]:
            if flags[i] and flags[j]:
                flags[i] = flags[j] = False
        keys = sum(1 << i for i, t in enumerate(flags) if t)
        ok = (
            visible
            and math.hypot(*a) >= self.policy["length"]
            and p[0, 0] >= self.policy["confidence"]
        )
        return Guess(-a if ok else None, p[0, 0], keys)


class Sensor:
    def __init__(self, root=HERE):
        info = json.loads((root / "optics.json").read_bytes())
        self.nets = [Weights(root, info[n]) for n in HOLD]
        self.history = deque(maxlen=12)
        self.reset()

    def reset(self):
        self.last = None
        self.history.clear()

    def descriptor(self, rows, ready=True):
        f = Frame("qualities")
        x, center, vote, good = areas(rows[None].astype("f2").astype("f"))
        now = x[0, :45]
        previous = self.history[-1] if self.history else np.zeros_like(now)
        h = list(self.history)
        recent = sum(h[-4:], start=np.zeros_like(now, dtype=np.float64)) / 4
        old = sum(h[-12:-4], start=np.zeros_like(now, dtype=np.float64)) / 8
        recent = recent.astype("f")
        old = old.astype("f")
        v = np.concatenate(
            (now, previous, now - previous, recent, now - recent, old, now - old)
        )[None]
        self.history.append(now)
        f.ratio = float(now[0])
        f.spread = math.hypot(*now[3:5])
        if not good[0] or not ready:
            return f
        f.valid = True
        f.center = center[0]
        f.vote = vote[0]
        f.reason = "ok"
        visible = math.hypot(*f.center) >= 0.1
        f.actual, f.forecast = (n.predict(v, visible) for n in self.nets)
        return f

    def update(self, rgb):
        if rgb.shape != (72, 128, 3) or rgb.dtype != np.uint8:
            self.reset()
            raise ValueError("Ожидается кадр RGB 128 × 72")
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        prev = self.last
        self.last = gray
        if prev is None:
            return Frame("start")
        if np.array_equal(prev, gray):
            self.history.clear()
            return Frame("repeat")
        delta = float(cv2.mean(cv2.absdiff(gray, prev))[0])
        if delta > 52 or int(np.ptp(gray)) < 9:
            self.history.clear()
            return Frame("cut")
        sample = self.descriptor(alignment(prev, gray))
        if not sample.valid:
            self.history.clear()
        return sample
