"""Offline transfer from paired internal and final letters. Always keep the original text."""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench.voice_carry import END
from bench.voice_coast import WIDTH, digest_params, features, predict
from bench.voice_coast_fit import TAIL, D
from shira import mel_contact
from shira.mel import letters
from shira.mel_final import _PROTECTED, VOWELS
from shira.mel_links import ramp
from shira.mel_profile import VoiceProfile


def load(path, report=Path("reports/voice_coast_fit.json")):
    ref = json.loads(report.read_text(encoding="utf-8"))
    with np.load(path, allow_pickle=False) as data:
        w = dict(data)
    shapes = {
        "input": (WIDTH, D + 12 + 7 + 11 + 40),
        "context": (WIDTH, 3 * WIDTH),
        "output": (D + 1, WIDTH),
    }
    expected = {k + ".weight": v for k, v in shapes.items()}
    expected.update({k + ".bias": v[:1] for k, v in shapes.items()})
    if (
        w.keys() != expected.keys()
        or any(
            t.dtype != np.float32 or not np.isfinite(t).all() or t.shape != expected[k]
            for k, t in w.items()
        )
        or digest_params(w) != ref["weights"]
    ):
        raise ValueError("invalid transfer weights")
    return w


def tail(plain, hints):
    hit = END.search(plain)
    if (
        not hit
        or len(plain) != len(hints)
        or hit.start() < 5
        or not plain[hit.start() - 1].isalpha()
    ):
        return None
    word = hit[1]
    if (
        not 3 <= len(word) <= 14
        or word in _PROTECTED
        or np.sum(hints[hit.start() + 1 : -1, 2]) != 1
        or sum(c in VOWELS for c in word) < 2
        or hints[-2, 2]
        or hints[-3, 2]
        and word[-1] not in VOWELS
    ):
        return None
    return word


@dataclass(frozen=True)
class Blend:
    lexical: float = 0.7
    boundary: float = 0.68
    duration: float = 0.7
    pause: float = 0.92
    pad: float = 11.0
    minimum: float = 0
    compensate: bool = False
    knee: float | None = None
    clock_head: float = 1.0


def residual(w, text, x, prior, n, pause):
    ids, hints = letters(text)
    if x.shape != (1, len(ids), D) or prior.size != len(ids) or not 3 <= n < TAIL:
        raise ValueError("invalid end context")
    where = slice(-TAIL, None)
    active = (np.arange(TAIL) >= TAIL - n - 1).astype("f")
    raw = np.asarray(prior).reshape(-1)
    val = features(
        ids[None, where],
        hints[None, where],
        x[:, where],
        raw[None, where],
        active[None],
        np.array([pause], "f"),
    )
    y = predict(w, val)[0]
    target = np.expm1(np.clip(raw[where] + y[:, -1] + 2, 0, 4.2)) * 1.09
    return y[:, :D], target


def plan(x, word, res, setting):
    n = min(len(word), TAIL - 1)
    hidden, clock = res
    start = -n - 1
    u = ramp((np.arange(start, 0) + 8.0) / 4.0)
    if setting.knee is not None:
        u = ramp((np.arange(-n, 1) + setting.knee) / (setting.knee - 1.5))
    v = setting.lexical * u
    v[-1] = setting.boundary
    y = x.copy()
    y[0, start:] += v[:, None] * hidden[start:]
    weight = u[:-1].copy()
    weight[:-1] *= setting.clock_head
    return y, (clock[start:-1], weight)


def timing(d, rate, proposal, setting):
    clock, weight = proposal
    part = slice(-len(clock) - 1, -1)
    q = d.copy()
    target = np.clip(clock, 2, 18)
    target[-1] = np.clip(target[-1], max(2, setting.minimum), 15)
    q[part] = np.rint(
        d[part] + weight * setting.duration * (target * rate / 1.09 - d[part])
    )
    if setting.compensate:
        q[part] = np.maximum(q[part], d[part])
    if setting.pad > 0:
        q[-1] = round(setting.pad * rate / 1.09)
    if q.min() < 0 or q.sum() > 2048:
        raise ValueError("invalid corrected clock")
    return d if np.array_equal(q, d) else q


class Slot:
    tap = True

    def __init__(self, w, word, setting):
        self.word = word
        self.w = w
        self.setting = setting
        self.prior = None

    def features(self, text, controls, enc, x):
        if self.prior is None:
            raise ValueError("missing calibrated clock")
        setting = self.setting
        n = min(len(self.word), TAIL - 1)
        res = residual(self.w, text, x, self.prior, n, setting.pause)
        y, self.proposal = plan(x, self.word, res, setting)
        return y

    def clock(self, d, rate):
        return timing(d, rate, self.proposal, self.setting)

    def spectrum(self, d, prior):
        return prior


@contextmanager
def context(w, choose):
    original = mel_contact.locate
    timing = VoiceProfile.timing
    slot = None

    def locate(plain, hints):
        nonlocal slot
        slot = None
        direct = original(plain, hints)
        if direct is not None:
            return direct
        word = tail(plain, hints)
        answer = None if word is None else choose(word)
        if answer is not None:
            slot = Slot(w, word, answer)
        return slot

    def note(profile, h, x, d):
        t = timing(profile, h, x, d)
        if slot is not None:
            slot.prior = t.reshape(-1)
        return t

    with (
        patch.object(mel_contact, "locate", locate),
        patch.object(VoiceProfile, "timing", note),
    ):
        yield
