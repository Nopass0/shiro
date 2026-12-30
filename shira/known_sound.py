"""Private single-example sound memory. No speech decoding, file IO or actuators."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

RATE = 16000
PACKET = 512
FRAME = 512
HOP = 256
SPAN = 48  # 784 ms including the overlap
EVERY = 8  # 128 ms
LEARN = 80  # 2.56 s
BINS = 40
VARIANTS = (1.0, 0.975, 1.025)
HANN = np.hanning(FRAME).astype("f")


def _bank():
    # Constant-Q above ~500 Hz, wider in relative terms near DC.
    f = np.fft.rfftfreq(FRAME, 1 / RATE)
    edges = np.geomspace(570, 8100, BINS + 2) - 500
    up = (f[:, None] - edges[:-2]) / np.diff(edges)[:-1]
    down = (edges[2:] - f[:, None]) / np.diff(edges)[1:]
    m = np.maximum(0, np.minimum(up, down))
    return (m / m.sum(axis=0)).astype("f"), edges[1:-1]


BANK, CENTERS = _bank()


def spectrum(x):
    """Small positive power compression, no future normalization/look-ahead."""
    y = np.lib.stride_tricks.sliding_window_view(x, FRAME)[::HOP]
    ft = np.fft.rfft(y * HANN)
    power = (ft.real**2 + ft.imag**2).astype("f")
    # Explicit einsum avoids firing up a BLAS worker pool every 128 ms.
    z = np.einsum("tf,fb->tb", power, BANK)
    return np.sqrt(np.sqrt(z))


def _unit(x, axis=-1, eps=1e-12):
    return x / np.sqrt(np.sum(x * x, axis=axis, keepdims=True) + eps)


def _warp(x, ratio):
    if ratio == 1:
        return x
    t = np.arange(len(x))
    at = np.clip((t - 0.5 * (SPAN - 1)) * ratio + 0.5 * (SPAN - 1), 0, SPAN - 1)
    bf = np.interp(CENTERS / ratio, CENTERS, np.arange(BINS))

    def blend(a, b):
        ix = np.floor(b).astype(int)
        return a[ix] + (a[np.ceil(b).astype(int)] - a[ix]) * (b - ix)[:, None]

    return blend(blend(x, at).T, bf).T.astype("f")


def _derive(x):
    raw = _unit(x, (-2, -1))
    # Sum in each band of 'change' is zero. Constant background drops out
    # of the dot product, while 'shape' preserves stationary narrow peaks.
    mean = x.mean(-2, keepdims=True)
    change = _unit(x - mean, (-2, -1))
    shape = _unit(x - x.mean(-1, keepdims=True), (-2, -1))
    d = x[..., 2:, :] - x[..., :-2, :]
    flux = _unit(d, (-2, -1))
    curve = x.mean(-1)
    curve = _unit(curve - curve.mean(-1, keepdims=True))
    onset = _unit(np.maximum(d, 0), (-2, -1))
    timbre = _unit(mean[..., 0, :])
    return raw, change, shape, flux, curve, onset, timbre


@dataclass(frozen=True)
class Signature:
    codes: np.ndarray
    features: tuple

    @classmethod
    def from_codes(cls, codes):
        if codes.dtype != np.uint8 or codes.shape != (SPAN, BINS) or codes.max() != 255:
            raise ValueError("bad sound signature")
        x = codes.astype("f") / 255
        bank = np.stack([_warp(x, v) for v in VARIANTS])
        return cls(codes.copy(), _derive(bank))

    @property
    def size(self):
        return self.codes.nbytes + sum(t.nbytes for t in self.features)


def enroll(pcm, *, with_position=False):
    if pcm.dtype != np.dtype("<i2") or pcm.shape != (LEARN * PACKET,):
        raise ValueError("expected 80 PCM16 frames")
    x = pcm.astype("f") / 32768
    if np.max(np.abs(x)) < 0.008 or np.mean(np.abs(x) >= 0.999) > 0.015:
        return None
    y = spectrum(x)
    energy = (y**4).sum(1)
    attack = np.maximum(0, np.diff(y, axis=0, prepend=y[:1]))
    novelty = (attack * attack).sum(1)
    strength = energy**0.5 + 1.25 * novelty
    # Include a little context before the loudest event, prefer a quick
    # decision afterwards. No padding, including near a recording boundary.
    weights = np.exp(-0.5 * ((np.arange(SPAN) - 29) / 10) ** 2)
    start = int(np.argmax(np.correlate(strength, weights, mode="valid")))
    ref = y[start : start + SPAN]
    if ref.max() < 0.012:
        return None
    out = Signature.from_codes(np.rint(ref * (255.0 / ref.max())).astype("u1"))
    return (out, start * HOP) if with_position else out


def _matrix(a, b):
    return np.einsum("ij,kj->ik", a.reshape(len(a), -1), b.reshape(len(b), -1))


def _align(reference, query):
    # k candidate starts x 3 small rate variants x 7 similarity functions.
    matrices = [_matrix(u, v) for u, v in zip(query, reference.features, strict=True)]
    _raw, change, shape, flux, curve, _onset, _timbre = matrices
    align = 0.43 * change + 0.28 * flux + 0.20 * shape + 0.09 * curve
    return np.stack(matrices + [align], axis=-1)


def _select(cube):
    # Per hop, only the best joint alignment is used. Max pooling of
    # separate channels also reveals whether their best lags agree.
    batch = cube.shape[0]
    flat = cube.reshape(batch, EVERY * len(VARIANTS), -1)
    pos = flat[:, :, -1].argmax(-1)
    winner = flat[np.arange(batch), pos]
    neighbor = cube.max(2)
    distant = np.abs(np.arange(EVERY)[None, :] - (pos // len(VARIANTS))[:, None]) >= 3
    rest = np.where(distant[:, :, None], neighbor, -2).max(1)
    best = neighbor.max(1)
    return np.concatenate(
        (winner, winner - rest, best - winner, winner - neighbor.mean(1)), axis=1
    )


WIDTH = 32


def compare(ref, y):
    """Score one or more successive hops, with SPAN-1 frames of history."""
    if y.ndim != 2 or y.shape[1] != BINS or (len(y) - SPAN + 1) % EVERY:
        raise ValueError("incomplete hop")
    panels = np.lib.stride_tricks.sliding_window_view(y, SPAN, axis=0).swapaxes(1, 2)
    scores = _align(ref, _derive(panels))
    return _select(scores.reshape(-1, EVERY, len(VARIANTS), 8))


class Head:
    def __init__(self, path: Path):
        with np.load(path, allow_pickle=False) as d:
            self.center, self.inv, self.w, self.b, self.v, self.offset, self.cut = (
                d[k].copy() for k in ("center", "inv", "w", "b", "v", "offset", "cut")
            )
        expected = ((WIDTH,), (WIDTH,), (16, WIDTH), (16,), (16,), (), ())
        for a, shape in zip(vars(self).values(), expected, strict=True):
            if (
                a.dtype != np.dtype("<f4")
                or a.shape != shape
                or not np.isfinite(a).all()
            ):
                raise ValueError("invalid familiar sound model")
        if not (self.inv > 0).all() or not 0 < self.cut < 1:
            raise ValueError("invalid acoustic calibration")

    def score(self, x):
        z = np.clip((x - self.center) * self.inv, -5.0, 5.0)
        hidden = np.tanh(np.einsum("...j,ij->...i", z, self.w) + self.b)
        logit = np.einsum("...i,i->...", hidden, self.v) + self.offset
        return 1 / (1 + np.exp(-np.clip(logit, -35.0, 35.0)))


class Stream:
    """O(1) storage and constant work per hop regardless of session duration."""

    def __init__(self, signature, model):
        self.ref = signature
        self.model = model
        self.buffer = np.zeros((EVERY + 1) * HOP, "f")
        self.history = np.zeros((SPAN - 1 + EVERY, BINS), "f")
        self.at = HOP
        self.elapsed = 0

    def step(self, pcm):
        if pcm.dtype != np.dtype("<i2") or pcm.shape != (PACKET,):
            raise ValueError("expected one PCM16 packet")
        self.buffer[self.at : self.at + PACKET] = pcm.astype("f") / 32768
        self.at += PACKET
        self.elapsed += 1
        if self.at < len(self.buffer):
            return None
        self.at = HOP
        self.history[:-EVERY] = self.history[EVERY:]
        self.history[-EVERY:] = spectrum(self.buffer)
        self.buffer[:HOP] = self.buffer[-HOP:]
        if self.elapsed < SPAN // 2:
            return None
        if self.history.max() < 0.012:
            return 0.0
        return float(self.model.score(compare(self.ref, self.history))[0])
