"""Post-flow harmonic retuning experiments for Shiro cl15.

A memoryless 16x16x1 residual runs on each active spectral band. Every input
is in the current mel frame, so a stream can produce exactly the same result
without a lookahead buffer. These experiments do not change DesktopVoice.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from shira.mel_dialogue import CENTRES
from shira.mel_emphasis import SOURCE

VERSION = "shiro-carrier-1"
PARAMS = {"A.weight": (16, 16), "A.bias": (16,), "B.weight": (1, 16), "B.bias": (1,)}
FQ = CENTRES.astype("f")


def mean(y, width):
    x = np.pad(y, ((0, 0), (width, width)), mode="edge")
    w = np.arange(-width, width + 1, dtype="f") / width
    k = np.exp(-2 * w * w)
    k /= k.sum()
    return np.lib.stride_tricks.sliding_window_view(x, 2 * width + 1, -1) @ k


TILT = np.minimum(1.0, np.maximum(0.0, (4400.0 - CENTRES) / 2550.0)).astype("f")
GAIN = (1.0 - np.exp(-0.5 * (CENTRES / 95.0) ** 2)).astype("f")
COEFF = np.float32(np.log1p(12000 / 700) / 101)


def warp(mel, delta, *, align_null=True):
    """Move harmonic detail and restore up to 9.2 dB of broadband level.

    Setting align_null=False reproduces the initial fitting kernel, including
    floating-point interpolation error at zero shift. Inference copies all
    explicitly inactive frames bit-for-bit.
    """
    if (
        mel.ndim != 2
        or len(mel) == 0
        or mel.shape[1] != 100
        or delta.shape != (len(mel),)
        or not np.isfinite(mel).all()
        or not np.isfinite(delta).all()
        or np.max(np.abs(delta)) > 3.0
        or mel.dtype != np.float32
        or delta.dtype != np.float32
    ):
        raise ValueError("expected bounded float32 log mel and semitone movements")
    if np.max(np.abs(mel)) > 13.0:
        raise ValueError("unsafe mel range")
    if not np.any(delta):
        return mel
    detail = mel - 0.92 * mean(mel, 9)
    cubic = 0.86
    # Horizontal inverse warp in the actual HTK mel coordinate system.
    hz = FQ[None, :] * np.exp(np.float32(-np.log(2) / 12.0) * delta[:, None])
    positions = np.log1p(hz / 700.0) / COEFF - 1.0
    a = np.maximum(0.0, np.minimum(98.999, positions))
    j = a.astype("i")
    u = (a - j).astype("f")
    rows = np.arange(len(j))[:, None]
    y = detail[rows, j] * (1 - u) + detail[rows, j + 1] * u
    d0 = detail[rows, j + 1] - 2 * detail[rows, j] + detail[rows, np.maximum(j - 1, 0)]
    d1 = detail[rows, np.minimum(j + 2, 99)] - 2 * detail[rows, j + 1] + detail[rows, j]
    y -= cubic * u * (1 - u) * ((1 - u) * d0 + u * d1)
    offset = np.clip((y - detail) * TILT * GAIN, -15.0, 15.0)
    # Preserve frame energy per active speech frame with a modest floor mask.
    a = np.exp(np.maximum(-28.0, 2 * mel))
    b = a * np.exp(2 * offset)
    scale = np.minimum(
        1.06, np.maximum(-1.06, 0.5 * np.log((a.sum(1) + 1e-7) / (b.sum(1) + 1e-7)))
    )
    out = mel + offset + scale[:, None]
    if align_null:
        out[delta == 0.0] = mel[delta == 0.0]
    return out


def smooth(x, width=5):
    v = np.arange(-width, width + 1, dtype="f")
    k = np.exp(-0.5 * (v / (width * 0.48)) ** 2)
    return np.lib.stride_tricks.sliding_window_view(
        np.pad(x, ((0, 0), (width, width)), mode="edge"), len(k), -1
    ) @ (k / k.sum())


def level(x):
    return 0.5 * np.log(np.exp(2 * x).sum(-1, keepdims=True))


def correction(m, q, z, d, w):
    old = smooth(m)
    a = smooth(z)
    body = ((m - level(m)) * 0.33 + 0.84).clip(-1.8, 1.8)
    h = FQ[None, :] / (245.0 * np.exp(0.25 * q[:, :1]))
    decay = np.exp(-0.19 * h)
    block = np.cos(6.283185 * h) * decay
    goal = np.cos(6.283185 * h * np.exp(-0.057762265 * d[:, None])) * decay

    def shared(x):
        return np.broadcast_to(np.asarray(x, dtype="f"), m.shape)

    raw = (z - m) * 0.52
    xs = [
        raw,
        0.5 * (m - old),
        0.5 * (z - a),
        body,
        shared((FQ / 1800.0 - 0.7).clip(max=1.6)),
        shared(0.56 * d[:, None]),
        shared(0.5 * np.abs(d[:, None])),
        shared(q[:, :1] * 0.7),
        block,
        goal,
    ]
    for x in (m, z):
        left = np.pad(x[:, :-1], ((0, 0), (1, 0)), mode="edge") - x
        right = np.pad(x[:, 1:], ((0, 0), (0, 1)), mode="edge") - x
        xs.extend([0.31 * left, 0.31 * right, 0.19 * (left + right)])
    x = np.stack(xs, axis=-1).clip(-2.2, 2.2)
    a, b, c, e = w
    h = np.tanh(x.reshape(-1, 16) @ a.T + b)
    k = np.tanh(h @ c[0] + e[0]).reshape(m.shape)
    mask = np.minimum(1.0, np.abs(d[:, None]) * 1.47) * (
        1.0 - ((FQ[None] - 3600.0) / 2150.0).clip(0.0, 1.0)
    )
    return mask * (0.84 * k)


@dataclass(frozen=True)
class Carrier:
    source: str
    weights: dict

    def __post_init__(self):
        if self.source != SOURCE or set(self.weights) != set(PARAMS):
            raise ValueError("incompatible carrier profile")
        for name, shape in PARAMS.items():
            a = self.weights[name]
            if (
                a.dtype != np.float32
                or a.shape != shape
                or not np.isfinite(a).all()
                or np.max(abs(a)) > 20
            ):
                raise ValueError("invalid carrier parameters")

    @classmethod
    def load(cls, path, source):
        if source != SOURCE or not path.is_file():
            return None
        with np.load(path, allow_pickle=False) as z:
            if z["source"].item() != source or z["version"].item() != VERSION:
                return None
            return cls(source, {k: z[k] for k in PARAMS})

    def restore(self, mel, q, delta, amount=1.0):
        if (
            q.shape != (len(mel), 4)
            or q.dtype != np.float32
            or not np.isfinite(q).all()
            or np.max(abs(q), initial=0) > 20
            or not 0 <= amount <= 1
        ):
            raise ValueError("invalid frame hints or amount")
        z = warp(mel, delta)
        if amount == 0 or z is mel:
            return z
        params = tuple(self.weights[k] for k in PARAMS)
        out = z + amount * correction(mel, q, z, delta, params)
        calibrated = out - (level(out) - level(z)).clip(-0.65, 0.65)
        calibrated[delta == 0] = mel[delta == 0]
        return calibrated
