"""Offline 24 kHz mono Vocos synthesis. Runtime dependencies: NumPy and ORT."""

from __future__ import annotations

import operator
from pathlib import Path

import numpy as np

FORMAT = "vocos-mel24-v1"
CHANNELS = 100
HOP = 256
FFT = 1024
BINS = FFT // 2 + 1
RADIUS = 3 * (1 + 8)  # Input convolution and eight depthwise 7-tap filters.
FIRST = 24
BATCH = 128

LICENSE = """MIT License

Copyright (c) 2023 Charactr Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def _positive(x):
    if isinstance(x, (bool, np.bool_)) or operator.index(x) <= 0:
        raise ValueError("expected a positive integer")
    return int(x)


def _validate(mel):
    value = np.asarray(mel)
    if (
        value.ndim != 2
        or value.shape[1] != CHANNELS
        or value.dtype != np.float32
        or not np.isfinite(value).all()
    ):
        raise ValueError("expected finite float32 natural log mel [frames, 100]")
    return np.ascontiguousarray(value)


def _istft(coefficients, window):
    """Equivalent to centered torch.istft with N=1024, hop=256, no length."""
    n = len(coefficients)
    if n < 2:
        return np.empty(0, np.float32)
    if coefficients.shape != (n, 2 * BINS) or not np.isfinite(coefficients).all():
        raise ValueError("invalid Vocos spectrum")
    amp, phase = np.split(coefficients, 2, axis=1)
    spectrum = np.empty(phase.shape, dtype=np.complex64)
    np.cos(phase, out=spectrum.real)
    np.sin(phase, out=spectrum.imag)
    amplitude = np.exp(np.minimum(amp, np.float32(5.0)))
    spectrum *= np.minimum(amplitude, np.float32(100))
    waves = np.fft.irfft(spectrum, n=FFT, axis=-1).astype(np.float32, copy=False)
    waves *= window
    # Each row is four hops wide. Sum contributions in chronological order.
    out = np.zeros((n + 3, HOP), dtype=np.float32)
    energy = np.zeros_like(out)
    squares = np.square(window)
    for j in (3, 2, 1, 0):
        sl = slice(j * HOP, (j + 1) * HOP)
        out[j : j + n] += waves[:, sl]
        energy[j : j + n] += squares[sl]
    # Centered inverse STFT trims 512 samples from either edge.
    return (out[2:-2] / energy[2:-2]).reshape(-1)


class Vocoder:
    """One forward pass or bounded blocks, from a complete log-mel array."""

    sample_rate = 24000

    def __init__(self, path=Path("runs/mel/vocos.onnx"), threads=1):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = _positive(threads)
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.model = ort.InferenceSession(
            str(path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        meta = self.model.get_modelmeta().custom_metadata_map
        if meta.get("shiro.vocos") != FORMAT or meta.get("radius") != str(RADIUS):
            raise ValueError("unsupported Vocos checkpoint")
        self.window = self.model.run(
            ["window"], {"mel": np.zeros((2, CHANNELS), np.float32)}
        )[0]
        if (
            self.window.shape != (FFT,)
            or not np.isfinite(self.window).all()
            or self.window[HOP : 3 * HOP].min() < 0.49
        ):
            raise ValueError("bad Vocos window")

    def _block(self, mel):
        coeff = self.model.run(["polar"], {"mel": mel})[0]
        if coeff.shape != (len(mel), 2 * BINS):
            raise ValueError("unexpected Vocos output shape")
        return _istft(coeff, self.window)

    def render(self, mel):
        """Return max(0, frames-1)*256 samples, with no clipping or padding."""
        mel = _validate(mel)
        if len(mel) < 2:
            return np.empty(0, np.float32)
        return self._block(mel)

    def stream(self, mel, cancel=None, *, first=FIRST, batch=BATCH):
        """Yield disjoint, flat PCM arrays. Check cancellation around each run."""
        if cancel is not None and cancel():
            return
        mel = _validate(mel)
        size, batch = _positive(first), _positive(batch)
        count = len(mel) - 1
        start = 0
        right = 0
        while start < count:
            if cancel is not None and cancel():
                return
            end = min(count, start + size)
            # Hop j receives contributions from spectral frames j-1 through
            # j+2. Retain all their convolution context, even at a seam.
            # Once we reach the true right edge the same inference already
            # covers any short remainder. Do not recompute those samples.
            if right != len(mel):
                left = max(0, start - 1 - RADIUS)
                right = min(len(mel), end + 2 + RADIUS)
                wave = self._block(mel[left:right])
                if cancel is not None and cancel():
                    return
            lo, hi = (start - left) * HOP, (end - left) * HOP
            yield wave[lo:hi].copy()
            start, size = end, batch
