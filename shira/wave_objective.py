"""Differentiable, phase-independent voice probes through the shipped decoder.

No discriminator, STFT or reference waveform is required for inference.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .russian_flow import WEIGHTS, Voc


def vocoder(path: Path, device):
    with (path / "vocos.pt").open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHTS["vocos.pt"][1]:
            raise ValueError("wrong vocoder")
    v = Voc(path)
    v.t = {k: t.to(device) for k, t in v.t.items()}
    return v


def waveform(voc, x):
    # An equal overlap-add implementation avoids the implicit device sync in
    # torch.istft's NOLA check. Exclude both ends from waveform supervision.
    x = voc.norm("backbone.norm", voc.conv("backbone.embed", x * 2.0 - 2.0))
    for i in range(8):
        p = f"backbone.convnext.{i}."
        y = voc.norm(p + "norm", voc.conv(p + "dwconv", x))
        x = x + voc.t[p + "gamma"] * voc.linear(
            p + "pwconv2", F.gelu(voc.linear(p + "pwconv1", y))
        )
    x = voc.norm("backbone.final_layer_norm", x)
    amp, angle = voc.linear("head.out", x).float().chunk(2, -1)
    spectrum = torch.polar(amp.clamp(max=4.60517).exp(), angle)
    win = voc.t["head.istft.window"]
    buf = torch.fft.irfft(spectrum, n=1024) * win
    n = buf.shape[1]
    # Squared Hann sum is 3/2 with 75 percent overlap.
    mixed = sum(buf[:, 3 - i : n - i, i * 256 : i * 256 + 256] for i in range(4))
    return mixed.flatten(1) / 1.5


def periodicity(x, win):
    """Windowed normalized linear autocorrelation from 135 to 500 Hz."""
    frames = x.unfold(-1, 1024, 256)
    frames = (frames - frames.mean(-1, keepdim=True)) * win
    z = torch.fft.rfft(frames, n=2048)
    energy = z.real.square() + z.imag.square()
    r = torch.fft.irfft(energy, n=2048)
    lags = r[..., 48:178] / r[..., 0:1].clamp_min(0.025)
    # A smooth peak for backpropagation. Voicing weights always come from
    # real audio, so that adding silence cannot improve the evaluated mask.
    score = (lags * (lags * 36).softmax(-1)).sum(-1)
    return lags, score, r[..., 0]


def harmonic_map(x, win):
    # Relative to the local spectral envelope. Use the same temporal spacing
    # for independent phase trajectories. Avoid a reward for matching phase.
    z = torch.fft.rfft(x.unfold(-1, 1024, 256) * win, n=1024)
    u = (z[..., :192].abs().clamp_min(0.006)).log()
    y = F.avg_pool1d(u, 11, 1, 5, count_include_pad=False)
    return u - y, u


class WaveJudge(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(
            [
                nn.Conv1d(130 + 192 + 1, 144, 3, padding=1),
                nn.Conv1d(144, 160, 5, padding=2, stride=2),
                nn.Conv1d(160, 192, 5, padding=2, stride=2),
                nn.Conv1d(192, 192, 3, padding=1),
                nn.Conv1d(192, 1, 3, padding=1),
            ]
        )

    def forward(self, x):
        x = x.transpose(1, 2)
        result = []
        for layer in self.layers[:-1]:
            x = F.leaky_relu(layer(x), 0.15)
            result.append(x)
        return self.layers[-1](x).float(), result


def probes(voc, pair):
    win = voc.t["head.istft.window"]
    wave = waveform(voc, pair)
    lags, h, e = periodicity(wave, win)
    rel, mag = harmonic_map(wave, win)
    features = torch.cat((lags * 3, rel, (e + 0.03).log().unsqueeze(-1) * 0.28), dim=-1)
    a, b = h.chunk(2)
    voiced = ((a - 0.43) * 4.0).clamp(0, 1) * ((e.chunk(2)[0] - 0.1) * 2).clamp(0, 1)
    weight = voiced.sum().clamp_min(1)
    # One-sided, capped at the clean target. A neutral target should not
    # cause aperiodic consonants to be turned into vowels.
    weak = ((a - b - 0.015).relu() * voiced).sum() / weight
    ar, br = rel.chunk(2)
    contrast = (ar.std(-1) - br.std(-1)).abs().mul(voiced).sum() / weight
    ma, mb = mag.chunk(2)
    envelope = (ma.mean(-1) - mb.mean(-1)).abs().mean()
    mean = (b * voiced).sum() / weight
    return features, torch.stack([weak, contrast, envelope, mean])


def range_loss(voc, pair):
    """Relative formant and sibilance levels with extra weight on high notes.

    Decode before evaluating band energies. A voiced target sets the weighting,
    so blowing air or reducing level cannot select an easier frame.
    """
    wave = waveform(voc, pair)
    win = voc.t["head.istft.window"]
    frames = wave.unfold(-1, 1024, 256)
    z = torch.fft.rfft(frames * win, n=1024)
    power = z.real.square() + z.imag.square()

    def band(start, end):
        return (power[..., start:end].sum(-1) + 0.01).log()

    body = band(4, 85)
    mids = band(85, 171) - body
    air = band(341, 494) - body
    consonant = band(171, 341) - body
    lags, h, e = periodicity(wave, win)
    a, b = h.chunk(2)
    pitch = 24000 / (lags.detach().chunk(2)[0].argmax(-1).float() + 48)
    upper = torch.sigmoid((pitch - 285) * 0.07)
    voiced = ((a - 0.50) * 4).clamp(0, 1) * ((e.chunk(2)[0] - 0.15) * 2).clamp(0, 1)
    loud = (e.chunk(2)[0] * 3).clamp(0, 1)

    def masked(x, m):
        return (x * m).sum() / m.sum().clamp_min(1)

    def diff(v):
        target, generated = v.chunk(2)
        return generated - target

    def delta(x, gate):
        return masked(
            F.smooth_l1_loss(x, torch.zeros_like(x), beta=1.0, reduction="none"), gate
        )

    mids = delta(diff(mids), voiced)
    air = delta(diff(air).relu(), voiced)
    es = delta(diff(consonant), loud * (1 - 0.7 * voiced))
    low = masked((a - b - 0.002).relu(), voiced * (0.33 + upper))
    return torch.stack((mids, air, es, low))
