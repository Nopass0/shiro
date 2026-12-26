"""Band-limited noise-floor and envelope matching on synthesized speech.

All weights are derived from the paired teaching segment. The model cannot
remove penalties by merely suppressing voicing or inserting a long pause.
"""

import torch
import torch.nn.functional as F


def colour(voc, pair):
    from .wave_objective import periodicity, waveform

    wave = waveform(voc, pair)
    win = voc.t["head.istft.window"]
    _, h, e = periodicity(wave, win)
    real, generated = h.chunk(2)
    frames = wave.unfold(-1, 1024, 256)
    power = torch.fft.rfft(frames * win, n=1024).abs().square()
    w = (real.detach() - 0.41).mul(4).clamp(0, 1) * ((e.chunk(2)[0] - 0.15) * 2).clamp(
        0, 1
    )
    voiced = F.avg_pool1d(w[:, None, :], 5, 1, 2)[:, 0, :].detach()
    norm = voiced.sum().clamp_min(1.0)
    # Relative energy of valleys between harmonics. A rolling energy estimate
    # controls for loudness. Measure separately below and above the sibilants.
    level = power[..., 4:85].sum(-1).clamp_min(0.04)

    def floor(low, high):
        band = power[..., low:high] / level.unsqueeze(-1)
        return (band + 1e-7).log().mean(-1)

    def excess(v, margin):
        a, b = v.chunk(2)
        gap = (b - a + margin).clamp_min(0)
        return (
            F.smooth_l1_loss(gap, torch.zeros_like(gap), reduction="none") * voiced
        ).sum() / norm

    def smooth(z):
        return F.avg_pool1d(z[:, None, :], 9, 1, 4, count_include_pad=False)[:, 0, :]

    high = excess(smooth(floor(302, 489)), 0.16)
    hiss = excess(smooth(floor(171, 302)), 0.08)
    texture = excess(smooth(floor(54, 171)), 0.03)
    # Detect momentary low-periodicity dropouts, with a small dead zone.
    stable = (real - generated - 0.03).relu()
    dropout = (stable.square() * voiced).sum() / norm
    # Preserve 96-frame-scale energy and syllable transitions including
    # unvoiced consonants, while allowing a different instantaneous phase.
    level = level.log()
    a, b = smooth(level).chunk(2)
    envelope = F.smooth_l1_loss(a, b, beta=1.5)
    a, b = level.chunk(2)
    flutter = (
        ((b - smooth(b)).abs() - (a - smooth(a)).abs() - 0.10).relu() * voiced
    ).sum() / norm
    return torch.stack((high, hiss, texture, dropout, envelope, flutter))
