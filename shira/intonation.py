"""Training-only local pitch, voicing and amplitude targets on 24 kHz mels."""

import math

import torch
import torch.nn.functional as F


def basis(device):
    # HTK 100-band filter bank with 12 kHz upper edge. gaussian harmonic
    # responses account for local compression of a mel band at high frequency.
    f = 700 * (
        torch.exp(torch.arange(1, 53, device=device) * math.log(1 + 12000 / 700) / 101)
        - 1
    )
    spread = (f + 700) * math.log(1 + 12000 / 700) / 101
    grid = torch.exp(torch.linspace(math.log(125), math.log(485), 80, device=device))
    soft = f[:, None] / grid
    unit = soft.round().clamp_min(1)
    err = (unit * grid - f[:, None]) / (16 + spread[:, None] * 0.37)
    comb = (-0.5 * err.square()).exp()
    comb -= comb.mean(0)
    comb /= comb.norm(dim=0).clamp_min(0.001)
    return comb, grid


@torch.no_grad()
def hints(x, mask, table):
    """Mel harmonic-comb estimate. Return four supervised values per 21 ms."""
    b = x.size(0)
    y = x.float().reshape(b, -1, 100) * 2 - 2
    comb, grid = table
    a = y[..., :52]
    peaks = a - F.avg_pool1d(a, 5, 1, 2, count_include_pad=False)
    v = peaks.clamp(-1.8, 2.8) @ comb
    # Reward support in the fundamental, reduce isolated octave errors.
    v = F.avg_pool1d(v.transpose(1, 2), 5, 1, 2, count_include_pad=False).transpose(
        1, 2
    )
    low = a[..., 4:17].max(-1).values
    energy = y.max(-1).values
    sharp = v.amax(-1)
    p = (v * 3.6).softmax(-1)
    pitch = (p @ (grid / 245).log()) * 4.0
    voiced = torch.sigmoid((low + 0.28) * 3) * torch.sigmoid((sharp - 1.25) * 3.0)
    q = torch.stack(
        [pitch * voiced, voiced * 2 - 1, (energy - 1.45) * 0.64, (sharp - 2.0) * 0.45],
        dim=-1,
    )
    q = q.clamp(-2.8, 2.8) * mask
    return q.reshape(b, -1, 2, 4).mean(2)
