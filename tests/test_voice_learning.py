"""Offline tests for the pitch target, waveform gradient, and chunk planner."""

from pathlib import Path

import numpy as np
import pytest
import torch

from shira.intonation import basis, hints
from shira.mel_sampler import acoustic_blocks
from shira.wave_objective import periodicity, probes, vocoder, waveform


def test_peak():
    sr = 24000
    t = torch.arange(sr // 3, dtype=torch.float32) / sr
    win = torch.hann_window(1024)
    hz = torch.tensor([158.0, 244.0, 309.0, 365.0])
    x = (2 * torch.pi * hz[:, None] * t[None]).sin()
    lags, peak, _ = periodicity(x, win)
    estimate = sr / (48 + lags.argmax(-1).float())
    assert (peak > 0.80).all()
    assert (estimate.median(-1).values - hz).abs().max() < 4.0


def test_pitch_hint_tracks_tones():
    hz = torch.tensor([178.0, 218.0, 258.0, 296.0, 347.0, 380.0])
    mel = 700 * (torch.exp(torch.arange(1, 101) * np.log(1 + 12000 / 700) / 101) - 1)
    harmonic = torch.round(mel[None] / hz[:, None]).clamp_min(1)
    dist = (mel[None] - harmonic * hz[:, None]) / (23.0 + mel * 0.01)
    logmel = 2 - (0.5 * dist.square()).clamp(max=7)
    features = ((logmel + 2) / 2)[:, None].expand(-1, 10, -1).reshape(len(hz), 5, 200)
    result = hints(features, torch.ones(len(hz), 10, 1), basis("cpu"))
    assert (result[:, 2, 1] > 0.9).all()
    assert ((result[:, 2, 0] / 4).exp() * 245 - hz).abs().max() < 12


def test_buffer_sizes():
    assert acoustic_blocks(True) == (24, 64)
    assert acoustic_blocks(True, 0.15) == (40, 56)
    assert acoustic_blocks(True, 0.20) == acoustic_blocks(False) == (64, 64)
    assert acoustic_blocks(True, slow_graph=True) == (40, 56)


def test_wave():
    root = Path("data/raw/f5")
    if not (root / "vocos.pt").is_file():
        pytest.skip("need the pinned Vocos training asset")
    voc = vocoder(root, "cpu")
    g = torch.Generator().manual_seed(73)
    x = torch.randn(2, 37, 100, generator=g) * 0.5
    z = x.requires_grad_(True)
    r = waveform(voc, z)
    exact = voc.render_batch(x * 2 - 2)
    torch.testing.assert_close(r, exact[:, 256:-256], rtol=0.0002, atol=0.00002)
    desc, loss = probes(voc, z)
    assert desc.shape[0] == 2 and desc.shape[2] == 323
    (desc.square().mean() + loss[:3].sum()).backward()
    assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0
