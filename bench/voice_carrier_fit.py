"""Train a per-band correction through a frozen Shiro cl15 vocoder.

The score uses a teacher trajectory with known relative pitch, and compares
soft periodicity excess, contour tracking and the phonetic reader distribution
to the same fragment before retuning. No take or waveform is exported.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as tf
from torch import nn

from bench.voice_actor_fit import PROFILE_SHA, READER_SHA, READOUT_SHA, direct_pairs
from bench.voice_adapter_fit import reader
from bench.voice_carrier import VERSION, Carrier, warp
from bench.voice_clock import ROOT, digest
from bench.voice_links import save
from bench.voice_prosody_fit import (
    VOCOS_SHA,
    VOICE,
    avg,
    box,
    gate,
    level,
    listen,
    robust,
    spectral,
)
from shira.mel_cadence import confidence
from shira.mel_dialogue import CENTRES
from shira.mel_emphasis import SOURCE
from shira.optim import ShiraStep
from shira.russian_flow import Voc

SEED = 172630
FREQ = torch.tensor(CENTRES.astype("f"))


def dataset(records):
    rows = {"train": [], "dev": []}
    for z in records:
        tag = str(z["g"])
        if tag not in rows:
            continue
        m = z["w"].astype("f")
        q = z["q"].astype("f")
        n = len(m) // 2
        if n < 55:
            continue
        rows[tag].append((m[: n * 2], q[:n]))
    if len(rows["train"]) != 105 or len(rows["dev"]) != 23:
        raise ValueError("unexpected paired clock counts")
    return rows


def batch(rows, rng, width=84):
    """Independent bounded relative movements, gated by the original voicedness."""
    size = min(width, min(len(x[1]) for x in rows))
    values = []
    for raw, q in rows:
        i = int(rng.integers(0, len(q) - size + 1))
        m = raw[i * 2 : i * 2 + size * 2]
        q = q[i : i + size]
        g = confidence(q)
        x = np.arange(size * 2, dtype="f")
        phase = rng.normal(0.0, 4)
        second = rng.normal(0.0, 4)
        w = rng.uniform(0.023, 0.088)
        r = rng.uniform(0.11, 0.21)
        delta = (
            rng.uniform(-1.35, 1.35)
            + rng.uniform(0.5, 1.96) * np.cos(x * w + phase)
            + rng.uniform(0.16, 0.65) * np.cos(x * r + second)
        )
        delta = np.clip(delta, -2.55, 2.55)
        wt = np.repeat(np.clip((g - 0.11) * 1.52, 0.0, 1.0), 2)
        soft = np.convolve(
            np.pad(wt, (3, 3), "edge"),
            np.array([1, 2, 3, 4, 3, 2, 1], "f") / 16.0,
            "valid",
        )
        delta *= 0.61 * wt + 0.39 * soft
        delta = delta.astype("f")
        target = warp(m, delta, align_null=False)
        values.append([m, q, target, delta[:, None]])
    return [torch.tensor(np.stack(xs)) for xs in zip(*values)]


def across(x, width=5):
    z = x.reshape(-1, 1, x.shape[-1])
    v = torch.arange(-width, width + 1, dtype=x.dtype)
    k = torch.exp(-0.5 * torch.square(v / (width * 0.48)))
    return tf.conv1d(
        tf.pad(z, (width, width), "replicate"), (k / k.sum())[None, None]
    ).view_as(x)


def roll(x, d, axis=-1):
    indices = (torch.arange(x.shape[axis]) - d).clip(min=0, max=x.shape[axis] - 1)
    return x.index_select(axis, indices)


def features(m, q, z, delta):
    raw = z - m
    old = across(m)
    new = across(z)
    p = q.repeat_interleave(2, 1)
    freq0 = FREQ[None, None].expand_as(m)
    power = level(m)
    body = ((m - power) * 0.33 + 0.84).clip(-1.8, 1.8)
    harm = freq0 / (245.0 * (0.25 * p[..., 0:1]).exp())
    block = torch.cos(6.283185 * harm) * torch.exp(-0.19 * harm)
    goal = torch.cos(6.283185 * harm * torch.exp(-0.057762265 * delta)) * torch.exp(
        -0.19 * harm
    )
    amount = delta.expand_as(m)
    odd = (p[..., 0:1]).expand_as(m)
    # All sensory inputs fit in one frame; no extra lookahead at deployment.
    feat = [
        raw * 0.52,
        (m - old) * 0.5,
        (z - new) * 0.5,
        body,
        (freq0 / 1800.0 - 0.7).clip(max=1.6),
        amount * 0.56,
        amount.abs() * 0.5,
        odd * 0.7,
        block,
        goal,
    ]
    for x in (m, z):
        left = roll(x, 1) - x
        right = roll(x, -1) - x
        feat.extend([0.31 * left, 0.31 * right, 0.19 * (left + right)])
    return torch.stack(feat, -1).clip(-2.2, 2.2)


class Repair(nn.Module):
    """Per-band, per-frame correction with exactly zero bias at initialization."""

    def __init__(self, hidden=16):
        super().__init__()
        self.A = nn.Linear(16, hidden)
        self.B = nn.Linear(hidden, 1)
        self.B.weight.data.zero_()
        self.B.bias.data.zero_()

    def forward(self, m, q, z, delta, amount=1.0):
        feat = features(m, q, z, delta)
        correction = self.B(torch.tanh(self.A(feat)))[..., 0]
        mask = (delta.abs() * 1.47).clip(max=1.0) * (
            1.0 - ((FREQ[None, None] - 3600.0) / 2150.0).clip(0.0, 1.0)
        )
        result = z + mask * (0.84 * torch.tanh(correction)) * amount
        result = result - (level(result) - level(z)).clamp(-0.65, 0.65)
        return result


def voiced(wave):
    f = wave.unfold(1, 1024, 512)
    s = torch.fft.rfft(f, n=2048)
    c = torch.fft.irfft(s.abs().square(), n=2048)[:, :, 47:209]
    v = tf.pad(f.square().cumsum(-1), (1, 0))
    d = v[:, :, -1:] - v[:, :, 47:209] + v[:, :, 816:978].flip(-1)
    return 2 * c / (d.abs() + 1e-3)


LAGS = torch.arange(47.0, 209.0)


def peak(rho, guide, tau=21.0):
    ratio = LAGS / guide - 1.0
    prob = (rho * tau - 0.5 * (ratio / 0.112).square()).softmax(-1)
    lag = (prob * LAGS).sum(-1, True)
    confidence = (rho * prob.detach()).sum(-1, True)
    return lag, confidence


def waveform(base, z, q, delta):
    """Track the original soft period multiplied by exp(-log(2) * delta / 12)."""
    reference = voiced(base)
    sung = voiced(z)
    at = q[:, 1 : 1 + reference.shape[1]]
    prior = 97.95918 * (-0.25 * at[:, :, :1]).clamp(-0.75, 0.77).exp()
    lag, anchor = peak(reference, prior, 26.0)
    target = lag * torch.exp(
        -0.057762265 * delta[:, 2 : 2 + 2 * reference.shape[1] : 2]
    )
    loc, quality = peak(sung, target, 19.0)
    w = gate(at) * torch.sigmoid(19 * (anchor - 0.76))
    w[:, :3] = 0.0
    w[:, -3:] = 0.0
    # Robust latent F0, periodicity and short changes in pitch error.
    error = 17.31234 * (loc / target).log()
    hit = 17.31234 * (loc / lag).log()
    drift = 17.31234 * (target / lag).log()
    hnr = tf.relu(anchor - quality)
    a = robust(error, w, 0.23)
    b = avg((1.0 - quality) * 0.52 + hnr + 0.95 * hnr.square(), w)
    c = avg((tf.relu(0.83 - quality)).square(), w)
    p = robust(error[:, 1:] - error[:, :-1], w[:, 1:] * w[:, :-1], 0.34)
    far = robust(error[:, 4:] - error[:, :-4], w[:, 4:] * w[:, :-4], 0.34)
    # Guide the full NSDF in a pitch-following region.
    distance = LAGS - target
    kernel = (-0.5 * (distance / 2.6).square()).softmax(-1)
    achieved = (kernel * sung).sum(-1, True)
    corr = avg(1.0 - achieved, w)
    beta = avg(hit * drift, w) / (avg(drift.square(), w) + 0.001)
    data = {
        "err": avg(error.abs(), w),
        "gain": beta,
        "quality": avg(quality, w),
        "original": avg(anchor, w),
        "weak": c,
        "lag": p,
    }
    return 0.42 * a + 1.48 * b + 0.86 * c + 0.15 * p + 0.07 * far + 0.67 * corr, data


def loss(batch, net, voc, ear, amount=1.0):
    m, q, z, delta = batch
    result = net(m, q, z, delta, amount)
    with torch.no_grad():
        base = voc.render_batch(m)
        raw = spectral(m)
        t = listen(ear, m, torch.ones_like(q[:, :, :1]))
        target = (t / 0.91).softmax(-1)
    sung = voc.render_batch(result)
    voice, metrics = waveform(base, sung, q, delta)
    a = spectral(result)
    w = 0.12 + 0.88 * gate(q)
    w0 = w.repeat_interleave(2, 1)
    ctc_out = listen(ear, result, torch.ones_like(q[:, :, :1]))
    ce = (
        target * (target.clamp_min(1e-8).log() - (ctc_out / 0.91).log_softmax(-1))
    ).sum(-1)
    ctc = avg(ce, w)
    relative = a - raw
    smooth = robust(box(relative, 2), w0, 0.49)
    lo = robust(a[..., 4:] - raw[..., 4:], w0, 0.39)
    energy = robust(level(result) - level(m), w0, 0.28)
    change = robust(result - z, w0, 0.36)
    centre = robust(relative.mean(1, keepdim=True), w0[:, :1], 0.19)
    total = (
        voice
        + 0.63 * ctc
        + 0.36 * smooth
        + 0.26 * lo
        + 0.44 * energy
        + 0.22 * change
        + 0.12 * centre
    )
    metrics.update(total=total, ctc=ctc, smooth=smooth, lo=lo, change=change)
    if not torch.isfinite(total):
        raise ValueError("nonfinite")
    return total, {k: float(v.detach()) for k, v in metrics.items()}


def export(net, path):
    weights = {k: v.numpy() for k, v in net.state_dict().items()}
    profile = Carrier(SOURCE, weights)
    np.savez(path, source=profile.source, version=VERSION, **weights)


def train(bank, vocoder, phonetic_reader, work, steps):
    start = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    voc = Voc(vocoder)
    ear = reader(phonetic_reader)
    net = Repair()
    opt = ShiraStep(net.parameters(), lr=0.008, weight_decay=0.013, cap=0.9)

    @torch.no_grad()
    def check(amount):
        val = np.random.default_rng(SEED + 9)
        metrics = []
        for i in range(0, len(bank["dev"]), 4):
            group = bank["dev"][i : i + 4]
            metrics.append(loss(batch(group, val), net, voc, ear, amount)[1])
        return {
            k: round(float(np.mean([m[k] for m in metrics])), 6) for k in metrics[0]
        }

    history = {"base": check(0.0)}
    selected = None
    best = float("inf")
    for step in range(1, steps + 1):
        opt.param_groups[0]["lr"] = (
            0.010
            * min(1.0, step / 11.0)
            * (0.21 + 0.79 * math.cos(0.5 * math.pi * step / 320.0) ** 2)
        )
        rows = [
            bank["train"][i] for i in rng.choice(len(bank["train"]), 3, replace=False)
        ]
        total, _ = loss(batch(rows, rng), net, voc, ear)
        opt.zero_grad(set_to_none=True)
        total.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.67)
        opt.step()
        if step in (1, 12, 32, 64, 100, 144, 216, 320, steps):
            values = check(1.0)
            history[str(step)] = values
            print(
                "carrier",
                step,
                round(perf_counter() - start, 1),
                values["total"],
                flush=True,
            )
            if values["total"] < best:
                best = values["total"]
                selected = step
                export(net, work / "voice_carrier.npz")
    return selected, history


def report(selected, history, model):
    if (
        selected is None
        or str(selected) not in history
        or Carrier.load(model, SOURCE) is None
    ):
        raise ValueError("missing or incompatible carrier model")
    return {
        "version": VERSION,
        "source": SOURCE,
        "reader": READER_SHA,
        "vocoder": VOCOS_SHA,
        "weights": digest(model),
        "parameters": 289,
        "clock": {"train": 105, "dev": 23},
        "schedule": 320,
        "seed": SEED,
        "selected": selected,
        "history": history,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--takes", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--vocoder", type=Path, default=Path("data/raw/f5"))
    p.add_argument("--reader", type=Path, required=True)
    p.add_argument("--steps", type=int, default=320)
    args = p.parse_args()
    if not 1 <= args.steps <= 320:
        p.error("invalid update count")
    if (
        digest(VOICE) != SOURCE
        or digest(args.vocoder / "vocos.pt") != VOCOS_SHA
        or digest(args.reader) != READER_SHA
    ):
        raise ValueError("changed renderer or phonetic reader")
    for folder in (args.base, Path("models")):
        if (
            digest(folder / "voice_profile.npz") != PROFILE_SHA
            or digest(folder / "voice_dialogue.npz") != READOUT_SHA
        ):
            raise ValueError("changed timing or pitch model")
    torch.set_num_threads(1)
    bank = dataset(direct_pairs(args.source, args.takes, args.base))
    args.work.mkdir(parents=True, exist_ok=True)
    step, history = train(bank, args.vocoder, args.reader, args.work, args.steps)
    save(
        args.work / "training.json",
        report(step, history, args.work / "voice_carrier.npz"),
    )


if __name__ == "__main__":
    main()
