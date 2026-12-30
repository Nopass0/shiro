"""Fit a small prosody adapter against the original single-actor Russian takes.

Offline only. Uses the private direct archive already consumed by the cl15
trainer. A first pass matches register, span and spectral balance, followed by
differentiation through the frozen 4-step mel flow and the full Vocos decoder.
The recipe exports only a stateless NumPy profile and aggregate losses.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as tf
from torch import nn

from bench.voice_adapter_fit import reader
from bench.voice_clock import ROOT, digest
from bench.voice_dialogue import render
from bench.voice_flow_probe import SEED as WAVE_SEED
from bench.voice_flow_probe import data, paired, voice
from bench.voice_harmonics import MelBank
from bench.voice_links import save
from bench.voice_prosody import DIMS, HIDDEN, PAINT, VERSION, design
from bench.voice_reader_fit import acoustic
from shira.intonation import basis, hints
from shira.mel_emphasis import SOURCE
from shira.mel_model import load
from shira.optim import ShiraStep
from shira.russian_flow import Voc

SEED = 771629
C = 12 / (4 * np.log(2))
LOG = np.log(10) / 20
BANDS = len(PAINT)
BANK = torch.tensor(PAINT.T / MelBank().width.astype("f")[:, None])
VOICE = Path("models/shiro-cl15.safetensors")
VOCOS_SHA = "97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a"


def spectral(x):
    # Integrate the 100 power channels into broad, overlapping frequency regions.
    return ((x * 2).clamp(-28, 14).exp() @ BANK + 1e-10).log() * 0.5


def example(style, text, spans, h, cond, prior, q, real, w):
    # Storage round trip is part of the training recipe. Never train on expanded
    # copies of the checkpoints or persist actor waveforms.
    def half(a):
        return a.astype("f2").astype("f")

    def pairs(a):
        a = half(a)
        return np.vstack((a, a[-1])) if len(a) % 2 else a

    q = half(q)
    x = design(style, text.replace("+", ""), h, spans, q)
    real = pairs(real)
    render_pairs = pairs(w)
    target = hints(
        torch.from_numpy((real + 2) * 0.5)[None],
        torch.ones(1, len(real), 1),
        basis("cpu"),
    )[0]
    n = len(q)
    row = {
        "x": x,
        "c": half(cond[0]),
        "p": half(prior[0]),
        "q": q,
        "r": real.reshape(n, 200),
        "w": render_pairs.reshape(n, 200),
        "t": target,
        "b": spectral(torch.from_numpy(real)).reshape(n, BANDS * 2),
        "m": np.ones((n, 1), "f"),
    }
    return {k: torch.as_tensor(a, dtype=torch.float32) for k, a in row.items()}


def pairs_from_source(root, folder, base):
    v = voice(base)
    rows = {"train": [], "dev": []}
    for j, split, s, t, ids, h, d, real, _ in data(root, folder):
        if split not in rows:
            continue
        c, p = paired(v, s, t, ids, h, d)
        w = render(v.synth, c, p, WAVE_SEED + j, int(d.sum()))
        rows[split].append(example(s, t, d, h, c, p, v.dialogue.estimate(c), real, w))
    if len(rows["train"]) != 105 or len(rows["dev"]) != 23:
        raise ValueError("unexpected direct partition")
    return rows["train"], rows["dev"]


def box(a, k):
    return tf.avg_pool1d(
        a.transpose(1, 2), 2 * k + 1, 1, k, count_include_pad=False
    ).transpose(1, 2)


def slope(a, k):
    return a[:, k:] - a[:, :-k]


def matrix(data, idx, rng=None, limit=None):
    keys = data[0].keys()
    seq = []
    for i in idx:
        r = data[i]
        n0 = len(r["m"])
        off = int(rng.integers(0, n0 - limit + 1)) if limit and n0 > limit else 0
        seq.append({k: v[off : off + limit] if limit else v for k, v in r.items()})
    size = limit or max(len(r["m"]) for r in seq)
    return {
        k: torch.stack([tf.pad(r[k], (0, 0, 0, size - len(r[k]))) for r in seq])
        for k in keys
    }


def gate(x):
    return ((x[..., 1:2] + 0.15) / 0.95).clamp(0, 1) * (
        (x[..., 2:3] + 0.45) / 0.80
    ).clamp(0, 1)


def avg(x, w):
    return (x * w).sum() / (x.shape[-1] * w.sum()).clamp_min(0.01)


def robust(x, w, beta=0.24):
    return avg(
        tf.smooth_l1_loss(x, torch.zeros_like(x), reduction="none", beta=beta), w
    )


def norm(x, w):
    mu = (x * w).sum(1, keepdim=True) / w.sum(1, keepdim=True).clamp_min(0.01)
    deviation = x - mu
    std = (
        (deviation.square() * w).sum(1, keepdim=True)
        / w.sum(1, keepdim=True).clamp_min(0.01)
        + 0.01
    ).sqrt()
    return mu, std


def expand(y):
    u = y[:, :, :1]
    h = torch.cat([u * a for a in (1.0, 2.0, 4.0, 8.0)], 2)
    arr = torch.cat([u, h.sin(), h.cos()], -1)
    factors = torch.cat([y.new_ones(y.shape[:2] + (1,)), y[:, :, 1:]], 2)
    return (arr[..., None] * factors[:, :, None, :]).flatten(2)


def shifts(q, sh, response):
    target = torch.cat([q[:, :, :1] + sh, q[:, :, 1:]], dim=2)
    return ((expand(target) - expand(q)) @ response).clamp(-1.3, 1.3)


def flow(net, c, p, mask, steps, seed=None):
    if steps == 0:
        return p
    z = torch.randn(p.shape, generator=seed) * 0.58
    ts = torch.linspace(0, 1, steps + 1).pow(0.82)
    for a, b in itertools.pairwise(ts):
        z = z + (b - a) * net.predict(c, z, a.reshape(1, 1, 1), mask)
    return p + 0.5 * z


class Transfer(nn.Module):
    def __init__(self):
        super().__init__()
        self.map = nn.Linear(DIMS, HIDDEN)
        self.left = nn.Linear(HIDDEN, HIDDEN)
        self.right = nn.Linear(HIDDEN, HIDDEN)
        self.head = nn.Linear(HIDDEN, BANDS + 2)
        nn.init.zeros_(self.head.bias)
        nn.init.normal_(self.head.weight, std=0.003)
        with np.load("models/voice_dialogue.npz") as z:
            self.response = torch.tensor(z["response"])
        self.paint = torch.tensor(PAINT)

    def forward(self, B, factor=1.0):
        x, q, c, p, m = (B[k] for k in ("x", "q", "c", "p", "m"))
        h = torch.tanh(self.map(x)) * m
        a = box(h, 2)
        b = box(h, 9)
        y = torch.tanh(h + self.left(a) + self.right(b)) * m
        s = self.head(y)
        phase = box(s[..., :1], 4)
        w = gate(q) * m
        pitch = 0.58 * phase.tanh() * w * factor
        level = (
            0.20
            * torch.tanh(box(s[..., 1:2], 2))
            * m
            * ((q[..., 2:3] + 1.25) / 1.35).clamp(0, 1)
            * factor
        )
        bands = box(s[..., 2:], 1)
        bands = bands - bands.mean(-1, keepdim=True) * 0.80
        bands = (
            (0.44 * bands.tanh())
            * m
            * ((q[..., 2:3] + 1.4) / 1.48).clamp(0, 1)
            * factor
        )
        drift = shifts(q, pitch, self.response)
        curve = drift[..., :256]
        lower = drift[..., 256:].reshape(-1, 1, 100)
        avg = tf.avg_pool1d(tf.pad(lower, (4, 4), mode="replicate"), 9, 1)
        lower = (0.94 * lower - 0.16 * avg).reshape_as(p)
        delta = ((bands @ self.paint + level) * 0.5).repeat(1, 1, 2)
        return c + curve * 0.94, p + lower + delta, pitch, level, bands


def direct(B, new):
    _c, _p, pitch, level, bands = new
    q = B["q"]
    y = B["t"]
    m = B["m"]
    g = gate(q) * m
    w = g * gate(y)
    truth = y[:, :, :1]
    pred = q[:, :, :1] + pitch
    mu, std = norm(pred, w)
    ym, ys = norm(truth, w)
    moment = robust(mu - ym, torch.ones_like(mu), 0.15) + 0.77 * robust(
        std - ys, torch.ones_like(std), 0.12
    )
    residual = robust(pred - truth, w, 0.40)
    jump = avg(slope(pitch, 1).square(), w[:, 1:] * w[:, :-1])
    reg = (
        0.135 * avg(pitch.square(), g)
        + 0.145 * avg(bands.square(), m)
        + 0.36 * avg(level.square(), m)
    )
    enh = B["w"].view(*m.shape[:2], 2, 100)
    diff = (bands @ torch.tensor(PAINT) + level)[..., None, :]
    a = spectral(enh + diff).flatten(2)
    b = B["b"]
    vb = (0.23 + 0.77 * ((q[..., 2:3] + 1.30) / 1.8).clamp(0, 1)) * m
    tilt = robust(box(a, 2) - box(b, 2), vb, 0.58) + 0.40 * robust(a - b, vb, 0.53)
    change = avg(slope(level, 1).square(), m[:, 1:]) + avg(
        slope(bands, 1).square(), m[:, 1:]
    )
    total = (
        0.60 * moment
        + 0.37 * residual
        + 1.50 * jump
        + reg
        + 1.36 * tilt
        + 0.27 * change
    )
    scores = {
        "loss": total,
        "moment": moment,
        "pitch": residual,
        "tilt": tilt,
        "reg": reg,
        "step": jump,
        "mean": avg(pitch, g) * C,
        "bass": avg(bands[:, :, :3], g) / LOG,
        "treble": avg(bands[:, :, -4:], g) / LOG,
        "db": avg(level, g) / LOG,
    }
    return total, scores


def getscore(rows, net, factor=1):
    with torch.no_grad():
        out = []
        for i in range(0, len(rows), 4):
            b = matrix(rows, range(i, min(i + 4, len(rows))))
            _, stat = direct(b, net(b, factor))
            out.append(stat)
        return {k: round(np.mean([float(a[k]) for a in out]), 5).item() for k in out[0]}


def prefit(train, dev, iterations):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = Transfer()
    opt = ShiraStep(net.parameters(), lr=0.002, cap=0.70, weight_decay=0.002)
    result = {"base": getscore(dev, net, 0)}
    for step in range(1, iterations + 1):
        batch = matrix(train, rng.choice(len(train), 5, replace=False))
        loss, _ = direct(batch, net(batch))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 0.5)
        opt.step()
        if step in (5, 15, 30, 60, 100, 150, iterations):
            result[str(step)] = getscore(dev, net)
            print("prefit", step, result[str(step)]["loss"], flush=True)
    return net, result


def autocorr(wave, proxy):
    # 1024 samples at 24k centered on each interior pair, full NSDF
    f = wave.unfold(1, 1024, 512)
    m = (proxy[:, 1 : 1 + f.shape[1], :1]).detach()
    period = (24000 / 245.0) * torch.exp((-m * 0.25).clamp(-0.7, 0.71))
    idx = torch.arange(47, 209, dtype=torch.float32)
    shift = (idx + 0.0 - period) / period
    curve = torch.exp(-0.5 * (shift / 0.115).square())
    spec = torch.fft.rfft(f, n=2048)
    corr = torch.fft.irfft(spec.abs().square(), n=2048)[:, :, 47:209]
    square = tf.pad(f.square().cumsum(-1), (1, 0))
    d = square[:, :, -1:] - square[:, :, 47:209] + square[:, :, 816:978].flip(-1)
    nsdf = 2 * corr / (d.abs() + 1e-3)
    prob = (nsdf * 22 + torch.log(curve.clamp_min(0.00001))).softmax(-1)
    weight = gate(proxy)[:, 1 : 1 + f.shape[1]]
    conf = (prob.detach() * nsdf).sum(-1, keepdim=True)
    return conf, weight


def shift_stats(wave, proxy, m):
    conf, weight = autocorr(wave, proxy)
    weight = weight * m[:, 1 : 1 + conf.shape[1]]
    lower = tf.relu(0.85 - conf)
    return avg(lower.square() + 0.3 * (1 - conf), weight**2), avg(conf, weight)


def listen(ear, mel, m):
    x = acoustic(mel)
    a, b = ear(x, m[:, :, 0])
    return torch.stack([a, b], -2)


def acoustic_loss(student, anchor, teacher, ear, m):
    with torch.no_grad():
        a = listen(ear, anchor, m)
        b = listen(ear, teacher, m)
    y = listen(ear, student, m)
    # encourage consonant evidence from direct source where consistent
    t0 = a.softmax(-1)
    t1 = b.softmax(-1)
    agreement = (t0 * t1).sum(-1, keepdim=True).clamp(0, 1)
    t = t0 + (0.25 * agreement + 0.035) * (t1 - t0)
    kl = (t * (t.clamp_min(1e-7).log() - y.log_softmax(-1))).sum(-1)
    return avg(kl, m)


def level(x):
    return torch.logsumexp(x * 2.0, -1, keepdim=True) * 0.5


def render_step(student, B, cl, vocoder, ear, steps, gen, wave=True, anchor=False):
    new = student(B, 0.0 if anchor else 1.0)
    c, p, pitch, _lev, _bands = new
    q, m = B["q"], B["m"]
    m = m.clone()
    m[:, :7] = 0
    m[:, -7:] = 0
    pair = B["m"]
    mw = m.repeat_interleave(2, dim=1)
    core = gate(q) * m
    basis, score = direct(B, new)
    target = B["r"].reshape(len(q), -1, 100)
    with torch.no_grad():
        pos = gen.get_state()
        reference = (
            flow(cl, B["c"], B["p"], pair, steps, gen).reshape_as(target) * 2 - 2
        )
        gen.set_state(pos)
    raw = flow(cl, c, p, pair, steps, gen)
    result = raw.reshape_as(target) * 2 - 2
    floor = spectral(result)
    orig = spectral(reference)
    tr = B["b"].reshape_as(floor)
    et = level(tr)
    ea = level(orig)
    ep = level(floor)
    weights = (0.20 + 0.80 * ((ea + 0.60) / 1.85).clamp(0.0, 1.0)) * mw
    shape = robust(box(floor - 0.75 * ep, 2) - box(tr - 0.75 * et, 2), weights, 0.46)
    shape += 0.28 * robust(box(floor - orig, 3), weights, 0.26)
    energy = robust(ep - ea, weights, 0.17)
    ctc = acoustic_loss(result, reference, target, ear, m)
    target_state = torch.cat((q[:, :, :1] + pitch, q[:, :, 1:]), -1)
    cost = 0.70 * basis + 0.66 * shape + 0.26 * energy + 0.53 * ctc
    detail = {"energy": energy, "ctc": ctc, "shape": shape}
    if wave:
        wave = vocoder.render_batch(result)
        periodic, purity = shift_stats(wave, target_state.detach(), core)
        cost = cost + 0.56 * periodic
        detail.update(periodic=periodic, purity=purity)
    if not torch.isfinite(cost):
        raise ValueError("bad loss")
    return cost, {
        k: float(v.detach()) for k, v in dict(score, **detail, total=cost).items()
    }


def export_profile(path, net):
    arrays = {k: a.detach().cpu().numpy() for k, a in net.state_dict().items()}
    np.savez(path, version=VERSION, source=SOURCE, **arrays)
    return digest(path)


def refine(
    train,
    dev,
    student,
    vocos,
    ear_path,
    output,
    *,
    iterations=540,
    steps=4,
    batch_size=3,
    crop=96,
):
    """Compare identical initial noise, seeds and crops in paired renders."""
    torch.manual_seed(SEED + 2)
    rng = np.random.default_rng(SEED + 2)
    gen = torch.Generator().manual_seed(SEED + 2)
    opt = ShiraStep(student.parameters(), lr=0.00075, cap=0.55, weight_decay=0.02)
    cl = load(VOICE).eval().requires_grad_(False)
    voc = Voc(vocos)
    ear = reader(ear_path)

    @torch.no_grad()
    def evaluate(anchor=False):
        ev = np.random.default_rng(SEED + 4)
        noise = torch.Generator().manual_seed(SEED + 4)
        metrics = []
        for k in range(0, len(dev), batch_size):
            idx = range(k, min(k + batch_size, len(dev)))
            sample = matrix(dev, idx, ev, crop)
            _, s = render_step(
                student, sample, cl, voc, ear, steps, noise, anchor=anchor
            )
            metrics.append(s)
        return {
            k: round(float(np.mean([a[k] for a in metrics])), 5) for k in metrics[0]
        }

    history = {"base": evaluate(True)}
    lowest = float("inf")
    best = None
    start = perf_counter()
    for step in range(iterations + 1):
        if step:
            idx = rng.choice(len(train), batch_size, replace=False)
            batch = matrix(train, idx, rng, crop)
            cost, _ = render_step(student, batch, cl, voc, ear, steps, gen)
            opt.zero_grad(set_to_none=True)
            cost.backward()
            nn.utils.clip_grad_norm_(student.parameters(), 0.5)
            opt.step()
        if (
            step in (0, 12, 36, 72, 120, 180, 270, 360, 480, iterations)
            or step % 240 == 0
        ):
            scores = evaluate()
            history[str(step)] = scores
            if scores["total"] < lowest:
                best = step
                lowest = scores["total"]
                export_profile(output, student)
            print(
                "refine",
                step,
                round(perf_counter() - start, 2),
                scores["total"],
                flush=True,
            )
    return history, best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT)
    parser.add_argument("--takes", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--vocoder", type=Path, default=Path("data/raw/f5"))
    parser.add_argument("--reader", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--prefit", type=int, default=150)
    parser.add_argument("--refine", type=int, default=540)
    args = parser.parse_args()
    if args.prefit < 1 or args.refine < 0:
        parser.error(
            "use at least one prefit update and a non-negative refinement count"
        )
    if digest(VOICE) != SOURCE or digest(args.vocoder / "vocos.pt") != VOCOS_SHA:
        parser.error("expected the frozen cl15 and Vocos checkpoints")
    args.work.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    train, dev = pairs_from_source(args.source, args.takes, args.base)
    net, initial = prefit(train, dev, args.prefit)
    profile = args.work / "voice_prosody.npz"
    fit_sha = export_profile(args.work / "initial.npz", net)
    result, step = refine(
        train, dev, net, args.vocoder, args.reader, profile, iterations=args.refine
    )
    stats = {
        "version": VERSION,
        "source": SOURCE,
        "vocoder": VOCOS_SHA,
        "reader": digest(args.reader),
        "seed": SEED,
        "training": len(train),
        "development": len(dev),
        "parameters": sum(p.numel() for p in net.parameters()),
        "prefit": initial,
        "prefit_sha256": fit_sha,
        "refine": result,
        "chosen": step,
        "profile_sha256": digest(profile),
    }
    save(args.work / "fit.json", stats)
    print(profile, step, stats["profile_sha256"])


if __name__ == "__main__":
    main()
