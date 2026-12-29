"""Research-only cl15 pronunciation adapter, never required by a playback client.

Run bench.voice_reader_fit first. This ablation differentiates through the
frozen cl15 prior, optionally two denoising evaluations and two CTC readers.
The deployment criterion is independent recognition after vocoding.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from bench.voice_clock import ROOT, digest, entries
from bench.voice_reader_fit import (
    SYMS,
    WORK,
    Ear,
    acoustic,
    align,
    characters,
    decode,
    dist,
)
from scripts.speech_shards import restore
from shira.mel import delivery_code, durations, letters, stretch, style_target
from shira.mel_model import load
from shira.mel_profile import STYLES, VoiceProfile
from shira.mel_sampler import interpretation
from shira.optim import ShiraStep

BASE = Path("models/shiro-cl15.safetensors")
REFERENCE = ROOT / "cl15/report.json"


class Articulate(nn.Module):
    def __init__(self, width=64, emb=16):
        super().__init__()
        self.embed = nn.Embedding(80, emb)
        self.input = nn.Linear(256 + emb * 3 + 12 + 15, width)
        self.mid = nn.Linear(width * 3, width)
        self.mix = nn.Linear(width * 3, width)
        self.output = nn.Linear(width, 256, bias=False)
        nn.init.normal_(self.output.weight, std=0.003)

    def side(self, x):
        y = F.pad(x, (0, 0, 1, 1))
        return torch.cat((y[:, :-2], x, y[:, 2:]), 2)

    def forward(self, t, h, x, lens, valid):
        c = self.embed(t) * valid
        d = lens.float().unsqueeze(-1)
        v = torch.cat(
            (
                d / 10,
                torch.log1p(d) - 2,
                torch.exp(-d / 3),
                F.relu(0.56 - d / 10),
                F.relu(d / 10 - 1.0),
            ),
            dim=-1,
        )
        z = F.silu(self.input(torch.cat((x, self.side(c), h, self.side(v * valid)), 2)))
        for m in (self.mid, self.mix):
            z = z + 0.73 * F.silu(m(self.side(z * valid)))
        return 0.44 * torch.tanh(self.output(z)) * h[:, :, :1] * valid


def source(profile, *, seed=26371, maximum=63, max_frames=470):
    bank = {"train": [], "valid": []}
    rng = np.random.default_rng(seed)
    for group, part, style, row in entries(
        ROOT, json.loads(REFERENCE.read_text())["shards"]
    ):
        text = row["stress"]
        if row["alignment"] < 0.72 or row["cer"] > 0.045:
            continue
        if not (6 <= len(text) <= maximum and 40 <= len(row["mel"]) <= max_frames):
            continue
        ids, h, d = letters(text, row["dur"])
        labels = align(text, row["dur"])[:, 0].astype(np.int64)
        if len(labels) < 4 or len(labels) * 3 > len(row["mel"]):
            continue
        if style not in STYLES:
            style = "neutral"
        c = interpretation(style, 0, None)[1]
        c = profile.controls(style, c)
        c[1] *= 0.78
        reading = np.r_[c, delivery_code(style, 0.60 if style == "playful" else 1.0)]
        performed = np.r_[style_target(restore(row["mel"]), h), delivery_code(style)]
        bank[part].append(
            (
                text,
                ids,
                h,
                d.astype("i4"),
                labels,
                row["mel"].copy(),
                reading,
                performed,
            )
        )
    for part, items in bank.items():
        rng.shuffle(items)
    return bank


def make_spans(net, profile, samples, *, rng=None):
    width = max(len(a[1]) for a in samples)
    n = len(samples)
    ids = np.zeros((n, width), "i8")
    hints = np.zeros((n, width, 12), "f")
    valid = np.zeros((n, width, 1), "f")
    styles = np.zeros((n, 10), "f")
    for i, (text, t, h, d, _, _, read, perf) in enumerate(samples):
        ids[i, : len(t)] = t
        hints[i, : len(t)] = h
        valid[i, : len(t)] = 1
        mix = (
            float(rng.choice([0, 0, 0, 0.06, 0.18, 0.36, 0.6, 0.9]))
            if rng is not None
            else 0.0
        )
        styles[i] = read + (perf - read) * mix
    ts, hs, vs, ss = map(torch.from_numpy, (ids, hints, valid, styles))
    enc, pred = net.encode(ts, hs, ss, vs)
    lengths = np.zeros((n, width), "i4")
    for i, (text, t, h, d, *_) in enumerate(samples):
        timing = profile.timing(
            h, enc[i : i + 1, : len(t)].numpy(), pred[i, : len(t)].numpy()
        )
        rate = 1.09 if rng is None else min(1.29, max(0.9, rng.normal(1.09, 0.075)))
        spans = durations(timing, h, rate, text=text, phrasing=0.65)
        if rng is not None:
            mix = rng.choice([0, 0, 0, 0.1, 0.3, 0.54, 0.9])
            merged = np.maximum(spans + mix * (d - spans), 2 * h[:, 0])
            spans = np.diff(np.rint(np.cumsum(merged)), prepend=0).astype("i4")
        lengths[i, : len(t)] = spans
    return ts, hs, vs, enc, lengths


def batch(net, profile, samples, *, rng=None):
    ts, hs, vs, enc, spans = make_spans(net, profile, samples, rng=rng)
    n = len(samples)
    lengths = (spans.sum(1) + 1) // 2
    T = int(lengths.max()) * 2
    ids = np.zeros((n, T), "i8")
    phase = np.zeros((n, T, 8), "f")
    target = np.zeros((n, T, 100), "f")
    mask = np.arange(T)[None, :] < 2 * lengths[:, None]
    counts = np.array([len(q[4]) for q in samples], dtype="i8")
    labels = np.zeros((n, int(counts.max())), "i8")
    anchor = np.zeros((n, T // 2), "i8")
    fit = np.zeros((n, T, 1), "f")
    for i, (text, t, h, d, a, mel, *_) in enumerate(samples):
        active = spans[i, : len(t)]
        ix, ph = stretch(active)
        z = len(ix)
        width = 2 * lengths[i]
        ix = np.pad(ix, (0, width - z), mode="edge")
        ph = np.pad(ph, ((0, width - z), (0, 0)), mode="edge")
        ids[i, :width] = ix
        phase[i, :width] = ph
        offset = (np.cumsum(d) - d)[ix]
        pos = offset + np.clip(d[ix] * ph[:, 0] - 0.5, 0, np.maximum(d[ix] - 1, 0))
        pos = np.rint(pos).astype("i4").clip(0, len(mel) - 1)
        target[i, :width] = (restore(mel[pos]) + 2) * 0.5
        fit[i, :width, 0] = (d[ix] > 0) * (
            1 - 0.40 * np.clip(abs(active[ix] - d[ix]) / np.maximum(2, d[ix]), 0, 1)
        )
        labels[i, : len(a)] = a
        train_labels = np.array(
            [SYMS.get(c, SYMS[" "]) for c in text.replace("+", "").replace("ё", "е")],
            "i8",
        )
        anchor[i, : width // 2] = train_labels[ix[::2]]
    mask = mask[..., None].astype("f")
    it, phase, m, ref, w = map(torch.from_numpy, (ids, phase, mask, target, fit))
    cond, prior = net.condition(enc, it, phase, m)
    extras = tuple(map(torch.from_numpy, (labels, lengths, counts, anchor)))
    return (
        (ts, hs, vs, enc, torch.from_numpy(spans)),
        (it, phase, m),
        (cond, prior, ref, w),
        extras,
    )


def flow_step(net, cond, prior, mask, steps):
    if not steps:
        return prior
    noise = torch.randn_like(prior) * 0.58
    times = torch.linspace(0, 1, steps + 1).pow(0.82)
    for ts, te in itertools.pairwise(times):
        move = net.predict(cond, noise, ts.reshape(1, 1, 1), mask[:, ::2])
        noise = noise + (te - ts) * move
    return prior + 0.5 * noise


def bounded_phonetics(ear, mel, m, extra):
    labels, lengths, cnt, slots = extra
    y = acoustic((2 * mel - 2).clip(-11.625, 5.375))
    logits, q = ear(y, m[:, ::2, 0] > 0)
    logq = logits.log_softmax(dim=-1)
    losses = F.ctc_loss(
        logq.transpose(0, 1),
        labels,
        lengths,
        cnt,
        blank=0,
        zero_infinity=True,
        reduction="none",
    ) / (cnt.float() + 1)
    # outliers: don't let the recognizer's hardest sentences dominate the voice.
    ctc = (0.78 * torch.log1p(losses / 0.78)).mean()
    ce = F.cross_entropy(q.transpose(1, 2), slots, ignore_index=0)
    return ctc, ce, logits.detach().argmax(2), losses.detach().mean()


def objective(model, net, ear, B, readout, *, scale, trust, steps=0):
    (ts, hs, vs, x, spans), (it, ph, m), (base, prior, target, w), extras = B
    z = model(ts, hs, x, spans, vs) * scale
    if scale:
        cond, p = net.condition(x + z, it, ph, m)
    else:
        cond, p = base, prior
    y = flow_step(net, cond, p, m, steps).reshape_as(target)
    ctc, ce, hyp, mean = bounded_phonetics(ear, y, m, extras)
    # Keep timbre / f0 / loudness and letter energy anchored to the unmodified voice.
    raw = p.reshape_as(target)
    delta = raw - prior.reshape_as(target)
    diff = (
        F.smooth_l1_loss(delta, torch.zeros_like(delta), beta=0.135, reduction="none")
        * m
    ).sum() / (m.sum() * 100)
    mae = ((raw - target).abs() * w).sum() / (w.sum() * 100)
    phon = ((delta.mean(2) ** 2) * m[:, :, 0]).sum() / m.sum()
    qchange = (cond - base) @ readout
    stable = (qchange.square() * m[:, ::2]).sum() / (m[:, ::2].sum() * 4)
    cost = (z.square() * vs).sum() / (vs.sum() * 256)
    goal = (
        trust * (ctc + 0.085 * ce)
        + 0.64 * diff
        + 0.33 * mae
        + 1.15 * stable
        + 0.20 * phon
        + 0.35 * cost
    )
    stats = torch.stack((goal, ctc, mean, ce, diff, mae, stable, phon, cost)).detach()
    return goal, stats, hyp


def dev(model, net, ear, checks, readout, scale, trust, goal):
    with torch.no_grad():
        batch_stats = []
        tot = Counter()
        for B in checks:
            _, stats, hyp = goal(model, net, ear, B, readout, scale=scale, trust=trust)
            labels, lens, cnt, _slots = B[-1]
            batch_stats.append(stats)
            for output, ref, n, count in zip(hyp, labels, lens, cnt):
                raw = "".join(characters[i] for i in ref[:count].tolist())
                pred = decode(output[:n].tolist())
                tot.update(
                    chars=len(raw),
                    words=len(raw.split()),
                    cer=dist(raw, pred),
                    wer=dist(raw.split(), pred.split()),
                )
        return torch.stack(batch_stats).mean(0).numpy(), tot


def protected(model, net, ear, B, readout, *, scale, trust, steps=0):
    (ts, hs, vs, x, spans), (it, ph, m), (base, prior, target, w), extra = B
    z = model(ts, hs, x, spans, vs) * scale
    if scale:
        cond, p = net.condition(x + z, it, ph, m)
    else:
        cond, p = base, prior
    y = flow_step(net, cond, p, m, steps).reshape_as(target)
    ctc, ce, hyp, mean = bounded_phonetics(ear, y, m, extra)
    raw = p.reshape_as(target)
    old = prior.reshape_as(target)
    delta = raw - old
    diff = (
        F.smooth_l1_loss(delta, torch.zeros_like(delta), beta=0.115, reduction="none")
        * m
    ).sum() / (m.sum() * 100)
    mae = ((raw - target).abs() * w).sum() / (w.sum() * 100)
    energy = ((delta.mean(2) ** 2) * m[:, :, 0]).sum() / m.sum()
    qchange = (cond - base) @ readout
    stable = (qchange.square() * m[:, ::2]).sum() / (m[:, ::2].sum() * 4)
    cost = (z.square() * vs).sum() / (vs.sum() * 256)

    # Avoid changing the spectral envelope measured over 75 ms and 20 broad frequency bands.
    # Ignore silence, exclude padded samples. Preserve the observed anchor on the original utterance.
    def envelope(s):
        # B,T,D -> B,D/5,T ; 5 mel bins and 7 temporal taps
        d = (s.reshape(*s.shape[:2], 20, 5).mean(-1) * w).transpose(1, 2)
        return F.avg_pool1d(d, 7, 1, padding=3)

    change = envelope(delta)
    base_err = envelope(old - target)
    err = torch.relu((change + base_err).abs() - base_err.abs())
    # Regress only excess spectral mismatch, with a dead band for small natural changes.
    spectral = torch.relu(err - 0.009).mean()
    # Preserve averaged energy and dynamics over the whole statement.
    centroid = ((delta * m).sum(1) / m.sum(1).clamp_min(1)).square().mean()
    goal = (
        trust * (ctc + 0.08 * ce)
        + 0.56 * diff
        + 0.23 * mae
        + 1.45 * stable
        + 0.25 * energy
        + 0.33 * cost
        + 0.86 * spectral
        + 1.8 * centroid
    )
    stats = torch.stack(
        (goal, ctc, mean, ce, diff, mae, stable, energy, cost, spectral, centroid)
    ).detach()
    return goal, stats, hyp


def reader(path):
    ear = Ear(96, 6).requires_grad_(False).eval()
    ear.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return ear


def restore_weights(model, archive):
    with np.load(archive, allow_pickle=False) as chk:
        state = {k: torch.from_numpy(v) for k, v in chk.items()}
    model.load_state_dict(state)


def batches(data, b, rng):
    sizes = np.array([len(s[1]) for s in data]) + rng.normal(0, 3, len(data))
    ix = np.argsort(sizes)
    order = [ix[j : j + b] for j in range(0, len(data), b) if j + b <= len(ix)]
    rng.shuffle(order)
    return order


def train(work, stage, *, limit=None):
    if stage == 1:
        seed, n, check, b, lr, weight, every = 72531, 1960, 96, 8, 0.0027, 0.24, 280
    elif stage == 2:
        seed, n, check, b, lr, weight, every = 93479, 990, 104, 6, 0.0014, 0.305, 330
    else:
        raise ValueError("stage must be 1 or 2")
    if limit is not None and not 1 <= limit <= n:
        raise ValueError("bad step count")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    source_hash = digest(BASE)
    profile = VoiceProfile.load(Path("models/voice_profile.npz"), source_hash)
    if profile is None:
        raise ValueError("cl15 profile required")
    with np.load("models/voice_dialogue.npz", allow_pickle=False) as d:
        if str(d["source"].item()) != source_hash:
            raise ValueError("check the voice profile")
        readout = torch.from_numpy(d["readout"][:-1])
    parts = work / "speech"
    parts.mkdir(parents=True, exist_ok=True)
    readers = [reader(work / "reader-9.pt")]
    goal = objective
    name = "ctc9-"
    if stage == 2:
        readers.append(reader(work / "reader-15.pt"))
        goal = protected
        name = "care-"
    model = Articulate(56)
    if stage == 2:
        restore_weights(model, parts / "ctc9-1960.npz")
    net = load(BASE).requires_grad_(False)
    inputs = source(profile, maximum=54)
    val = sorted(inputs["valid"][:check], key=lambda s: len(s[1]))
    data = inputs["train"]
    if len(data) < b or len(val) != check:
        raise ValueError("too few utterances")
    checks = [batch(net, profile, val[i : i + b]) for i in range(0, len(val), b)]
    opt = ShiraStep(model.parameters(), lr=lr, cap=0.66)
    history = []
    summary = {
        "step_size": lr,
        "seed": seed,
        "batch": b,
        "check": check,
        "stage": stage,
        "source": source_hash,
        "train": len(data),
        "valid": len(inputs["valid"]),
        "parameters": sum(p.numel() for p in model.parameters()),
        "reader_hashes": [
            digest(work / f"reader-{e}.pt") for e in ((9,) if stage == 1 else (9, 15))
        ],
        "history": history,
    }
    order = []
    for step in range((limit or n) + 1):
        if step % every == 0 or step == (limit or n):
            for scale in [0, 1] if not step and stage == 2 else [int(step > 0)]:
                stats, count = dev(
                    model, net, readers[-1], checks, readout, scale, weight, goal
                )
                history.append(
                    {
                        "step": step,
                        "scale": scale,
                        "counts": count,
                        "metrics": stats.tolist(),
                    }
                )
                print("dev", step, scale, count, flush=True)
            if step:
                np.savez(
                    parts / f"{name}{step}.npz",
                    **{k: v.detach().numpy() for k, v in model.named_parameters()},
                )
                path = parts / (
                    name + ("partial" if limit and limit < n else "history") + ".json"
                )
                path.write_text(
                    json.dumps(summary, indent=2, allow_nan=False) + "\n",
                    encoding="utf8",
                )
        if step == (limit or n):
            break
        if not order:
            order = batches(data, b, rng)
        sample = batch(net, profile, [data[i] for i in order.pop()], rng=rng)
        decay = math.cos(0.5 * math.pi * step / n) ** 2
        ramp = lr * min(1, (step + 7) / 70) * (0.15 + 0.85 * decay)
        if stage == 2:
            ramp = lr * min(1, (step + 6) / 42) * (0.25 + 0.75 * decay)
        for group in opt.param_groups:
            group["lr"] = ramp
        opt.zero_grad(set_to_none=True)
        steps = 2 if stage == 2 and not step % 3 else 0
        ear = readers[int(stage == 2 and rng.random() < 0.60)]
        loss, stats, _ = goal(
            model, net, ear, sample, readout, scale=1.0, trust=weight, steps=steps
        )
        if not torch.isfinite(loss):
            raise ValueError("nonfinite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
        if step in (0, 2, 10, 25) or (step + 1) % 100 == 0:
            print("train", step, float(stats[0]), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work", type=Path, default=WORK)
    p.add_argument("--stage", type=int, choices=(1, 2), required=True)
    p.add_argument(
        "--limit", type=int, help="replay just this many updates on the full schedule"
    )
    args = p.parse_args()
    train(args.work, args.stage, limit=args.limit)


if __name__ == "__main__":
    main()
