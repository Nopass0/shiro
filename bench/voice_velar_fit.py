"""Fit local Russian stops through the frozen cl15 acoustic prior.

Only train-partition /go/ examples contribute gradients and centres. The
positions come from the original alignments. At inference the fitted offset
affects the /g/ representation and no duration, waveform or other letter.
"""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bench.voice_cadence_fit import sources
from bench.voice_clock import ROOT, digest, entries
from bench.voice_links import save
from bench.voice_velar_profile import VERSION, Velar
from scripts.speech_shards import restore
from shira import mel_stream as ms
from shira.mel import delivery_code, letters, stretch
from shira.mel_emphasis import SOURCE
from shira.mel_model import load
from shira.mel_profile import STYLES
from shira.mel_sampler import DesktopVoice, interpretation
from shira.optim import ShiraStep

SEED = 977292
SOURCES = (
    re.compile(r"(?<=\bпо)го(?=д[а-яё]{1,3}\b)"),
    re.compile(r"\bго(?=[а-яё]{2,})"),
)
STEPS = 100
LR = 0.0062
BATCH = 24
LENGTH = 64
WIDTH = 24
DIM = 256


def spots(text, d):
    for tag, pattern in enumerate(SOURCES):
        for found in pattern.finditer(text):
            a = found.start()
            if 2 <= d[a] <= 14 and 2 <= d[a + 1] <= 24:
                yield tag, a


def select(root):
    """Reservoir sample by lexical class with no double-counted contexts."""
    rng = np.random.default_rng(SEED)
    counts = Counter()
    rows = defaultdict(list)
    for group, part, kind, item in entries(root, sources(root)):
        if group == "direct" or part not in ("train", "valid"):
            continue
        if item["cer"] > 0.04 or item["alignment"] < 0.73:
            continue
        text = item["stress"]
        plain = text.replace("+", "")
        d = np.asarray(item["dur"])[[c != "+" for c in text]]
        if d.sum() != len(item["mel"]):
            raise ValueError("unaligned speech record")
        for tag, index in spots(plain, d):
            key = part, tag
            counts[key] += 1
            pool = rows[key]
            j = len(pool) if len(pool) < 256 else int(rng.integers(0, counts[key]))
            if j >= 256:
                continue
            row = (
                text,
                kind if kind in STYLES else "neutral",
                index,
                d.copy(),
                item["mel"].copy(),
            )
            if j < len(pool):
                pool[j] = row
            else:
                pool.append(row)
    return rows


def encoded(voice, style, text):
    c = voice.profile.controls(style, interpretation(style, 0, None)[1])
    c[1] *= 0.78
    ctrl = np.r_[c, delivery_code(style, 0.60 if style == "playful" else 1.0)][None]
    ids, h = letters(text)
    enc = voice.synth.enc
    x, y = enc.run(None, {"ids": ids[None], "hints": h[None], "style": ctrl})
    x, y = voice.dialogue.encode(text, ctrl, enc, x, y)
    x, y = ms.connect(text, ctrl, enc, x, y)
    x, y = ms.internal(text, ctrl, enc, x, y)
    x = voice.diction.encode(text, ctrl, enc, x)
    x = voice.word_release.encode(text, x)
    return voice.clusters.encode(text, x)[0]


def pack(rows, base):
    """Restrict hidden and spectral activations to a small aligned window."""
    voice = DesktopVoice(base, threads=1)
    if voice.identity != SOURCE or not voice.clusters:
        raise ValueError("expected calibrated cl15")
    total = sum(len(r) for r in rows.values())
    features = np.zeros((total, WIDTH, DIM), "f")
    targets = np.zeros((total, LENGTH, 100), "f")
    indices = np.zeros((total, LENGTH), "i8")
    phases = np.zeros((total, LENGTH, 8), "f")
    length = np.zeros(total, "i4")
    positions = np.zeros(total, "i4")
    bounds = np.zeros((total, 3), "i4")
    classes = np.zeros(total, "i4")
    valid = np.zeros(total, dtype=bool)
    n = 0
    for (split, tag), pool in sorted(rows.items()):
        for text, style, a, d, m in pool:
            lo = int(d[:a].sum())
            hi = lo + int(d[a])
            end = hi + int(d[a + 1])
            i = max(0, 2 * (lo // 2 - 9))
            j = min(len(m), i + LENGTH)
            ix, phase = stretch(d)
            start = min(a, int(ix[i]))
            stop = max(a + 2, int(ix[j - 1]) + 1)
            if stop - start > WIDTH or not i <= lo < hi < end <= j:
                continue
            x = encoded(voice, style, text)
            size = j - i
            features[n, : stop - start] = x[start:stop]
            indices[n, :size] = ix[i:j] - start
            phases[n, :size] = phase[i:j]
            targets[n, :size] = (restore(m[i:j]) + 2) * 0.5
            if size % 2:
                indices[n, size] = indices[n, size - 1]
                phases[n, size] = phases[n, size - 1]
                targets[n, size] = targets[n, size - 1]
                size += 1
            length[n] = size
            positions[n] = a - start
            bounds[n] = [lo - i, hi - i, end - i]
            classes[n] = tag
            valid[n] = split == "valid"
            n += 1
    return tuple(
        torch.from_numpy(x[:n])
        for x in (
            features,
            indices,
            phases,
            targets,
            length,
            positions,
            bounds,
            classes,
            valid,
        )
    )


def inputs(data):
    x, i, p, y, n, j, bounds, tags, valid = data
    frames = torch.arange(LENGTH)[None, :]
    mask = (frames < n[:, None]).float()[:, :, None]
    left, stop, right = bounds.T[:, :, None]
    focus = ((frames >= left) & (frames < stop)).float()[:, :, None] * mask
    vowel = ((frames >= stop) & (frames < right)).float()[:, :, None] * mask
    dist = torch.maximum(frames - stop, left - frames).clamp(min=0)
    near = (dist < 12).float()[:, :, None] * mask
    weights = (
        torch.exp(-0.5 * (dist / 3.8) ** 2)[:, :, None] * (0.72 + 0.28 * focus)
        + 0.11 * near
    ) * mask
    weights /= weights.sum(1, keepdim=True).clamp(min=1)
    address = (torch.arange(x.shape[1])[None, :] == j[:, None]) * (tags[:, None] + 1)
    pools = {}
    for label in ("train", "valid"):
        for cls in range(len(SOURCES)):
            ids = torch.nonzero((tags == cls) & (valid == (label == "valid"))).flatten()
            if len(ids) == 0:
                raise ValueError("empty source class")
            pools[label, cls] = ids
    centre = torch.stack(
        [x[(address == i + 1) & ~valid[:, None]].mean(0) for i in range(len(SOURCES))]
    )
    return (x, i, p, y, mask, address, focus, vowel, weights), pools, centre


def objective(net, delta, batch):
    x, ix, phase, y, mask, address, focus, vowel, weights = batch
    xn = x + F.pad(delta, (0, 0, 1, 0))[address]
    _, raw = net.condition(xn, ix, phase, mask)
    predicted = raw.reshape_as(y)
    diff = predicted - y
    low = F.avg_pool1d(diff.reshape(-1, 1, 100), 7, stride=1, padding=3).reshape(
        diff.shape
    )
    mae = 2 * diff.abs().mean(-1, keepdim=True)
    smooth = 2 * low.abs().mean(-1, keepdim=True)

    def power(m):
        return torch.logsumexp(4 * m - 4, dim=-1, keepdim=True)

    energy = F.smooth_l1_loss(power(predicted), power(y), reduction="none")

    def average(value, region):
        return (value * region).sum(1) / region.sum(1).clamp(min=1)

    report = torch.cat(
        [
            average(mae, focus),
            average(smooth, focus),
            average(energy, focus),
            average(mae, vowel),
        ],
        dim=1,
    )
    loss = ((0.64 * mae + 0.36 * smooth + 0.072 * energy) * weights).sum(1).mean()
    return loss + 0.16 * delta.square().mean(), report.detach()


@torch.no_grad()
def evaluate(net, delta, batch, pools):
    result = {}
    for (part, idx), ids in sorted(pools.items()):
        # Fixed small train probe plus the entire validation partition.
        use = ids[:24] if part == "train" else ids
        pieces = []
        for ii in torch.split(use, BATCH):
            _, values = objective(net, delta, [z[ii] for z in batch])
            pieces.append(values)
        stats = torch.cat(pieces)
        result[f"{part}_{idx}"] = [round(float(v), 6) for v in stats.mean(0)]
    return result


def fit(a):
    if digest(a.checkpoint) != SOURCE:
        raise ValueError("expected unmodified cl15")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    batch, pools, centre = inputs(pack(select(a.root), a.base))
    net = load(a.checkpoint).requires_grad_(False)
    delta = torch.nn.Parameter(torch.zeros(len(SOURCES), DIM))
    opt = ShiraStep([delta], lr=LR, cap=0.82)
    history = []
    for i in range(STEPS + 1):
        if i % 20 == 0:
            report = evaluate(net, delta, batch, pools)
            history.append(dict(step=i, **report))
            print(i, report, flush=True)
        if i == STEPS:
            break
        indices = torch.cat(
            [
                torch.from_numpy(
                    rng.choice(pools["train", j].numpy(), BATCH // len(SOURCES))
                )
                for j in range(len(SOURCES))
            ]
        )
        opt.zero_grad(set_to_none=True)
        loss, _ = objective(net, delta, [z[indices] for z in batch])
        loss.backward()
        opt.step()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        a.out,
        source=SOURCE,
        version=VERSION,
        centre=centre.numpy(),
        delta=delta.detach().numpy(),
    )
    if Velar.load(a.out, SOURCE) is None:
        raise ValueError("invalid output")
    a.report.parent.mkdir(parents=True, exist_ok=True)
    save(
        a.report,
        {
            "source": SOURCE,
            "version": VERSION,
            "profile": digest(a.out),
            "bytes": a.out.stat().st_size,
            "manifest": digest(a.root / "cl15/report.json"),
            "steps": STEPS,
            "sampling_seed": SEED,
            "lr": LR,
            "optimizer": "ShiraStep",
            "trained_parameters": delta.numel(),
            "pooled_statistics": centre.numel(),
            "lexical_classes": [x.pattern for x in SOURCES],
            "aligned_examples": {
                f"{part}_{idx}": len(ids) for (part, idx), ids in pools.items()
            },
            "metrics": ["stop_mae", "smoothed_mae", "level_huber", "vowel_mae"],
            "history": history,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument(
        "--checkpoint", type=Path, default=Path("models/shiro-cl15.safetensors")
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--report", type=Path, required=True)
    fit(p.parse_args())


if __name__ == "__main__":
    main()
