"""Stress and duration ablations on fixed cl15 representations.

A compressed train-only model, never imported by the client. Its objective
compares aligned frame counts. It does not measure intelligibility by ear.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bench.voice_clock import ROOT, digest
from bench.voice_links import save
from bench.voice_meter_data import collect, pack
from shira.mel_emphasis import SOURCE
from shira.optim import ShiraStep


class Clock(nn.Module):
    def __init__(self, meta=93, bneck=8, core=16, width=12):
        super().__init__()
        self.w = nn.Parameter(torch.randn(256, bneck) * 0.051)
        self.b = nn.Parameter(torch.zeros(bneck))
        self.v = nn.Parameter(torch.randn(meta + bneck, core) * 0.084)
        self.c = nn.Parameter(torch.zeros(core))
        self.k = nn.Parameter(torch.randn(core * 3, width) * 0.095)
        self.d = nn.Parameter(torch.zeros(width))
        self.g = nn.Parameter(torch.zeros(width, 1))
        self.e = nn.Parameter(torch.zeros(1))

    def forward(self, x, m, valid):
        z = x @ self.w + self.b
        h0 = torch.tanh(torch.cat((z, m), -1) @ self.v + self.c) * valid[:, :, None]
        y = torch.nn.functional.pad(h0, (0, 0, 1, 1))
        last = torch.cat((y[:, :-2], y[:, 1:-1], y[:, 2:]), -1)
        return (torch.tanh(last @ self.k + self.d) @ self.g + self.e).squeeze(-1)


def robust(y, k):
    z = y / k
    return k * k * (torch.sqrt(1 + z * z) - 1)


def compute(v, m, valid, blocks, weights, style):
    x = m[:, :, :256]
    meta = m[:, :, 256:-10]
    d, _y, target, mask, wt, pressure, s, vowel, alpha, joint = m[:, :, -10:].unbind(-1)
    # stress, vowel, letter, leading edge
    weight = wt * weights[:, None] * mask
    target = torch.clamp(target, min=2 * alpha)
    residual = v(x, meta, valid)
    corr = residual.clamp(-1, 1.0) * pressure * mask
    predicted = d + corr
    diff = predicted - target
    cond = meta[:, :, 14]
    leader = meta[:, :, 15]
    if style in ("link", "glue"):
        weight *= 1.0 + 0.7 * cond + 0.35 * leader
    phrase = (robust(diff, 1.7) * weight).sum(-1) / (mask.sum(-1) + 1.0)
    extra = 0.05 * (residual**2 * weight).sum(-1) / (mask.sum(-1) + 1.0)
    if style != "plain":
        group_diff = torch.zeros_like(d).scatter_add_(1, blocks, diff * mask)
        group_size = torch.zeros_like(d).scatter_add_(1, blocks, mask)
        a = (
            robust(group_diff / torch.sqrt(group_size + 1.0), 1.15) * (group_size > 0)
        ).sum(-1) / (1.0 + (group_size > 0).sum(-1))
        phrase += weights * 0.63 * a
        run = torch.nn.functional.avg_pool1d(
            (diff * mask).unsqueeze(1), 5, stride=1, padding=2
        ).squeeze(1)
        phrase += (
            weights * 0.24 * (robust(run, 1.2) * mask).sum(-1) / (mask.sum(-1) + 1.0)
        )
        shift = (corr * alpha).sum(-1) / (1.0 + alpha.sum(-1))
        phrase += weights * 0.33 * robust(shift, 0.6)
        if style == "glue":
            # Adjacent syllable spacing uses differences between a pair of vowel centres.
            span = torch.cumsum(vowel, dim=1).long().clamp(max=d.shape[-1] - 1)
            tmp = diff * mask * (1.0 - 0.5 * vowel)
            pair = torch.zeros_like(d).scatter_add_(1, span, tmp)
            pair.scatter_add_(1, (span - 1).clamp(min=0), diff * mask * vowel * 0.5)
            size = torch.zeros_like(d).scatter_add_(1, span, mask)
            group = robust(pair / torch.sqrt(size + 1), 1.0) * (size > 0)
            phrase += weights * 0.7 * group.sum(-1) / (1.0 + (size > 0).sum(-1))
    return (phrase + extra).mean(), (
        predicted,
        d,
        target,
        mask,
        s,
        vowel,
        alpha,
        joint,
        cond,
        leader,
    )


def load_samples(directory):
    pools = {"mixed": [], "direct": [], "dev": [], "valid": [], "other": []}
    t = time.time()
    for i, (f, g, r) in enumerate(pack(directory)):
        origin, part, _s, _quality, _j = r
        pool = (
            ("direct" if origin == "direct" else "mixed")
            if part == "train"
            else ("other" if origin != "direct" else part)
        )
        weight = 1.0 if origin == "direct" else 0.8
        if np.max(g) >= len(f):
            g = np.minimum(g, len(f) - 1)
        pools[pool].append(
            (torch.from_numpy(f), torch.from_numpy(g.astype("int64")), weight)
        )
        if i % 1000 == 0:
            print(i, round(time.time() - t), flush=True)
    print({k: len(v) for k, v in pools.items()}, flush=True)
    return pools


def batch(pool):
    n = len(pool)
    k = max(len(r[0]) for r in pool)
    x = torch.zeros((n, k, pool[0][0].shape[1]))
    b = torch.zeros((n, k), dtype=torch.long)
    w = torch.zeros(n)
    v = torch.zeros((n, k))
    for i, (f, a, weight) in enumerate(pool):
        x[i, : len(f)] = f
        b[i, : len(f)] = a
        w[i] = weight
        v[i, : len(f)] = 1
    return x, v, b, w


@torch.no_grad()
def audit(net, samples):
    z = []
    for j in range(0, len(samples), 24):
        args = batch(samples[j : j + 24])
        _, states = compute(net, *args, "plain")
        z.append(torch.stack(states, -1)[args[1] > 0])
    pred, d, target, _mask, stress, vowel, alpha, gap, cond, leader = torch.cat(z).T
    result = {}
    for name, ix in [
        ("all", alpha > 0),
        ("weak", (vowel > 0) & (stress == 0)),
        ("stress", stress > 0),
        ("join", (gap > 0)),
        ("word", (cond > 0) & (alpha > 0)),
        ("lead", (leader > 0) & (alpha > 0)),
        ("hard", (alpha > 0) & (d > 10)),
    ]:
        target_ = target[ix]
        old = d[ix]
        new = pred[ix]
        result[name] = np.round(
            [
                len(target_),
                torch.mean(abs(old - target_)).item(),
                torch.mean(abs(new - target_)).item(),
                torch.mean(abs(torch.round(new) - target_)).item(),
                torch.mean(new - old).item(),
                (torch.round(new) != old).float().mean().item(),
            ],
            4,
        ).tolist()
    return result


def train(pools, directory, mode, total, seed=88173):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = Clock(pools["mixed"][0][0].shape[1] - 266)
    print(mode, "params", sum(t.numel() for t in net.parameters()), flush=True)
    opt = ShiraStep(net.parameters(), lr=0.0026, weight_decay=0.004, cap=0.72)
    scores = {}
    t = time.time()
    for step in range(total + 1):
        if step in (0, 100, 250, 500, 900, 1400, total):
            p = {k: audit(net, pools[k]) for k in ("direct", "dev", "valid", "other")}
            print(
                mode,
                step,
                round(time.time() - t),
                {k: v["all"][2:4] for k, v in p.items()},
                flush=True,
            )
            print(
                mode,
                step,
                "lead",
                {k: v["lead"][2:4] for k, v in p.items()},
                flush=True,
            )
            scores[step] = p
            np.savez(
                directory / f"fit-{mode}-{step}.npz",
                **{k: a.detach().numpy() for k, a in net.named_parameters()},
            )
            (directory / f"scores-{mode}.json").write_text(json.dumps(scores))
        if step >= total:
            break
        sel = []
        direct = pools["direct"]
        other = pools["mixed"]
        n = 7 if mode != "source" else 0
        if mode == "direct":
            n = 17
        for src, count in [(direct, n), (other, 20 - n)]:
            sel.extend(src[i] for i in rng.integers(0, len(src), size=count))
        opt.param_groups[0]["lr"] = (
            0.00265
            * min(1.0, (step + 5) / 55.0)
            * (0.28 + 0.72 * 0.5 * (1 + np.cos(np.pi * step / total)))
        )
        v, _ = compute(net, *batch(sel), mode)
        opt.zero_grad(set_to_none=True)
        v.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 0.83)
        opt.step()
    return scores


MODES = ("plain", "link", "glue", "direct", "source")
STEPS = 1650


def summary(work, pools):
    report = {
        "source": SOURCE,
        "parameters": sum(t.numel() for t in Clock().parameters()),
        "counts": {k: len(a) for k, a in pools.items()},
        "steps": STEPS,
        "seed": 88173,
        "direct_per_batch": {
            "plain": 7,
            "link": 7,
            "glue": 7,
            "direct": 17,
            "source": 0,
        },
        "batch": 20,
        "columns": [
            "count",
            "mae_before",
            "mae_after",
            "mae_rounded",
            "mean_change",
            "fraction_changed",
        ],
        "metrics": {},
    }
    for method in MODES:
        path = work / f"scores-{method}.json"
        scores = json.loads(path.read_text())
        report["metrics"][method] = {
            step: {
                group: {k: rows[k] for k in ("all", "weak", "stress", "join")}
                for group, rows in scores[step].items()
            }
            for step in ("100", str(STEPS))
        }
        report["metrics"][method]["weights_sha256"] = digest(
            work / f"fit-{method}-{STEPS}.npz"
        )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("reports/voice_meter_fit.json"))
    p.add_argument("--reuse-features", action="store_true")
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if not (args.reuse_features or args.report_only):
        collect(args.work, args.base, args.root)
    samples = load_samples(args.work)
    if not args.report_only:
        for mode in MODES:
            train(samples, args.work, mode, STEPS)
    save(args.out, summary(args.work, samples))


if __name__ == "__main__":
    main()
