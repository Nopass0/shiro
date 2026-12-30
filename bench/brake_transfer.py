"""Match a *word* anywhere in a causal chunk. Keep speaker transfer optional.

The file contains code for review and simulation, not desktop controls.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from bench.brake_fit import Net
from shira.prefix import DIM, features
from shira.row_clock import RowClock


def examples(path, transfer):
    with np.load(path, allow_pickle=False) as f:
        source = f["source"]
        target = f["target"]
        x = torch.from_numpy(f["x"])
        first = torch.tensor(f["first"] / 16, dtype=torch.float32)
        duration = torch.tensor((f["last"] - f["first"]) / 16, dtype=torch.float32)
        skip = f["dev_skip"]
    counts = (7, 7, 5, 14, 8, 7) if transfer else (9, 10, 0, 19, 10, 0)
    strata = []
    for i, count in enumerate(counts):
        if not count:
            continue
        candidates = np.flatnonzero((source == i % 3) & (target == (i < 3)))
        if not len(candidates):
            raise ValueError("missing stratum")
        strata.append((candidates, count))
    return x, first, duration, torch.tensor(target, dtype=torch.bool), strata, skip


def augment(x):
    n, t, _d = x.shape
    # Independently perturb vocal tract, syllable length and pre-roll phase.
    rate = torch.rand(n, 1) * 0.56 + 0.73
    phase = torch.rand(n, 1) * 6 - 3
    ts = ((torch.arange(t) + 0.5 - 13) * rate + phase + 13 - 0.5).clamp(0, t - 1)
    f = (
        torch.arange(40)[None, :] * (0.88 + 0.24 * torch.rand(n, 1))
        + torch.rand(n, 1)
        - 0.5
    )
    f = f.clamp(0, 39)
    times = ts.long()
    rows = torch.arange(n)[:, None]
    x = torch.lerp(
        x[rows, times], x[rows, (times + 1).clamp_max(t - 1)], (ts - times)[:, :, None]
    )
    z = x[:, :, :80].reshape(n, t, 2, 40)
    idx = f.long()

    def move(j):
        return torch.gather(z, 3, j[:, None, None, :].expand(n, t, 2, 40))

    z = torch.lerp(
        move(idx), move((idx + 1).clamp_max(39)), (f - idx)[:, None, None, :]
    )
    z[:, :, 0] += torch.randn(n, 1, 40) * 0.102
    mask = (
        torch.arange(40)[None, :] - torch.randint(40, (n, 1))
    ).abs() > torch.randint(0, 3, (n, 1))
    z *= mask[:, None, None, :]
    x[:, :, :80] = z.reshape(n, t, 80)
    x[:, :, 80:] += torch.randn(n, 1, 1) * 0.113
    x += torch.randn_like(x) * 0.04
    x *= torch.rand(n, t, 1) > 0.018
    return x, (ts + 1) * 32


def loss(net, data, rng, kind):
    x, begin, span, pos, pools, _ = data
    ids = np.concatenate([rng.choice(v, k) for v, k in pools])
    z, dt = augment(x[ids])
    dt -= begin[ids, None]
    duration = span[ids, None]
    positive = pos[ids, None]
    output = net(z)
    logit = output[:, :, 1] - output[:, :, 0]
    ready = torch.clamp(0.93 * duration, 146, 530)
    after = dt - ready
    correct = positive & (after >= 0) & (dt <= duration + 145)
    before = positive & (after < -76)
    wrong = ~positive | before | (dt > duration + 260)
    # Mean cross-entropy encourages a sustained response. The second term
    # requires at least one reliable hit, penalizing the worst false peak
    # in every negative clip instead of burying it under silence.
    w = correct.float() * 2.5 + wrong.float()
    frame = (
        w * F.binary_cross_entropy_with_logits(logit, correct.float(), reduction="none")
    ).sum() / w.sum().clamp_min(1.0)
    if kind == "frames":
        return frame
    val = logit.masked_fill(~correct, -65.0)
    bad = logit.masked_fill(~wrong, -65.0)
    high = 0.65 * torch.logsumexp(bad / 0.65, dim=1)
    # A short stable plateau survives slight packet offsets. A single
    # high score should not compensate for an adjacent low score.
    lo = torch.minimum(val[:, 1:], val[:, :-1]).amax(1)
    use = lo > -50
    lo = lo[use]
    strong = F.softplus(high + 1.25).mean() + F.softplus(
        1.25 - lo
    ).sum() / use.sum().clamp_min(1)
    return frame + 0.28 * strong


def read(path, skip=()):
    with np.load(path, allow_pickle=False) as f:
        z = {k: f[k] for k in f}
    idx = np.flatnonzero(~np.isin(np.arange(len(z["n"])), skip))
    x = features(z["x"].astype("f"))
    lengths = z["n"][idx]
    width = int(max(lengths))
    y = np.zeros((len(idx), width), bool)
    pieces = []
    bounds = np.r_[0, np.cumsum(z["n"])]
    for i, j in enumerate(idx):
        lo, hi = bounds[j : j + 2]
        gate = z["speech"][lo:hi]
        y[i, : len(gate)] = (gate > 0) & (gate <= 86)
        cuts = np.flatnonzero(z["reset"][lo:hi])
        if not len(cuts) or cuts[0] != 0:
            raise ValueError("broken packet states")
        for a, b in zip(cuts, [*cuts[1:], hi - lo], strict=True):
            pieces.append((i, a, b, x[lo + a : lo + b]))
    batches = []
    pieces.sort(key=lambda row: len(row[-1]))
    for begin in range(0, len(pieces), 80):
        subset = pieces[begin : begin + 80]
        tensor = np.zeros((len(subset), len(subset[-1][-1]), DIM), "f")
        meta = []
        for index, (i, a, b, v) in enumerate(subset):
            tensor[index, : len(v)] = v
            meta.append((i, a, b))
        batches.append((torch.from_numpy(tensor), meta))
    return {
        "batches": batches,
        "mask": y,
        "first": z["first"][idx],
        "target": z["target"][idx],
        "kind": z["kind"][idx],
        "n": lengths,
    }


@torch.inference_mode()
def predict(net, d):
    odds = np.full(d["mask"].shape, -99.0, "f")
    for x, loc in d["batches"]:
        y = net(x)
        value = (y[:, :, 1] - y[:, :, 0]).numpy()
        for j, (i, a, b) in enumerate(loc):
            odds[i, a:b] = value[j, : b - a]
    return odds


def check(d, z, h, cut=None, details=False):
    val = np.where(d["mask"], z, -99.0)
    for _ in range(h - 1):
        val[:, 1:] = np.minimum(val[:, 1:], val[:, :-1].copy())
        val[:, 0] = -99.0
    target = d["target"]
    if cut is None:
        cut = round(max(2.6, float(val[~target].max()) + 0.65), 4)
    hits = val >= cut
    stop = hits.any(1)
    when = (1 + hits.argmax(1)) * 32 - d["first"] / 16
    measured = d["first"] >= 0
    valid = stop & target & (~measured | (when >= 96))
    false = stop & ~valid

    def stats(mask):
        delays = when[valid & mask & measured]
        return {
            "targets": int((target & mask).sum()),
            "rest": int((~target & mask).sum()),
            "correct": int((valid & mask).sum()),
            "false": int((false & mask).sum()),
            "p50": round(float(np.median(delays)), 2) if len(delays) else None,
            "p95": round(float(np.percentile(delays, 95)), 2) if len(delays) else None,
            "early": int(np.sum(delays <= 450)),
        }

    r = stats(np.ones(len(stop), bool))
    if details:
        r["detail"] = {str(k): stats(d["kind"] == k) for k in sorted(set(d["kind"]))}
    r.update({"cut": cut, "hold": h})
    return r


def rank(row):
    return (
        row["false"],
        -row["correct"],
        -row["early"],
        row["p95"] or 999,
        row["p50"] or 999,
        -row["hold"],
    )


def run(a, method, source, kind, seed, train, dev):
    tag = f"{source}-{kind}-{method}-{seed}"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Net()
    lr = 0.002 if method == "adam" else 0.0022
    solver = (
        torch.optim.AdamW(net.parameters(), lr=lr)
        if method == "adam"
        else RowClock(net.parameters(), lr=lr, packing="bf16")
    )
    best = None
    start = time.perf_counter()
    trace = []
    path = a.out / (tag + ".npz")
    for step in range(1, a.steps + 1):
        for group in solver.param_groups:
            group["lr"] = lr * (
                0.11
                + 0.89
                * min(1.0, step / 60)
                * (0.5 + 0.5 * math.cos(math.pi * step / a.steps))
            )
        solver.zero_grad(set_to_none=True)
        err = loss(net, train, rng, kind)
        err.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
        solver.step()
        if step % 200 == 0 or step == a.steps:
            net.eval()
            z = predict(net, dev)
            row = min([check(dev, z, h) for h in (1, 2, 3, 4)], key=rank)
            row.update(step=step, loss=round(err.item(), 6))
            trace.append(row)
            if best is None or rank(row) < rank(best):
                best = row.copy()
                np.savez_compressed(path, **net.arrays())
                np.save(a.out / (tag + ".npy"), z, allow_pickle=False)
            print(
                tag,
                step,
                row["correct"],
                row["false"],
                row["cut"],
                row["hold"],
                row["p50"],
                round(time.perf_counter() - start, 1),
                flush=True,
            )
            net.train()
    assert best is not None
    return {
        "tag": tag,
        "seconds": round(time.perf_counter() - start, 1),
        "best": best,
        "trace": trace,
        "sha256": sha256(path.read_bytes()).hexdigest(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("dev", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", nargs="+", type=int, default=[1173])
    p.add_argument(
        "--method", nargs="+", choices=["adam", "row"], default=["adam", "row"]
    )
    p.add_argument(
        "--source", nargs="+", choices=["ru", "mixed"], default=["ru", "mixed"]
    )
    p.add_argument(
        "--kind", nargs="+", choices=["frames", "peak"], default=["frames", "peak"]
    )
    p.add_argument("--steps", type=int, default=2000)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    report = []
    for source in a.source:
        data = examples(a.data, source == "mixed")
        dev = read(a.dev, data[-1])
        for method in a.method:
            for kind in a.kind:
                for seed in a.seed:
                    report.append(run(a, method, source, kind, seed, data, dev))
                    (a.out / "fit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
