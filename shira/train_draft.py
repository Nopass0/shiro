"""Train a small masked block predictor conditioned on a frozen local controller.

Each row contains only causal context IDs, a sparse next-token distribution and
the ground-truth suffix. The controller's future responses are never features.
Execution does not require the training model or its Python dependencies.
"""

from __future__ import annotations
import argparse
import json
import hashlib
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .draft_data import H, K, TOP, END, PAD
from .optim import optimizer, state_bytes
from .train_text import atomic_json

VOCAB = 248320


def manifest(path, v):
    count = np.zeros(VOCAB, dtype=np.int64)
    for f in sorted(path.glob("train_*.npy")):
        x = np.load(f, mmap_mode="r", allow_pickle=False)
        count += np.bincount(x[:, -K], minlength=VOCAB)
    count[END] = count.max() + 1
    ids = (-count).argsort(kind="stable")[: v - 2]
    rev = np.full(VOCAB, 1, np.int32)
    rev[ids] = np.arange(2, v)
    return (
        rev,
        np.asarray([-1, -1, *ids], np.int32),
        float(count[ids].sum() / count.sum()),
    )


def dataset(path, split, rev, device):
    cols = []
    for f in sorted(path.glob(split + "_*.npy")):
        raw = np.load(f, mmap_mode="r", allow_pickle=False)
        pieces = [
            rev[raw[:, : H + TOP]],
            raw[:, H + TOP : -K],
            np.where(raw[:, -K:] >= PAD, 0, rev[raw[:, -K:]]),
        ]
        pieces[-1][raw[:, -K:] == END] = rev[END]
        cols.append(
            torch.from_numpy(np.concatenate(pieces, 1).astype(np.int16)).to(device)
        )
    return torch.cat(cols, 0)


def features(x):
    a = x[:, : H + TOP].long()
    s = x[:, H + TOP : -K].float() * (1.0 / 32.0)
    return a, s, x[:, -K:].long()


class Proposal(nn.Module):
    def __init__(self, n=8192, d=128, h=448):
        super().__init__()
        self.w = nn.Embedding(n, d)
        self.recency = nn.Linear(d, 24)
        self.head = nn.Sequential(
            nn.Linear(24 * H + 4 * d + TOP, h), nn.SiLU(), nn.LayerNorm(h)
        )
        self.ff = nn.Sequential(nn.Linear(h, h * 2), nn.SiLU(), nn.Linear(h * 2, h))
        self.z = nn.Linear(h + K * d, h)
        self.u = nn.Sequential(nn.Linear(h, h * 2), nn.SiLU(), nn.Linear(h * 2, h))
        self.blocks = nn.Linear(h, (K - 1) * d)
        self.out = nn.Linear(d, n)
        self.ln = nn.LayerNorm(d)
        self.bias = nn.Parameter(torch.zeros(K - 1, d))
        self.scale = nn.LayerNorm(h)
        self.w.weight.data.mul_(0.45)

    def forward(self, ids, logp, current):
        all_tokens = self.w(ids)
        ctx, options = all_tokens[:, :H], all_tokens[:, H:]
        summary = self.recency(ctx).flatten(1)
        v = (options * F.softmax(logp, -1)[..., None]).sum(1)
        z = self.head(
            torch.cat(
                (
                    summary,
                    ctx[:, -1],
                    options[:, 0],
                    options[:, 1],
                    v,
                    logp.clamp(-10.0, 0.0) * 0.1,
                ),
                -1,
            )
        )
        z = z + self.ff(z)
        x = self.z(torch.cat((z, self.w(current).flatten(1)), 1))
        x = self.scale(x + self.u(x))
        slot = self.blocks(x).reshape(x.shape[0], K - 1, -1)
        return self.out(self.ln(slot + self.bias))


def loss(net, arr):
    ids, p, y = features(arr)
    # Add quantization noise and suppress the partial suffix in 58% of rows.
    p = p + torch.randn_like(p) * 0.18
    mask = (
        torch.rand(len(arr), K - 1, device=arr.device)
        < torch.rand(len(arr), 1, device=arr.device) * 0.83
    )
    mask &= torch.rand(len(arr), 1, device=arr.device) > 0.58
    mask.scatter_(1, torch.randint(0, K - 1, (len(arr), 1), device=arr.device), False)
    current = torch.cat((y[:, :1], torch.where(mask, y[:, 1:], 0)), 1)
    out = net(ids, p, current)
    target = y[:, 1:].masked_fill(mask, 0)
    ce = F.cross_entropy(
        out.flatten(0, 1).float(), target.flatten(), ignore_index=0, reduction="none"
    ).reshape_as(target)
    weight = torch.tensor([1.0, 0.62, 0.39], device=arr.device) * (target != 0)
    return (ce * weight).sum() / weight.sum().clamp_min(1)


@torch.no_grad()
def evaluate(net, arr):
    rows = []
    net.eval()
    for a in arr.split(192):
        ids, p, y = features(a)
        fill = torch.zeros_like(y)
        fill[:, 0] = y[:, 0]
        values = []
        for r in range(2):
            z = net(ids, p, fill).float()
            if r == 0:
                ce = F.cross_entropy(
                    z.flatten(0, 1),
                    y[:, 1:].flatten(),
                    ignore_index=0,
                    reduction="none",
                ).reshape(len(a), -1)
            prob = z.softmax(-1)
            conf, pick = prob.max(-1)
            values.append(torch.where((fill[:, 1:] == 0), pick, fill[:, 1:]))
            one = conf.argmax(-1, keepdim=True)
            fill[:, 1:].scatter_(1, one, pick.gather(1, one))
        known = ((ids[:, H] == y[:, 0]) & (y[:, 0] > 1))[:, None]
        rows.append(torch.cat([known, ce, y[:, 1:], *values], 1).cpu())
    net.train()
    x = torch.cat(rows)
    result = {}
    for label, mask in [("all", x[:, 0] >= 0), ("matched", x[:, 0] > 0)]:
        a = x[mask]
        y = a[:, 4:7]
        valid = y > 0
        avg = lambda z: round(float(z.float().mean()), 6) if z.numel() else 0.0
        out = dict(n=len(a), nll=avg(a[:, 1:4][valid]), covered=avg((y[valid] > 1)))
        for name, b in [("one", a[:, 7:10]), ("two", a[:, 10:13])]:
            ok = (y == b) & (y > 1)
            out[name] = dict(
                accuracy=[avg(ok[valid[:, i], i]) for i in range(K - 1)],
                mean_extra=avg(
                    ok[:, 0].int() + ok[:, 0].int() * ok[:, 1].int() + ok.all(-1).int()
                ),
            )
        result[label] = out
    return result


def main(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    rev, ids, cover = manifest(a.data, a.vocab)
    dev = a.device
    gen = np.random.default_rng(a.seed)
    out = a.out
    out.mkdir(exist_ok=True, parents=True)
    net = Proposal(a.vocab, a.width, a.hidden).to(dev)
    opt = optimizer(a.opt, net.parameters(), a.lr)
    train = {c: dataset(a.data, "train_" + c, rev, dev) for c in ("web", "own")}
    val = {}
    for c in ("web", "own"):
        x = dataset(a.data, "val_" + c, rev, dev)
        val[c] = x[gen.permutation(len(x))[: min(6400, len(x))]]
    print(
        "train", [(k, len(v)) for k, v in train.items()], "coverage", cover, flush=True
    )
    params = sum(p.numel() for p in net.parameters())
    info = dict(
        seed=a.seed,
        optimizer=a.opt,
        lr=a.lr,
        own=a.own,
        batch=a.batch,
        train={k: len(v) for k, v in train.items()},
        coverage=cover,
        vocab=a.vocab,
        width=a.width,
        hidden=a.hidden,
        parameters=params,
        history=[],
    )
    best = 1.0e9
    t = time.perf_counter()
    for step in range(a.steps + 1):
        if step % a.every == 0 or step == a.steps:
            with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
                report = {k: evaluate(net, v) for k, v in val.items()}
            score = sum(
                w
                * (
                    report[k]["all"]["nll"]
                    - 2 * report[k]["matched"]["two"]["mean_extra"]
                )
                for k, w in [("own", 0.25), ("web", 0.75)]
            )
            info["history"].append(
                dict(
                    step=step,
                    seconds=round(time.perf_counter() - t, 2),
                    score=score,
                    **report,
                )
            )
            print(
                "valid",
                step,
                round(score, 5),
                report["web"]["matched"],
                round(time.perf_counter() - t, 2),
                flush=True,
            )
            if not np.isfinite(score):
                raise FloatingPointError("bad score")
            if score < best:
                best = score
                info["best_step"] = step
                dest = out / "draft.npz"
                np.savez(
                    dest,
                    encode=rev,
                    decode=ids,
                    **{
                        k: v.detach().half().cpu().numpy()
                        for k, v in net.state_dict().items()
                    },
                )
                info["sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
            info["opt_bytes"] = state_bytes(opt)
            info["max_allocated"] = (
                torch.cuda.max_memory_allocated() if dev == "cuda" else 0
            )
            atomic_json(info, out / "training.json")
        if step == a.steps:
            break
        choose = train["own" if gen.random() < a.own else "web"]
        batch = choose[torch.randint(len(choose), (a.batch,), device=dev)]
        opt.param_groups[0]["lr"] = (
            a.lr
            * min(1.0, (step + 1) / min(600, max(1, a.steps // 10)))
            * (0.12 + 0.88 * np.cos(step / a.steps * np.pi * 0.5) ** 2)
        )
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
            total = loss(net, batch)
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if step % 300 == 0:
            print(
                "train",
                step,
                round(float(total.detach()), 4),
                round(time.perf_counter() - t, 2),
                flush=True,
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/cache/distill"))
    p.add_argument("--out", type=Path, default=Path("runs/proposals"))
    p.add_argument("--vocab", type=int, default=8192)
    p.add_argument("--width", type=int, default=128)
    p.add_argument("--hidden", type=int, default=448)
    p.add_argument("--opt", default="shira")
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--seed", type=int, default=978)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--own", type=float, default=0.052)
    p.add_argument("--lr", type=float, default=0.0012)
    p.add_argument("--steps", type=int, default=48000)
    p.add_argument("--every", type=int, default=2400)
    main(p.parse_args())
