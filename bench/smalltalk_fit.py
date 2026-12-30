"""Distil micro-dialogue intent into a CPU-only routing head."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from shira.affect import BINS, angular
from shira.optim import optimizer, state_bytes

from .smalltalk_data import examples

TAGS = [tag for tag, *_ in examples()]
K = len(TAGS)


class Intent(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.linear = nn.Linear(312, K)
        self.words = nn.Embedding(BINS + 1, K, padding_idx=BINS)
        self.words.weight.data.zero_()
        self.gate = nn.Linear(312, 1)
        self.aux = nn.Embedding(BINS + 1, 1, padding_idx=BINS)
        self.aux.weight.data.zero_()

    def forward(self, x, w):
        n = (w != BINS).sum(1, True).float().clamp_min(1).rsqrt()
        a = self.linear(x) * 3.0
        b = self.words(w).sum(1) * n * 2
        u = self.gate(x) * 2
        v = self.aux(w).sum(1) * n
        if self.mode == "semantic":
            return a, u
        if self.mode == "lexical":
            return b, v
        return a + b, u + v

    def compact(self):
        w = self.state_dict()
        data = {}
        for sem, lex, prefix, sc, lc in [
            ("linear", "words", "cl", 3, 2),
            ("gate", "aux", "ok", 2, 1),
        ]:
            if self.mode == "lexical":
                sc = 0
            if self.mode == "semantic":
                lc = 0
            data[prefix + "sem"] = w[sem + ".weight"].numpy().T * sc
            data[prefix + "bias"] = w[sem + ".bias"].numpy() * sc
            full = w[lex + ".weight"].numpy()[:-1] * lc
            scale = np.max(abs(full), axis=0).clip(min=1e-12) / 127
            data[prefix + "lex"] = np.rint(full / scale).clip(-127, 127).astype(np.int8)
            data[prefix + "scale"] = scale
        return data


def encode(data):
    lex = data["lex"].astype(np.int64)
    lex[lex < 0] = BINS
    targets = np.array([TAGS.index(t) for t in data["tags"]])
    tr = data["split"] == "train"
    center = data["semantic"][tr].mean(0)
    vec = angular(data["semantic"], center).astype(np.float32)
    return center, *(torch.from_numpy(a) for a in (vec, lex, targets)), tr


def predict(x, v):
    return np.argmax(x, 1), scores(x, v)[0]


def scores(x, v):
    x = x.astype(np.float64)
    m = x[:, :-1].max(1)
    soft = (np.exp(x - m[:, None])).sum(1)
    return 1 / soft, m - x[:, -1], v[:, 0]


def report(raw, gate, y, data):
    scores_, gap, valid = scores(raw, gate)
    y = y.numpy()
    own = data["source"] == "own"
    val = data["split"] != "train"
    correct = raw.argmax(1) == y
    pos = val & (y != K - 1)
    no = val & (y == K - 1)
    r = {
        "n": int(pos.sum()),
        "outside": int(no.sum()),
        "argmax_correct": int((correct & pos).sum()),
        "within": int((raw[:, :-1].argmax(1)[pos] == y[pos]).sum()),
        "argmax_bad": int((~correct & no).sum()),
    }
    for limit in (-6, -4, -2, 0, 2, 4):
        accept = (valid >= limit) & (gap >= limit * 0.25) & (scores_ >= 0.30)
        r[str(limit)] = [
            int((pos & accept & correct).sum()),
            int((pos & accept & ~correct).sum()),
            int((no & accept & own).sum()),
            int((no & accept & ~own).sum()),
        ]
    return r


def fit(args):
    t0 = time.perf_counter()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    with np.load(args.root / "encoded.npz", allow_pickle=False) as f:
        data = dict(f)
    center, x, w, y, train = encode(data)
    body = Intent(args.mode)
    opt = optimizer(args.optim, body.parameters(), args.lr)
    tr = torch.from_numpy(np.flatnonzero(train))
    meta = {
        "seed": args.seed,
        "lr": args.lr,
        "mode": args.mode,
        "optim": args.optim,
        "params": sum(p.numel() for p in body.parameters()),
        "data_sha256": data["digest"].item(),
        "counts": dict(Counter(data["tags"][train])),
        "epochs": [],
    }
    rng = torch.Generator().manual_seed(args.seed + 1)
    dest = args.root / args.name
    dest.mkdir(exist_ok=True, parents=True)
    best = -1e9
    for epoch in range(1, args.epochs + 1):
        bodies = tr[torch.randperm(len(tr), generator=rng)]
        losses = []
        for ix in bodies.split(args.batch):
            sem = x[ix]
            ids = w[ix]
            ids = ids[:, : int((ids != BINS).sum(1).max())]
            if args.mode == "joint":
                # Prevent either source from monopolizing the error signal.
                rnd = torch.rand(len(ids), 1, generator=rng)
                sem = sem * (rnd > 0.08)
                ids = ids.masked_fill(rnd > 0.85, BINS)
            sem = F.dropout(sem, p=0.17)
            ids = ids.masked_fill(torch.rand(ids.shape, generator=rng) < 0.20, BINS)
            out, valid = body(sem, ids)
            target = y[ix]
            inside = (target != K - 1).float()
            cat = F.cross_entropy(out, target, reduction="none")
            trust = F.binary_cross_entropy_with_logits(
                valid[:, 0], inside, reduction="none"
            )
            loss = (cat * (0.31 + 0.69 * inside) + 0.26 * trust).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach()))
        with torch.no_grad():
            a, b = zip(
                *(body(x[i : i + 128], w[i : i + 128]) for i in range(0, len(w), 128))
            )
            raw = torch.cat(a).numpy()
            gate = torch.cat(b).numpy()
        r = report(raw, gate, y, data)
        total = sum(
            r[str(c)][0] - 1.3 * r[str(c)][1] - 1.0 * r[str(c)][2] - 0.35 * r[str(c)][3]
            for c in (-4, -2, 0)
        )
        meta["epochs"].append(
            {"loss": float(np.mean(losses)), "score": round(total, 3), "metrics": r}
        )
        if epoch == 1 or epoch % 5 == 0:
            print(
                epoch,
                round(np.mean(losses), 3),
                r["within"],
                r["0"],
                r["-4"],
                round(total, 1),
                flush=True,
            )
        if total > best:
            best = total
            meta["best"] = epoch
            np.savez(
                dest / "intent.npz",
                tags=np.array(TAGS),
                center=center,
                **body.compact(),
            )
            np.savez(dest / "fit.npz", raw=raw, gate=gate)
    meta.update(
        state=state_bytes(opt),
        seconds=round(time.perf_counter() - t0, 3),
        sha256=hashlib.sha256((dest / "intent.npz").read_bytes()).hexdigest(),
    )
    (dest / "report.json").write_text(
        json.dumps(meta, indent=1, ensure_ascii=False), "utf8"
    )
    print(args.name, meta["best"], meta["seconds"], meta["state"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--root", type=Path, default=Path("runs/smalltalk"))
    p.add_argument("--mode", choices=("semantic", "lexical", "joint"), default="joint")
    p.add_argument(
        "--optim", choices=("adamw", "shira", "unprojected"), default="shira"
    )
    p.add_argument("--lr", type=float, default=0.011)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch", type=int, default=160)
    p.add_argument("--seed", type=int, default=910)
    fit(p.parse_args())
