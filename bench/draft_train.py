"""Compare calibrated short contextual intent classifiers on CPU."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bench.draft_examples import contrastive, examples, summary
from shira.draft_intent import ACTIONS, SIZE, D, indices
from shira.row_clock import RowClock


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.table = nn.EmbeddingBag(SIZE + 1, D, mode="sum", padding_idx=SIZE)
        self.bias = nn.Parameter(torch.zeros(D))
        self.head = nn.Linear(D, len(ACTIONS))
        with torch.no_grad():
            self.table.weight.mul_(0.15)

    def forward(self, ids, inv):
        h = self.table(ids) * inv + self.bias
        return self.head(F.dropout(F.relu(h), 0.12, self.training))

    def export(self):
        return {
            "tags": np.array(ACTIONS),
            "rev": np.int32(1),
            "table": self.table.weight[:-1].detach().cpu().numpy().astype("f2"),
            "bias": self.bias.detach().cpu().numpy().copy(),
            "head": self.head.weight.detach().cpu().numpy().T.copy(),
            "end": self.head.bias.detach().cpu().numpy().copy(),
        }


def prepare(texts):
    x = [indices(k) for k in texts]
    w = max(map(len, x))
    ids = np.full((len(texts), w), SIZE, np.int64)
    for i, row in enumerate(x):
        ids[i, : len(row)] = row
    inv = 1 / np.sqrt(np.asarray(list(map(len, x)), dtype="f")[:, None])
    return torch.from_numpy(ids), torch.from_numpy(inv)


def counts(gold, pred):
    right = int(((gold == pred) & (gold != 0)).sum())
    bad = int(((gold != pred) & (pred != 0)).sum())
    read = int(((gold != 1) & (pred == 1)).sum())
    wrong_edit = int(((gold > 0) & (pred != gold) & (pred != 0)).sum())
    return {
        "correct": right,
        "errors": bad,
        "false_read": read,
        "wrong_intent": wrong_edit,
        "penalized": right - 8 * bad - 32 * read,
    }


def run(method, seed, a, n, ids, inv, target):
    torch.manual_seed(seed)
    model = Net()
    solver = (torch.optim.AdamW if method == "adam" else RowClock)(
        model.parameters(), lr=0.010
    )
    trace = []
    best = -1e9
    config = None
    start = time.perf_counter()
    bare = target[n:].numpy()
    for step in range(1, a.steps + 1):
        index = torch.randint(n, (128,))
        toks = ids[index]
        span = (toks != SIZE).sum(1).max()
        toks = toks[:, :span]
        masked = toks.masked_fill(torch.rand(toks.shape) < 0.055, SIZE)
        y = model(masked, inv[index])
        loss = F.cross_entropy(y, target[index])
        solver.zero_grad(set_to_none=True)
        loss.backward()
        solver.step()
        if step == 1 or step % 100 == 0:
            model.eval()
            with torch.no_grad():
                y = model(ids[n:], inv[n:]).softmax(-1)
                prob, pred = y.max(-1)
            model.train()
            guess = np.where(prob.numpy() >= a.threshold, pred.numpy(), 0)
            report = counts(bare, guess)
            trace.append(
                {"step": step, "loss": round(float(loss.detach()), 6), **report}
            )
            if best < report["penalized"]:
                best = report["penalized"]
                np.savez_compressed(a.dest / f"{method}-{seed}.npz", **model.export())
                config = trace[-1]
            if step % 500 == 0:
                print(method, seed, step, trace[-1], flush=True)
    return {
        "seed": seed,
        "method": method,
        "best": config,
        "params": sum(p.numel() for p in model.parameters()) - D,
        "elapsed": round(time.perf_counter() - start, 3),
        "optimizer_bytes": sum(
            t.numel() * t.element_size()
            for row in solver.state.values()
            for t in row.values()
            if torch.is_tensor(t)
        ),
        "trace": trace,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("--contrast", action="store_true")
    p.add_argument("--seed", type=int, nargs="+", default=[710, 1710, 2710])
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--threshold", type=float, default=0.88)
    p.add_argument(
        "--method", nargs="+", choices=("adam", "row"), default=["adam", "row"]
    )
    a = p.parse_args()
    torch.set_num_threads(1)
    a.dest.mkdir(parents=True)
    train, dev = contrastive() if a.contrast else examples()
    report = {
        "train": summary(train),
        "dev": summary(dev),
        "threshold": a.threshold,
        "scores": [],
    }
    print(report, flush=True)
    ids, inv = prepare([*train, *dev])
    target = torch.tensor([*train.values(), *dev.values()])
    for seed in a.seed:
        for method in a.method:
            r = run(method, seed, a, len(train), ids, inv, target)
            report["scores"].append(r)
            (a.dest / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            print(r["method"], r["seed"], r["best"], r["optimizer_bytes"], flush=True)


if __name__ == "__main__":
    main()
