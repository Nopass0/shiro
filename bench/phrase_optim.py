"""Paired optimizers on a fixed, preselected lexical gate and step budget."""

from pathlib import Path
from itertools import product
import argparse
import json
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from shira.row_clock import RowClock

SEEDS = (871, 3581, 2349, 9721, 4201, 887, 7091, 13137)


def fit(x, y, n, seed, method):
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 48), nn.ReLU(), nn.Dropout(0.2), nn.Linear(48, 3)
    )
    opt = (RowClock if method == "row" else torch.optim.AdamW)(
        net.parameters(), lr=0.009
    )
    for _ in range(800):
        idx = torch.randint(n, (160,))
        out = net(F.dropout(x[idx], p=0.08, training=True))
        loss = F.cross_entropy(out, y[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        conf, top = net(x[n:]).softmax(-1).max(-1)
    gold = y[n:]
    wrong = int(((gold != top) & (top != 0) & (conf >= 0.8)).sum())
    miss = int(((gold != 0) & ((gold != top) | (conf < 0.8))).sum())
    size = sum(
        t.numel() * t.element_size()
        for v in opt.state.values()
        for t in v.values()
        if isinstance(t, torch.Tensor)
    )
    return dict(wrong=wrong, miss=miss, cost=6 * wrong + miss, state_bytes=size)


def paired(runs, field):
    dif = np.array([r["row"][field] - r["adam"][field] for r in runs])
    exact = np.array(list(product([-1, 1], repeat=len(dif)))) @ dif
    samples = np.random.default_rng(3201).choice(dif, size=(40000, len(dif))).mean(1)
    return dict(
        row_mean=np.mean([r["row"][field] for r in runs]),
        adam_mean=np.mean([r["adam"][field] for r in runs]),
        delta=float(dif.mean()),
        lo_hi_bootstrap=np.quantile(samples, [0.025, 0.975]).tolist(),
        wins=int((dif < 0).sum()),
        two_sided_sign_flip=float((abs(exact) >= abs(dif.sum())).mean()),
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dir", type=Path)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    with np.load(a.dir / "labels.npz") as z:
        key = str(z["key"])
        n = int(z["n"])
        y = torch.tensor(z["y"], dtype=torch.long)
    x = torch.from_numpy(np.load(a.dir / (key + ".npy"), allow_pickle=False))
    assert len(x) == len(y)
    x = F.normalize(x - x[:n].mean(0), dim=-1)[:, 1]
    runs = []
    for seed in SEEDS:
        result = dict(seed=seed, **{m: fit(x, y, n, seed, m) for m in ("row", "adam")})
        print(result, flush=True)
        runs.append(result)
    fields = ["cost", "wrong", "miss"]
    tests = {k: paired(runs, k) for k in fields}
    print(tests, flush=True)
    a.out.write_text(
        json.dumps(
            dict(
                input_key=key,
                train=n,
                dev=len(y) - n,
                steps=800,
                lr=0.009,
                threshold=0.8,
                batch=160,
                endpoint="6 * wrong + miss",
                unit="paired seed on one fixed dev split; 871 was used for development",
                pairing=tests,
                new_seeds={k: paired(runs[1:], k) for k in fields},
                runs=runs,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
