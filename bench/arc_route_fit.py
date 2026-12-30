"""Train search-order prior from procedural pairs, excluding all published tasks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from bench.arc_route_pairs import OUT
from shira.arc_route import FEATURES, NAMES, Route


def read(folder, name):
    with np.load(folder / (name + ".npz"), allow_pickle=False) as rows:
        x, y, meta = rows["x"], rows["y"], json.loads(str(rows["meta"]))
    if meta["digest"] != hashlib.sha256(x.tobytes() + y.tobytes()).hexdigest():
        raise ValueError("feature provenance")
    return x, y, meta


def measure(net, x, y):
    order = net.predict(x)
    positions = np.argmax(order == y[:, None], 1)
    profile = {}
    for i, group in enumerate(NAMES):
        at = positions[y == i]
        profile[group] = [int(np.sum(at == 0)), int(np.sum(at < 2)), len(at)]
    return {
        "top1": int(np.sum(positions == 0)),
        "top2": int(np.sum(positions < 2)),
        "average_index": round(float(positions.mean() + 1), 5),
        "total": len(y),
        "families": profile,
    }


def fit(folder=OUT):
    import torch
    from torch import nn

    from shira.optim import ShiraStep

    torch.set_num_threads(1)
    x, y, train = read(folder, "train")
    xv, yv, dev = read(folder, "val")
    mu = x.mean(0, dtype="d").astype("f")
    inv = (1 / np.maximum(x.std(0, dtype="d"), 0.04)).astype("f")
    f = torch.from_numpy(np.clip((x - mu) * inv, -4, 4))
    g = torch.from_numpy(y.astype("i8"))
    reports = {}
    for opt in ("ss", "adamw"):
        for seed in (13, 211, 56):
            torch.manual_seed(seed)
            model = nn.Sequential(
                nn.Linear(FEATURES, 32), nn.Tanh(), nn.Linear(32, len(NAMES))
            )
            optimizer = (ShiraStep if opt == "ss" else torch.optim.AdamW)(
                model.parameters(), lr=0.004, weight_decay=0.01
            )
            trace = []
            for step in range(560):
                idx = torch.randint(len(y), (96,))
                label = g[idx]
                values = model(f[idx])
                per_example = nn.functional.cross_entropy(values, label)
                pair = values - values.gather(1, label[:, None])
                penalize = (pair.sigmoid().sum(1) - 0.5).mean()
                loss = per_example + 0.2 * penalize
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                if step in (0, 79, 159, 319, 559):
                    trace.append(round(loss.item(), 5))
            name = f"{opt}-{seed}"
            path = folder / (name + ".npz")
            w, b, out, bias = [p.detach().numpy() for p in model.parameters()]
            np.savez(path, mu=mu, inv=inv, w=w, b=b, out=out, bias=bias)
            nb = sum(
                t.element_size() * t.numel()
                for state in optimizer.state.values()
                for t in state.values()
                if isinstance(t, torch.Tensor)
            )
            rep = measure(Route(path), xv, yv)
            rep.update(
                optimizer_state_bytes=nb,
                loss=trace,
                parameters=sum(p.numel() for p in model.parameters()),
                sha=hashlib.sha256(path.read_bytes()).hexdigest(),
                bytes=path.stat().st_size,
            )
            reports[name] = rep
            print(name, rep["top1"], rep["top2"], rep["average_index"], nb, flush=True)
    winner = min(
        reports,
        key=lambda k: (
            reports[k]["average_index"],
            -reports[k]["top2"],
            reports[k]["optimizer_state_bytes"],
        ),
    )
    result = {
        "selection": "minimum mean rank, break ties by top-2 count then state size",
        "train": train,
        "dev": dev,
        "winner": winner,
        "variants": reports,
    }
    Path("reports/arc_route_fit.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    )
    print(winner, reports[winner]["sha"], flush=True)


if __name__ == "__main__":
    fit()
