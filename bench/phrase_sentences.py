"""Compare semantic routing with local embeddings to an aligned three-token CNN."""

from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from shira.semantic import Meaning
from shira.phrasing import ACTS
from bench.phrase_route import synth, real_negative


def batch_vectors(encoder, items):
    out = np.zeros((len(items), 312), np.float32)
    for i in range(0, len(items), 48):
        out[i : i + 48] = encoder.encode(items[i : i + 48])
        if i % 2400 == 0:
            print(i, len(items), flush=True)
    return out


def data(r, encoder, boost=False):
    tr, va = synth()
    raw, sources = real_negative(Path("data/raw"))
    for q in raw[:3600]:
        if q not in va and q not in tr:
            tr[q] = 0
    if boost:
        from bench.phrase_boost import augment

        extra = augment()
        # Do not place exact development prompts into train.
        for s, t in extra.items():
            if s and s not in va and s not in tr:
                tr[s] = t
    prompts = list(tr) + list(va)
    owners = np.array([*tr.values(), *va.values()], dtype=np.int64)
    key = hashlib.sha256("\n".join(prompts).encode()).hexdigest()[:16]
    matrix = r / (key + ".npy")
    if not matrix.is_file():
        x = batch_vectors(encoder, prompts)
        np.save(matrix, x)
    return np.load(matrix, allow_pickle=False), owners, len(tr)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--seed", type=int, default=1228)
    p.add_argument("--boost", action="store_true")
    a = p.parse_args()
    a.folder.mkdir(exist_ok=True, parents=True)
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    enc = Meaning(Path(".local/models"))
    x, y, n = data(a.folder, enc, a.boost)
    x, y = torch.from_numpy(x).float(), torch.from_numpy(y)
    mu = x[:n].mean(0)
    x = F.normalize(x - mu, dim=1)
    model = nn.Sequential(
        nn.Linear(312, 96), nn.ReLU(), nn.Dropout(0.18), nn.Linear(96, len(ACTS))
    )
    from shira.optim import ShiraStep

    opt = ShiraStep(model.parameters(), lr=0.009)
    report = {"boost": a.boost, "train": n, "val": len(x) - n, "eval": []}
    best = -9999
    for i in range(1, 1501):
        k = torch.randint(0, n, (160,))
        raw = model(F.dropout(x[k], p=0.12, training=True))
        loss = F.cross_entropy(raw, y[k])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if i == 1 or i % 100 == 0:
            model.eval()
            with torch.no_grad():
                probs = model(x[n:]).softmax(1)
            conf, pred = probs.max(1)
            valid = pred == y[n:]
            yes = (conf >= 0.8) & (pred > 0)
            right = int((valid & yes).sum())
            wrong = int(((~valid) & yes).sum())
            print(i, round(loss.item(), 5), int(valid.sum()), right, wrong, flush=True)
            report["eval"].append(
                [i, round(loss.item(), 5), int(valid.sum()), right, wrong]
            )
            if right - 3 * wrong > best:
                best = right - 3 * wrong
                report["best"] = i
                np.savez_compressed(
                    a.folder / "phrase_context.npz",
                    acts=np.array(ACTS),
                    center=mu.numpy(),
                    inp=model[0].weight.detach().numpy().T,
                    add=model[0].bias.detach().numpy(),
                    out=model[3].weight.detach().numpy().T,
                    bias=model[3].bias.detach().numpy(),
                )
            model.train()
    (a.folder / "context.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
