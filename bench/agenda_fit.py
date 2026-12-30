"""Learn to distinguish why to write vs. which earlier or later timestamp applies."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bench.agenda_examples import motions, stamps
from bench.phrase_gate_fit import encode
from shira.row_clock import RowClock
from shira.semantic import Meaning


def make(z, gold, n, out, kind, center, epochs, method, seed):
    torch.manual_seed(seed)
    categorical = kind in ("full", "context", "lexical")
    width, classes = (48, 4) if categorical else (40, 2)
    net = nn.Sequential(
        nn.Linear(z.shape[1], width),
        nn.ReLU(),
        nn.Dropout(0.15),
        nn.Linear(width, classes),
    )
    optim = (RowClock if method == "row" else torch.optim.AdamW)(
        net.parameters(), lr=0.008 if categorical else 0.003
    )
    best = None
    report = {
        "kind": kind,
        "method": method,
        "seed": seed,
        "train": n,
        "dev": len(z) - n,
        "width": width,
        "params": sum(t.numel() for t in net.parameters()),
        "scores": [],
    }
    for i in range(1, epochs + 1):
        idx = torch.randint(n, (144,))
        sample = F.dropout(z[idx], p=0.08 if categorical else 0.04, training=True)
        logits = net(sample)
        loss = F.cross_entropy(logits, gold[idx])
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        if i == 1 or i % 100 == 0:
            net.eval()
            with torch.no_grad():
                x = net(z[n:]).softmax(-1)
                conf, pred = x.max(-1)
            net.train()
            pred = torch.where(conf >= 0.80, pred, 0)
            truth = gold[n:]
            cm = torch.bincount(truth * classes + pred, minlength=classes**2).reshape(
                classes, classes
            )
            right = int(((pred == truth) & (pred != 0)).sum())
            wrong = int(((pred != truth) & (pred != 0)).sum())
            miss = int(((truth > 0) & (pred != truth)).sum())
            metric = right - 7 * wrong
            report["scores"].append(
                {
                    "step": i,
                    "correct": right,
                    "false": wrong,
                    "miss": miss,
                    "confusion": cm.tolist(),
                }
            )
            if best is None or metric > best:
                best = metric
                report["best"] = report["scores"][-1]
                np.savez_compressed(
                    out / (kind + "-" + method + ".npz"),
                    mode=kind,
                    center=center,
                    inp=net[0].weight.detach().numpy().T,
                    b1=net[0].bias.detach().numpy(),
                    out=net[3].weight.detach().numpy().T,
                    b2=net[3].bias.detach().numpy(),
                )
    report["optimizer_bytes"] = sum(
        t.numel() * t.element_size()
        for v in optim.state.values()
        for t in v.values()
        if isinstance(t, torch.Tensor)
    )
    print(kind, method, report["best"], flush=True)
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--clocks", action="store_true")
    p.add_argument("--revised", action="store_true")
    p.add_argument("--rich", action="store_true")
    p.add_argument("--attachments", action="store_true")
    p.add_argument("--contrast", action="store_true")
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    a = p.parse_args()
    torch.set_num_threads(1)
    a.out.mkdir(parents=True, exist_ok=True)
    reports = []
    if a.clocks:
        from shira.agenda import profiles

        inputs = []
        sizes = []
        for s in (0, 1):
            start = len(inputs)
            data = stamps(2300 if s else 17000, 7072 + s, bool(s))
            if a.revised and not s:
                from itertools import chain

                from bench.agenda_examples import annotated

                data = chain(data, annotated())
            if a.attachments and not s:
                from itertools import chain

                from bench.agenda_examples import attachments

                data = chain(data, attachments())
            for passage, topic, answer in data:
                for match, fs in profiles(passage, topic, rich=a.rich):
                    inputs.append((fs, int(match[0] == answer)))
            sizes.append(len(inputs) - start)
        x, gold = zip(*inputs)
        n = sizes[0]
        z = torch.tensor(np.array(x), dtype=torch.float32)
        gold = torch.tensor(gold)
        print(sizes, z.shape, torch.bincount(gold), flush=True)
        for method in ("row", "adam"):
            reports.append(
                make(
                    z,
                    gold,
                    n,
                    a.out,
                    "clock",
                    np.zeros(1, "f"),
                    3200 if a.attachments else 1500,
                    method,
                    2119,
                )
            )
        name = "stamps"
    else:
        train = motions()
        if a.contrast:
            from bench.agenda_examples import contrasts

            train.update(contrasts())
        if a.revised:
            from bench.agenda_examples import revised

            train.update(revised())
        val = motions(2800, 41600, True)
        for s in val:
            train.pop(s, None)
        inputs = [*train, *val]
        n = len(train)
        gold = torch.tensor([*train.values(), *val.values()])
        print(n, len(val), torch.bincount(gold), flush=True)
        x = encode(Meaning(a.base), inputs, a.out)
        center = x[:n].mean(0)
        x = F.normalize(x - center, dim=-1)
        for k in ("context", "lexical", "full"):
            z = (
                x[:, 0]
                if k == "context"
                else x[:, 1]
                if k == "lexical"
                else x.flatten(1)
            )
            for method in ("row", "adam"):
                reports.append(
                    make(z, gold, n, a.out, k, center.numpy(), 1200, method, 3728)
                )
        name = "purposes"
    (a.out / (name + ".json")).write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
