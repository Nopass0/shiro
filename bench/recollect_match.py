"""Train a literal answer extractor for an independent question and statement."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from bench.recollect_pairs import generate
from bench.recollect_train import BASE, RAW
from bench.span_export import export
from bench.span_train import Inputs, SpanNet, make_batches, optimizer
from shira.language import clean
from shira.optim import state_bytes
from shira.span_reader import Reader, rank, windows


def encode(tok, cases):
    out = []
    for e in cases:
        q, txt, v = e.query, e.text, e.value
        (w,) = windows(tok, q, txt)
        if v:
            i = txt.index(v)
            ((l, r),) = w.targets([(i, i + len(v))])
            assert txt[w.offsets[l - w.start][0] : w.offsets[r - w.start][1]] == v, (
                txt,
                v,
            )
        else:
            l = r = 0
        out.append((w, (l, r), e))
    return out


def stats(data):
    digest = hashlib.sha256()
    count = Counter()
    lengths = []
    for w, _, e in data:
        count[e.label] += 1
        digest.update(
            json.dumps(
                {k: v for k, v in vars(e).items() if k != "key"}, ensure_ascii=False
            ).encode("utf-8")
        )
        lengths.append(len(w.ids))
    return {
        "count": count,
        "sha256": digest.hexdigest(),
        "mean_tokens": round(float(np.mean(lengths)), 2),
        "max_tokens": max(lengths),
    }


def objective(y, labels, paired):
    target = torch.tensor(labels, dtype=torch.long)
    loss = F.cross_entropy(y.transpose(1, 2).flatten(0, 1), target.flatten())
    if not paired:
        return loss
    # Compare the sum at the labelled pair of end points to an explicit
    # null answer. For absent replies use a differentiable upper bound on
    # the score of the best non-empty interval, including invalid pairs.
    mask = target[:, 0] > 0
    positive = torch.gather(y, 1, target.unsqueeze(1)).sum((1, 2))
    negative = torch.logsumexp(y[:, 1:], dim=1).sum(1)
    null = y[:, 0].sum(1)
    diffs = torch.where(mask, positive - null, null - negative)
    return loss + paired * F.softplus(3 - diffs).mean()


def summarize(pred, cut):
    out = Counter()
    for text, hit in pred:
        ok = bool(text.value)
        if hit is None or hit.score < cut:
            out["miss" if ok else "safe"] += 1
        else:
            key = (
                (
                    "exact"
                    if clean(hit.quote(text.text)) == clean(text.value)
                    else "partial"
                )
                if ok
                else "false_" + text.label
            )
            out[key] += 1
    return dict(sorted(out.items()))


@torch.inference_mode()
def measure(model, inputs, dev):
    model.eval()
    pred = []
    for batch in make_batches(dev, 32, 111):
        y = model(*inputs.batch([r[0] for r in batch])).numpy()
        for (w, _, e), log in zip(batch, y, strict=True):
            pred.append((e, rank(e.text, [w], [log])))
    return {str(cut): summarize(pred, cut) for cut in (0, 3, 6)}


def train(a):
    out = a.work
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    ts = time.perf_counter()
    inputs = Inputs(BASE)
    data = encode(inputs.tok, generate(a.n, 0, a.seed))
    dev = encode(inputs.tok, generate(a.dev, 1, a.seed + 1))
    state = load_file(str(a.start))
    net = SpanNet(RAW, adapter="adapter.weight" in state)
    net.load_state_dict(state)
    opt = optimizer(net, a.optim, a.lr)
    record = {
        "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()},
        "init_sha256": hashlib.sha256(a.start.read_bytes()).hexdigest(),
        "params": sum(p.numel() for p in net.parameters()),
        "train": stats(data),
        "dev": stats(dev),
        "epochs": [],
    }
    print(record, flush=True)
    print("init", measure(net, inputs, dev), flush=True)
    steps = math.ceil(len(data) / a.batch) * a.epochs
    step = 0
    best = -1e9
    for epoch in range(1, a.epochs + 1):
        net.train()
        loss = []
        for batch in make_batches(data, a.batch, a.seed + epoch):
            step += 1
            lr = (
                a.lr
                * min(1.0, step / max(20, steps * 0.06))
                * (1 - 0.88 * step / steps)
            )
            for group, m in zip(opt.param_groups, (1, 1.3), strict=True):
                group["lr"] = lr * m
            opt.zero_grad(set_to_none=True)
            y = net(*inputs.batch([w for w, *_ in batch]))
            cost = objective(y, [x for _, x, _ in batch], a.pair)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1)
            opt.step()
            loss.append(float(cost.detach()))
            if step in (1, 10, 50) or not step % 100:
                print(
                    step,
                    steps,
                    round(float(np.mean(loss[-60:])), 5),
                    round(time.perf_counter() - ts, 2),
                    flush=True,
                )
        devscore = measure(net, inputs, dev)
        sel = devscore["3"]
        score = sel.get("exact", 0) - sum(
            v * (2 if k == "partial" else 4)
            for k, v in sel.items()
            if k.startswith("false") or k == "partial"
        )
        if score > best:
            best = score
            record["best"] = epoch
            save_file(net.state_dict(), str(out / "best.safetensors"))
        record["epochs"].append(
            {
                "epoch": epoch,
                "step": step,
                "loss": round(float(np.mean(loss)), 5),
                "dev": devscore,
                "seconds": round(time.perf_counter() - ts, 2),
            }
        )
        record["state_bytes"] = state_bytes(opt)
        print("epoch", epoch, record["epochs"][-1], flush=True)
        (out / "train.json").write_text(json.dumps(record, indent=2) + "\n")
    export(out / "best.safetensors", out, RAW)
    net = Reader(BASE, out / "q7")
    pred = [(row, net.predict(row.query, row.text)) for _, _, row in dev]
    record["q7"] = {str(c): summarize(pred, c) for c in (0, 3, 6)}
    print(record["q7"], flush=True)
    (out / "train.json").write_text(json.dumps(record, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument(
        "--start", type=Path, default=Path("runs/qreader/15/best.safetensors")
    )
    p.add_argument("--seed", type=int, default=7492)
    p.add_argument("--n", type=int, default=30000)
    p.add_argument("--dev", type=int, default=1500)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--optim", choices=["shira", "adam", "packed"], default="shira")
    p.add_argument("--lr", type=float, default=4.5e-5)
    p.add_argument("--pair", type=float, default=0.12)
    train(p.parse_args())


if __name__ == "__main__":
    main()
