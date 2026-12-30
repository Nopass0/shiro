"""Train and compress a one-turn multi-head entity, update and evidence reader."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from bench.recollect_data import make
from bench.span_train import Block, D, optimizer
from shira.language import clean
from shira.optim import state_bytes
from shira.recollect import (
    FIELDS,
    MAX_TOKENS,
    MODEL,
    MODES,
    NAMES,
    indices,
    read_input,
)
from shira.span_reader import tokenizer

BASE = Path(".local/models")
RAW = Path("data/raw/semantic")
SEED = 14011


class Model(nn.Module):
    def __init__(self, layers=3):
        super().__init__()
        weights = load_file(str(RAW / "model.safetensors"))
        self.position = nn.Parameter(
            (
                weights["embeddings.position_embeddings.weight"][:MAX_TOKENS]
                + weights["embeddings.token_type_embeddings.weight"][:1]
            ).clone()
        )
        self.norm = nn.LayerNorm(D, eps=1e-12)
        self.norm.load_state_dict(
            {key: weights["embeddings.LayerNorm." + key] for key in ("weight", "bias")}
        )
        self.blocks = nn.ModuleList([Block(weights, i) for i in range(layers)])
        self.head = nn.Linear(D, FIELDS)
        self.drop = nn.Dropout(0.12)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, mask):
        x = self.drop(self.norm(x + self.position[None, : x.size(1)]))
        bias = (mask[:, None, None, :] - 1.0) * 10000
        for block in self.blocks:
            x = block(x, bias)
        return self.head(self.drop(x)) + (mask[:, :, None] - 1.0) * 10000


def prepare(rows, tok, seen=None):
    data = []
    for row in rows:
        body, kind, mode, subject, value = row
        if seen is not None and clean(body) in seen:
            continue
        encoded = read_input(tok, body)
        if not encoded:
            continue
        s = indices(encoded, subject, body)
        v = indices(encoded, value, body)
        if s and v:
            target = (NAMES.index(kind), MODES.index(mode), *s, *v)
            data.append((np.array(encoded.ids, np.int32), target, row))
    return data


class Inputs:
    def __init__(self):
        self.table = np.load(BASE / "ru_table.npy", allow_pickle=False, mmap_mode="r")
        self.scale = np.load(BASE / "ru_scale.npy", allow_pickle=False, mmap_mode="r")
        self.tok = tokenizer(BASE / "ru_tokens.json")

    def batch(self, b):
        n = max(len(row[0]) for row in b)
        ids = np.zeros([len(b), n], np.int32)
        for k, (data, _, _) in enumerate(b):
            ids[k, : len(data)] = data
        x = self.table[ids].astype(np.float32) * self.scale[ids]
        return (
            torch.from_numpy(x),
            torch.from_numpy((ids != 0).astype(np.float32)),
            torch.tensor([t for _, t, _ in b]),
        )


def order(rows, b, seed):
    order = list(rows)
    rng = random.Random(seed)
    rng.shuffle(order)
    out = []
    for idx in range(0, len(rows), 24 * b):
        group = sorted(order[idx : idx + 24 * b], key=lambda r: len(r[0]))
        out.extend(group[i : i + b] for i in range(0, len(group), b))
    rng.shuffle(out)
    return out


def heads(output):
    return [
        output[:, 0, : len(NAMES)],
        output[:, 0, len(NAMES) : -4],
        *output[:, :, -4:].unbind(-1),
    ]


def losses(output, labels, soft=0.0):
    sub = heads(output)
    ce = [
        F.cross_entropy(
            logits, t, label_smoothing=soft if i < 2 else 0.0, reduction="none"
        )
        for i, (logits, t) in enumerate(zip(sub, labels.T))
    ]
    positive = (labels[:, 0] != 0).float()
    tell = (labels[:, 1] == MODES.index("tell")).float()
    return (
        ce[0]
        + ce[1]
        + (0.15 + 0.35 * positive) * (ce[2] + ce[3])
        + (0.08 + 0.42 * tell) * (ce[4] + ce[5])
    ).mean()


@torch.inference_mode()
def score(model, inputs, data):
    z = []
    for group in order(data, 32, SEED):
        x, mask, t = inputs.batch(group)
        y = model(x, mask)
        labels = torch.stack([k.argmax(-1) for k in heads(y)], 1)
        z.extend(torch.cat((t, labels), dim=1).tolist())
    z = np.array(z)
    yes = z[:, 0] != 0
    correct = z[:, :6] == z[:, 6:]
    exact = int(np.sum(correct[yes].all(1)))
    wrong = int(((~yes) & (z[:, 6] != 0) & (z[:, 7] != 0)).sum())
    return {
        "true": int(yes.sum()),
        "distractors": int((~yes).sum()),
        "exact": exact,
        "false": wrong,
        "kind": int(correct[yes, 0].sum()),
        "mode": int(correct[yes, 1].sum()),
        "subject": int(correct[yes, 2:4].all(1).sum()),
        "value": int(correct[yes, 4:].all(1).sum()),
    }


def digest(data):
    return hashlib.sha256(
        json.dumps([r[2] for r in data], ensure_ascii=False).encode()
    ).hexdigest()


def sets(a):
    inputs = Inputs()
    data = prepare(make(0, a.n, a.controls, SEED), inputs.tok)
    if getattr(a, "extra", 0):
        from bench.recollect_extra import extras

        data.extend(
            prepare(extras(a.extra), inputs.tok, {clean(r[2][0]) for r in data})
        )
    val = prepare(
        make(1, 2019, 1600, SEED + 1), inputs.tok, {clean(r[2][0]) for r in data}
    )
    return inputs, data, val


def train(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    a.work.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    inputs, data, val = sets(a)
    model = Model(a.layers)
    opt = optimizer(model, a.optim, a.lr)
    show = {
        "args": {**vars(a), "work": str(a.work)},
        "weights": sum(i.numel() for i in model.parameters()),
        "train": len(data),
        "dev": len(val),
        "train_sha": digest(data),
        "dev_sha": digest(val),
        "epochs": [],
    }
    print(show, flush=True)
    steps = math.ceil(len(data) / a.batch) * a.epochs
    itr = 0
    peak = -math.inf
    for k in range(a.epochs):
        model.train()
        loss = []
        t = time.perf_counter()
        for b in order(data, a.batch, k + a.seed):
            itr += 1
            scale = min(1, itr / max(24, steps * 0.06)) * (1 - 0.85 * itr / steps)
            for group, ratio in zip(opt.param_groups, (1.0, 7.0), strict=True):
                group["lr"] = a.lr * scale * ratio
            x, mask, y = inputs.batch(b)
            opt.zero_grad(set_to_none=True)
            cost = losses(model(x, mask), y, soft=a.smooth)
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss.append(float(cost.detach()))
            if itr % 125 == 0 or itr in (5, 20):
                print(
                    k + 1,
                    itr,
                    round(np.mean(loss[-72:]), 4),
                    round(time.perf_counter() - t, 2),
                    flush=True,
                )
        dev = score(model.eval(), inputs, val)
        key = dev["exact"] - 2 * dev["false"]
        if key > peak:
            peak = key
            show["best"] = k + 1
            save_file(model.state_dict(), str(a.work / "best.safetensors"))
        stat = {
            "epoch": k + 1,
            "steps": itr,
            "mean_loss": round(float(np.mean(loss)), 6),
            "first64": round(float(np.mean(loss[:64])), 6),
            "last64": round(float(np.mean(loss[-64:])), 6),
            "seconds": round(time.perf_counter() - t, 2),
            "dev": dev,
        }
        show["epochs"].append(stat)
        show["total_seconds"] = round(time.perf_counter() - t0, 2)
        show["optim_bytes"] = state_bytes(opt)
        (a.work / "training.json").write_text(json.dumps(show, indent=2) + "\n")
        print(stat, flush=True)
    export(a.work)


def export(work):
    from bench.span_export import compress
    from shira.ocr import session

    opt = json.loads((work / "training.json").read_text())["args"]
    net = Model(opt["layers"]).eval()
    net.load_state_dict(load_file(str(work / "best.safetensors")))
    x = torch.randn(2, 12, D) * 0.03
    mask = torch.ones(2, 12)
    mask[0, -3:] = 0
    tmp = work / "read.onnx"
    torch.onnx.export(
        net,
        (x, mask),
        str(tmp),
        input_names=["x", "mask"],
        output_names=["y"],
        opset_version=17,
        dynamo=False,
        dynamic_axes={k: {0: "n", 1: "t"} for k in ("x", "mask", "y")},
    )
    compress(tmp, work / MODEL, 4 * opt["layers"] + 1)
    check = session(work / MODEL, 1)
    y = check.run(None, {"x": x.numpy(), "mask": mask.numpy()})[0]
    assert np.isfinite(y).all() and np.max(abs(y - net(x, mask).detach().numpy())) < 1.0
    tmp.unlink()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("work", type=Path)
    p.add_argument("--n", type=int, default=21400)
    p.add_argument("--extra", type=int, default=0)
    p.add_argument("--controls", type=int, default=7800)
    p.add_argument("--batch", type=int, default=40)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.00012)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--layers", type=int, default=3, choices=(1, 2, 3))
    p.add_argument("--optim", choices=["shira", "adam", "packed"], default="shira")
    p.add_argument("--smooth", type=float, default=0.0)
    p.add_argument("--export", action="store_true")
    a = p.parse_args()
    if a.export:
        export(a.work)
    else:
        train(a)


if __name__ == "__main__":
    main()
