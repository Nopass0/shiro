"""Train a 3-layer Russian text encoder on whole situations and noisy transitions."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import hashlib
import math
import time

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from .dialogue_scenes import make, manifest
from .recollect_train import Model as ReaderModel, Inputs as ReaderInputs, order
from .span_train import optimizer, D
from shira.optim import state_bytes
from shira.reply_tokens import TAGS, TOPICS


class Inputs(ReaderInputs):
    def batch(self, b):
        return super().batch([row[:3] for row in b])


class Response(ReaderModel):
    def __init__(self, layers=3, history=False):
        super().__init__(layers)
        self.head = nn.Linear(D, len(TAGS) + 2)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

        if history:
            self.history = nn.Embedding(len(TOPICS) + 1, D)
            nn.init.normal_(self.history.weight, std=0.044)
        else:
            self.history = None

    def forward(self, x, mask, prior=None):
        if self.history is not None:
            # Blend one small learned state into CLS. There is no past text
            # sequence, growing cache or second pass through the language model.
            h = self.history(prior).unsqueeze(1)
            x = torch.cat([x[:, :1] + h, x[:, 1:]], dim=1)
        x = self.drop(self.norm(x + self.position[None, : x.size(1)]))
        bias = (mask[:, None, None, :] - 1.0) * 10000
        for block in self.blocks:
            x = block(x, bias)
        # Mean over valid tokens preserves evidence from the middle of longer
        # utterances. Last two logits encode relevance and a likely continuation.
        x = (x * mask[:, :, None]).sum(1) / mask.sum(1, True).clamp_min(1.0)
        return self.head(self.drop(x))


def arguments(b, x, mask):
    if len(b[0]) == 3:
        return (x, mask)
    return (x, mask, torch.tensor([row[3] + 1 for row in b], dtype=torch.long))


def prepare(rows, inputs):
    out = {"train": [], "validation": []}
    for part, src, t, q in rows:
        ids = inputs.tok.encode(q).ids
        if not (2 < len(ids) <= 54):
            continue
        source, _, index = src.partition("/")
        key = (np.array(ids, dtype=np.int32), TAGS.index(t), source)
        out[part].append(key + (int(index),) if index else key)
    return out


def metrics(logits, vals):
    gold = np.array([x[1] for x in vals])
    src = np.array([x[2] for x in vals])
    z = logits[:, : len(TAGS)].astype(np.float64)
    pos = z[:, :-1].argmax(1)
    selected = z[np.arange(len(z)), pos]
    margin = selected - z[:, -1]
    prob = 1.0 / np.exp(z - selected[:, None]).sum(1)
    checks = {}
    counts = {}
    for name, g in [
        ("short", src == "own"),
        ("long", src == "scene"),
        ("linked", src == "link"),
        ("external", ~np.isin(src, ["own", "scene", "link"])),
    ]:
        yes = g & (gold != len(TAGS) - 1)
        no = g & ~yes
        counts[name] = [int(yes.sum()), int(no.sum()), int((yes & (pos == gold)).sum())]
        row = {}
        for q in (0.18, 0.35, 0.5, 0.7, 0.85):
            a = (prob >= q) & (margin >= np.log(q / (1 - q)))
            row[str(q)] = [
                int((yes & a & (pos == gold)).sum()),
                int((yes & a & (pos != gold)).sum()),
                int((no & a).sum()),
            ]
        checks[name] = row
    return dict(counts=counts, checks=checks)


def evaluate(net, data, inputs):
    preds = []
    orig = []
    with torch.no_grad():
        for b in order(data, 64, 1417):
            x, mask, _ = inputs.batch(b)
            preds.append(net(*arguments(b, x, mask)).numpy())
            orig += b
    return metrics(np.concatenate(preds), orig)


def quality(result):
    total = 0.0
    for k, w in [("short", 1.0), ("long", 2.0), ("linked", 0.60), ("external", 0.34)]:
        for q in ("0.35", "0.5", "0.7"):
            good, bad, wrong = result["checks"][k][q]
            total += w * (good - 1.1 * bad - wrong)
    return round(total, 3)


def train(args):
    root = args.root
    root.mkdir(exist_ok=True, parents=True)
    t0 = time.monotonic()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rows = make(n=args.many)
    if args.context or args.without_prior:
        from .dialogue_thread import augment

        rows = augment(rows)
        if args.without_prior:
            rows = [(a, b.split("/")[0], c, d) for a, b, c, d in rows]
    inp = Inputs()
    subsets = prepare(rows, inp)
    net = Response(args.layers, args.context)
    if args.start:
        missing, unexpected = net.load_state_dict(
            load_file(str(args.start)), strict=False
        )
        assert (
            not missing or args.context and missing == ["history.weight"]
        ) and not unexpected
    opt = optimizer(net, args.optim, args.lr)
    meta = dict(
        args={
            **vars(args),
            "root": str(root),
            "start": str(args.start) if args.start else None,
        },
        params=sum(p.numel() for p in net.parameters()),
        data=manifest(rows),
        train=len(subsets["train"]),
        dev=len(subsets["validation"]),
        history=[],
    )
    (root / "cases.json").write_text(json.dumps(rows, ensure_ascii=False), "utf8")
    print(
        "start",
        meta["params"],
        meta["train"],
        meta["dev"],
        meta["data"]["hash"],
        flush=True,
    )
    total = args.epochs * math.ceil(meta["train"] / args.batch)
    step = 0
    best = -1e6
    for e in range(args.epochs):
        net.train()
        batches = order(subsets["train"], args.batch, args.seed + e)
        loss_sum = []
        for b in batches:
            step += 1
            x, mask, y = inp.batch(b)
            for g, multiplier in zip(opt.param_groups, [1.0, 8.0]):
                g["lr"] = (
                    args.lr
                    * multiplier
                    * min(1.0, 0.2 + step / 90)
                    * (0.16 + 0.84 * (0.5 + 0.5 * math.cos(math.pi * step / total)))
                )
            yhat = net(*arguments(b, x, mask))
            target = (y != len(TAGS) - 1).float()
            follow = (y >= len(TOPICS)).float() * target
            lexical = F.cross_entropy(
                yhat[:, : len(TAGS)], y, reduction="none", label_smoothing=0.012
            )
            meta_loss = F.binary_cross_entropy_with_logits(
                yhat[:, len(TAGS) :], torch.stack([target, follow], 1), reduction="none"
            ).mean(1)
            loss = (lexical * (0.58 + 0.42 * target) + 0.45 * meta_loss).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.05)
            opt.step()
            loss_sum.append(float(loss.detach()))
            if step == 1 or step % 100 == 0:
                print(
                    "step",
                    step,
                    "of",
                    total,
                    "loss",
                    round(float(np.mean(loss_sum[-100:])), 4),
                    "seconds",
                    round(time.monotonic() - t0, 1),
                    flush=True,
                )
        report = evaluate(net.eval(), subsets["validation"], inp)
        score = quality(report)
        meta["history"].append(
            dict(
                step=step,
                loss=float(np.mean(loss_sum)),
                score=score,
                dev=report,
                seconds=round(time.monotonic() - t0, 2),
            )
        )
        if score > best:
            best = score
            meta["best"] = e + 1
            save_file(net.state_dict(), str(root / "best.safetensors"))
        meta["state"] = state_bytes(opt)
        (root / "training.json").write_text(
            json.dumps(meta, indent=1, ensure_ascii=False) + "\n", "utf8"
        )
        print(
            "epoch",
            e + 1,
            score,
            report["counts"],
            [q["0.5"] for q in report["checks"].values()],
            flush=True,
        )
    export(root)


def export(root):
    from .span_export import compress
    from shira.ocr import session

    torch.set_num_threads(1)
    meta = json.loads((root / "training.json").read_text())
    n = meta["args"]["layers"]
    context = meta["args"].get("context", False)
    net = Response(n, context)
    net.load_state_dict(load_file(str(root / "best.safetensors")))
    net.eval()
    inp = Inputs()
    data = prepare(json.loads((root / "cases.json").read_text()), inp)["validation"]
    x, m, _ = inp.batch(data[:8])
    tmp = root / "fp32.onnx"
    dest = root / "situations.onnx"
    torch.onnx.export(
        net,
        arguments(data[:8], x, m),
        str(tmp),
        input_names=["x", "mask"] + (["prior"] if context else []),
        output_names=["scores"],
        opset_version=17,
        dynamo=False,
        dynamic_axes={
            "x": {0: "n", 1: "l"},
            "mask": {0: "n", 1: "l"},
            "scores": {0: "n"},
            **({"prior": {0: "n"}} if context else {}),
        },
    )
    # A 2-D classification head can be emitted as Gemm instead of MatMul.
    import onnx

    graph = onnx.load(tmp).graph
    initial = {w.name for w in graph.initializer}
    count = sum(n.op_type == "MatMul" and n.input[1] in initial for n in graph.node)
    if count not in {4 * n, 4 * n + 1}:
        raise RuntimeError("unexpected number of projections")
    compress(tmp, dest, count)
    ort = session(dest, 1)
    raw = []
    truth = []
    maximum = 0.0
    for batch in order(data, 32, 1417):
        x, m, y = inp.batch(batch)
        values = arguments(batch, x, m)
        guess = ort.run(
            None,
            {a.name: v.numpy() for a, v in zip(ort.get_inputs(), values, strict=True)},
        )[0]
        if not np.isfinite(guess).all():
            raise RuntimeError("non-finite scores")
        maximum = max(maximum, float(abs(guess - net(*values).detach().numpy()).max()))
        raw.append(guess)
        truth.extend(batch)
    meta["export"] = dict(
        file=dest.name,
        bytes=dest.stat().st_size,
        sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
        q7=metrics(np.concatenate(raw), truth),
        max_error=maximum,
    )
    print(meta["export"], flush=True)
    (root / "training.json").write_text(
        json.dumps(meta, indent=1, ensure_ascii=False) + "\n", "utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--many", type=int, default=315)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch", type=int, default=40)
    p.add_argument("--lr", type=float, default=0.000114)
    p.add_argument("--optim", choices=["adam", "shira"], default="shira")
    p.add_argument("--seed", type=int, default=23240)
    p.add_argument("--start", type=Path)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--context", action="store_true")
    mode.add_argument("--without-prior", action="store_true")
    p.add_argument("--export", action="store_true")
    args = p.parse_args()
    if args.export:
        export(args.root)
    else:
        train(args)
