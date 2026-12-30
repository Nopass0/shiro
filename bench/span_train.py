"""Fine-tune a three-layer extractive reader, reusing the deployed int8 word table."""

from __future__ import annotations

import argparse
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

from bench.span_data import overlap, parts, training
from shira.optim import ShiraStep, state_bytes
from shira.span_reader import WINDOW, arrays, rank, tokenizer, windows

D = 312
H = 12
FF = 600


class Block(nn.Module):
    def __init__(self, weights, index):
        super().__init__()
        prefix = f"encoder.layer.{index}."

        def fill(module, name):
            with torch.no_grad():
                for key, param in module.named_parameters():
                    param.copy_(weights[prefix + name + "." + key])
            return module

        self.qkv = nn.Linear(D, 3 * D)
        with torch.no_grad():
            for key, param in self.qkv.named_parameters():
                param.copy_(
                    torch.cat(
                        [
                            weights[f"{prefix}attention.self.{name}.{key}"]
                            for name in ("query", "key", "value")
                        ]
                    )
                )
        self.out = fill(nn.Linear(D, D), "attention.output.dense")
        self.norm = fill(nn.LayerNorm(D, eps=1e-12), "attention.output.LayerNorm")
        self.up = fill(nn.Linear(D, FF), "intermediate.dense")
        self.down = fill(nn.Linear(FF, D), "output.dense")
        self.norm2 = fill(nn.LayerNorm(D, eps=1e-12), "output.LayerNorm")
        self.drop = nn.Dropout(0.08)

    def forward(self, x, bias):
        n, t, _ = x.shape
        q, k, v = self.qkv(x).view(n, t, 3, H, D // H).permute(2, 0, 3, 1, 4).unbind(0)
        if torch.onnx.is_in_onnx_export():
            # Explicit primitives for older CPU versions of ONNX Runtime.
            scores = torch.matmul(q, k.transpose(-1, -2)) * (D // H) ** -0.5 + bias
            y = torch.matmul(scores.softmax(-1), v)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        y = y.transpose(1, 2).reshape(n, t, D)
        x = self.norm(x + self.drop(self.out(y)))
        return self.norm2(x + self.drop(self.down(F.gelu(self.up(x)))))


class SpanNet(nn.Module):
    def __init__(self, folder, adapter=False, weights=None):
        super().__init__()
        if weights is None:
            weights = load_file(str(folder / "model.safetensors"), device="cpu")
        self.adapter = nn.Linear(D, D) if adapter else nn.Identity()
        self.position = nn.Parameter(
            weights["embeddings.position_embeddings.weight"][:WINDOW].clone()
        )
        self.segment = nn.Embedding.from_pretrained(
            weights["embeddings.token_type_embeddings.weight"].clone(), freeze=False
        )
        self.norm = nn.LayerNorm(D, eps=1e-12)
        self.norm.load_state_dict(
            {key: weights["embeddings.LayerNorm." + key] for key in ("weight", "bias")}
        )
        self.blocks = nn.ModuleList([Block(weights, index) for index in range(3)])
        self.drop = nn.Dropout(0.08)
        self.head = nn.Linear(D, 2)
        nn.init.normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, x, segment, mask):
        x = self.adapter(x)
        text = self.segment(segment)
        x = self.drop(self.norm(x + self.position[None, : x.shape[1]] + text))
        bias = (mask[:, None, None, :] - 1) * 10000.0
        for layer in self.blocks:
            x = layer(x, bias)
        allowed = torch.cat([mask[:, :1], segment[:, 1:].float()], dim=1)
        return self.head(self.drop(x)) + (allowed[:, :, None] - 1) * 10000.0


class Inputs:
    def __init__(self, path):
        self.tok = tokenizer(path / "ru_tokens.json")
        self.table = np.load(path / "ru_table.npy", mmap_mode="r", allow_pickle=False)
        self.scale = np.load(path / "ru_scale.npy", mmap_mode="r", allow_pickle=False)

    def batch(self, requests):
        ids, seg = arrays(requests)
        x = self.table[ids].astype(np.float32) * self.scale[ids]
        return tuple(
            torch.from_numpy(m) for m in [x, seg, (ids != 0).astype(np.float32)]
        )


def make_batches(rows, size, seed):
    rng = random.Random(seed)
    order = list(rows)
    rng.shuffle(order)
    order.sort(key=lambda kv: len(kv[0].ids))
    groups = [order[n : n + size] for n in range(0, len(order), size)]
    rng.shuffle(groups)
    return groups


@torch.inference_mode()
def measure(model, inputs, dev, abstain=False):
    model.eval()
    data = [windows(inputs.tok, item.question, item.context) for item in dev]
    pending = sorted(
        [row for rows in data for row in rows], key=lambda row: len(row.ids)
    )
    pred = {}
    for i in range(0, len(pending), 24):
        group = pending[i : i + 24]
        result = model(*inputs.batch(group)).numpy()
        for r, z in zip(group, result, strict=True):
            pred[id(r)] = z
    tokens = []
    for entry, rows in zip(dev, data, strict=True):
        result = rank(entry.context, rows, [pred[id(r)] for r in rows])
        phrase = (
            result.quote(entry.context)
            if result and (not abstain or result.score > 0)
            else ""
        )
        em, f1 = overlap(phrase, entry.expected())
        tokens.append((em, f1, float(result is not None and result.score > 0)))
    return {
        k: round(float(v), 5)
        for k, v in zip(
            ("exact", "f1", "answered"), np.mean(tokens, axis=0), strict=True
        )
    }


def optimizer(net, mode, rate):
    head = list(net.head.parameters())
    other = [p for name, p in net.named_parameters() if not name.startswith("head.")]
    groups = [{"params": other, "lr": rate}, {"params": head, "lr": rate * 8}]
    if mode == "shira":
        return ShiraStep(groups, lr=rate, weight_decay=0.01)
    if mode == "adam":
        return torch.optim.AdamW(groups, betas=(0.9, 0.999), weight_decay=0.01)
    if mode == "packed":
        from shira.packed_step import PackedStep

        return PackedStep(groups, lr=rate, weight_decay=0.01)
    raise ValueError(mode)


def fit(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    inputs = Inputs(args.base)
    tr, dev = parts(args.raw, args.online)
    if args.limit:
        tr = tr[: args.limit]
        dev = dev[:100]
    if args.notes < 0 or args.notes and not args.scope_only:
        raise ValueError("extra notes require scoped training")
    if args.scope_only:
        if args.crossed or not args.office or args.limit:
            raise ValueError("scope-only training requires a clean office-only split")
        tr = []
    if args.crossed:
        from bench.span_aug import negative_examples

        tr += negative_examples(tr, args.crossed, args.seed)
    if args.office:
        from bench.span_office import generate

        records = generate("train", args.office)
        if args.scope_only:
            from bench.span_scoped import focus

            records = focus(records)
            dev = focus(generate("dev", 500))
        tr += records
    if args.notes:
        from bench.span_events import make

        tr += make(args.notes)
        dev += make(405, dev=True)
    twin_count = getattr(args, "twin", 0)
    penalty = getattr(args, "pair_loss", 0.0)
    if not 0 <= penalty <= 1 or penalty and not twin_count:
        raise ValueError("expected 0 <= pair-loss <= 1 with paired training")
    if args.short and not twin_count:
        from bench.short_notes import generate as memos

        if args.notes or args.scope_only or args.office or args.limit:
            raise ValueError("memo training expects only base replay")
        if args.short < 0 or not 0 <= args.replay <= len(tr):
            raise ValueError("invalid number of memos or replay items")
        tr = memos(args.short) + random.Random(args.seed).sample(tr, args.replay)
        dev = memos(810, dev=True)
    if twin_count:
        from bench.memo_loss import batches, objective, samples

        if args.limit or args.notes or args.office or args.scope_only or args.batch % 2:
            raise ValueError("use an even batch and independent memo samples")
        twins, fill, dev = samples(
            tr, inputs.tok, twin_count, args.short, args.replay, args.seed
        )
        size = 2 * len(twins) + len(fill)
        examples = 2 * len(twins) + args.short + args.replay
    else:
        pairs = training(tr, inputs.tok)
        size = len(pairs)
        examples = len(tr)
    state = load_file(str(args.resume)) if args.resume else None
    net = SpanNet(args.src, adapter=state is not None and "adapter.weight" in state)
    if state:
        net.load_state_dict(state)
    del state
    opt = optimizer(net, args.optim, args.lr)
    total = math.ceil(size / args.batch) * args.epochs
    stats = {
        "arguments": {
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if k not in {"base", "src", "raw", "out", "resume"}
        },
        "train": examples,
        "windows": size,
        "dev": len(dev),
        "steps": total,
        "params": sum(x.numel() for x in net.parameters()),
        "metrics": [],
    }
    if args.resume:
        import hashlib

        stats["from_sha256"] = hashlib.sha256(args.resume.read_bytes()).hexdigest()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    initial = time.monotonic()
    step = 0
    best = -1.0
    print("begin", stats, flush=True)
    for epoch in range(args.epochs):
        net.train()
        losses = []
        schedule = (
            batches(twins, fill, args.batch, args.seed + epoch)
            if twin_count
            else ((b, 0) for b in make_batches(pairs, args.batch, args.seed + epoch))
        )
        for batch, matches in schedule:
            step += 1
            scale = min(1.0, step / max(8, int(total * 0.08))) * (
                1.0 - 0.9 * step / total
            )
            for group, ratio in zip(opt.param_groups, [1.0, 8.0], strict=True):
                group["lr"] = args.lr * ratio * scale
            rows, tgt = zip(*batch, strict=True)
            opt.zero_grad(set_to_none=True)
            args_in = inputs.batch(rows)
            logits = net(*args_in)
            target = torch.tensor(tgt)
            loss = (
                objective(logits, target, args_in[1], matches, penalty)
                if twin_count
                else F.cross_entropy(logits, target)
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            losses.append(loss.item())
            if step in {1, 20} or step % 100 == 0:
                print(
                    "step",
                    step,
                    round(time.monotonic() - initial, 2),
                    round(float(np.mean(losses[-100:])), 4),
                    state_bytes(opt),
                    flush=True,
                )
        save_file(net.state_dict(), str(out / "last.safetensors"))
        if args.save_each:
            save_file(net.state_dict(), str(out / f"epoch-{epoch + 1}.safetensors"))
        scores = measure(net, inputs, dev, abstain=bool(twin_count))
        row = {
            "epoch": epoch + 1,
            "steps": step,
            "elapsed": round(time.monotonic() - initial, 3),
            "loss": round(float(np.mean(losses)), 6),
            **scores,
        }
        stats["metrics"].append(row)
        stats["optimizer_bytes"] = state_bytes(opt)
        if scores["f1"] > best:
            best = scores["f1"]
            stats["chosen"] = epoch + 1
            save_file(net.state_dict(), str(out / "best.safetensors"))
        (out / "training.json").write_text(
            json.dumps(stats, indent=2) + "\n", encoding="utf8"
        )
        print(row, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--raw", type=Path, default=Path("data/raw/tydi"))
    p.add_argument("--src", type=Path, default=Path("data/raw/semantic"))
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.0001)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--seed", type=int, default=719)
    p.add_argument("--limit", type=int)
    p.add_argument("--office", type=int, default=0)
    p.add_argument("--crossed", type=int, default=0)
    p.add_argument("--scope-only", action="store_true")
    p.add_argument("--notes", type=int, default=0)
    p.add_argument("--short", type=int, default=0)
    p.add_argument("--replay", type=int, default=0)
    p.add_argument("--twin", type=int, default=0)
    p.add_argument("--pair-loss", type=float, default=0.0)
    p.add_argument("--optim", choices=("adam", "shira", "packed"), default="shira")
    p.add_argument("--resume", type=Path)
    p.add_argument("--online", action="store_true")
    p.add_argument("--save-each", action="store_true")
    fit(p.parse_args())
