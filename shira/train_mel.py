"""Train a single-speaker parallel mel prior and conditional flow from scratch."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

from scripts.speech_shards import restore, unfold
from shira.mel import PERFORMANCES, delivery_code, letters, stretch, style_target
from shira.mel_model import Voice, load
from shira.optim import optimizer


def batches(sources, device, limit=0, acting=False, studio_copies=1):
    """Sample direct performances more often, without multiplying validation rows."""
    if not 1 <= studio_copies <= 96:
        raise ValueError("studio copies must be in [1, 96]")
    seen = set()
    partitions = {}
    sets = {"valid": [], "train": []}
    digests = {}
    for root in sources:
        for file in sorted(root.glob("mel*.npz")):
            digests[root.name + "/" + file.name] = hashlib.sha256(
                file.read_bytes()
            ).hexdigest()
            for r in unfold(file):
                key = "".join(c for c in r["stress"] if c.isalpha()).replace("ё", "е")
                split = partitions.setdefault(key, r["split"])
                studio = root.name == "direct"
                kind = root.name[4:] if root.name.startswith("perf") else ""
                if studio:
                    kind = r["delivery"]
                if kind and kind not in PERFORMANCES:
                    raise ValueError("unknown performance")
                pair = (key, kind if acting else "")
                if pair not in seen:
                    copies = studio_copies if studio and split == "train" else 1
                    sets[split].extend([dict(r, delivery=kind)] * copies)
                    seen.add(pair)
            if limit and len(seen) >= limit:
                break
    buckets = {}
    for split, rows in sets.items():
        if not rows:
            raise ValueError("no " + split + " data")
        groups = {}
        for row in rows:
            length = ((len(row["mel"]) + 95) // 96) * 96
            groups.setdefault(length, []).append(row)
        buckets[split] = []
        for n, rs in sorted(groups.items()):
            b = len(rs)
            p = ((max(len(r["stress"].replace("+", "")) for r in rs) + 7) // 8) * 8
            ids = np.zeros((b, p), np.int64)
            hints = np.zeros((b, p, 12), np.float32)
            style = np.zeros((b, 10 if acting else 4), np.float32)
            durations = np.zeros((b, p), np.float32)
            valid = np.zeros((b, p, 1), np.float32)
            indices = np.zeros((b, n), np.int64)
            phase = np.zeros((b, n, 8), np.float32)
            mask = np.zeros((b, n, 1), np.float32)
            mel = np.zeros((b, n, 100), np.float16)
            for j, r in enumerate(rs):
                a, h, d = letters(r["stress"], r["dur"])
                i, s = stretch(d)
                y = restore(r["mel"])
                k, m = len(a), len(y)
                ids[j, :k] = a
                hints[j, :k] = h
                style[j, :4] = style_target(y, h)
                if acting:
                    style[j, 4:] = delivery_code(r["delivery"])
                durations[j, :k] = np.log1p(d.astype(np.float32)) - 2
                valid[j, :k] = 1
                indices[j, :m] = i
                phase[j, :m] = s
                mask[j, :m] = 1
                mel[j, :m] = (y + 2) * 0.5
            data = [
                ids,
                hints,
                style,
                durations,
                valid,
                indices,
                phase,
                mask,
                mel.reshape(b, n // 2, 200),
            ]
            buckets[split].append(tuple(torch.from_numpy(a).to(device) for a in data))
    return buckets, digests


def loss(model, batch, gen, device, training=False, pitch_basis=None, teaching=0.0):
    ids, hints, style, durations, valid, indices, phase, mask, mel = batch
    mel = mel.float()
    b = len(ids)
    if training:
        style = style + 0.10 * torch.randn(style.shape, generator=gen, device=device)
    t = (
        torch.arange(b, device=device, dtype=torch.float32)
        + torch.rand((), generator=gen, device=device)
    ) / b
    t = t.reshape(b, 1, 1)
    noise = torch.randn(mel.shape, generator=gen, device=device)
    curves = None
    if pitch_basis is not None:
        from .intonation import hints as target

        y = target(mel, mask, pitch_basis)
        blend = (
            torch.rand((b, 1, 1), generator=gen, device=device) * teaching
            if training
            else 0.0
        )
        curves = y, blend
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        d, guess, v, *extra = model(
            ids,
            hints,
            style,
            durations,
            valid,
            indices,
            phase,
            mask,
            mel,
            t,
            noise,
            curves,
        )
    delta = (d.float() - durations) * valid.squeeze(-1)
    pred_ms = (
        torch.exp((d.float() + 2).clamp(-1, 5)) - torch.exp(durations + 2)
    ) * valid.squeeze(-1)
    clock = (pred_ms.sum(1) / mask.sum((1, 2))).abs().mean()
    timing = delta.square().sum() / valid.sum()
    prior = ((guess.float() - mel).abs().reshape(b, -1, 100) * mask).sum() / (
        100 * mask.sum()
    )
    diff = v.float() if model.config["residual"] else v.float() + noise - mel
    flow = (diff.square().reshape(b, -1, 100) * mask).sum() / (100 * mask.sum())
    total = flow + 0.55 * prior + 0.55 * timing + 0.18 * clock
    if curves is not None:
        difference = extra[0] - y
        active = mask[:, ::2]
        term = (difference.abs() * active).sum() / (active.sum() * 4)
        shape = (difference.diff(dim=1).abs() * active[:, 1:]).sum() / (
            active[:, 1:].sum() * 4
        )
        total = total + 0.18 * term + 0.05 * shape
        return torch.stack([total, flow, prior, timing, clock, term, shape])
    return torch.stack([total, flow, prior, timing, clock])


def epoch(data, bs, gen, shuffle):
    chunks = []
    for g in data:
        n = len(g[0])
        ix = gen.permutation(n) if shuffle else np.arange(n)
        for i in range(0, n, bs):
            j = ix[i : i + bs]
            if shuffle and len(j) < bs:
                j = np.concatenate([j, gen.integers(n, size=bs - len(j))])
            chunks.append((g, j))
    if shuffle:
        gen.shuffle(chunks)
    for g, j in chunks:
        i = torch.from_numpy(j).to(g[0].device)
        yield tuple(x.index_select(0, i) for x in g)


def train(a):
    device = a.device
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    torch.set_float32_matmul_precision("high")
    gen = torch.Generator(device=device).manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    net = (
        (load(a.init) if a.init else Voice(a.width, a.depth, a.residual))
        .train()
        .to(device)
    )
    if a.acting:
        net.add_delivery()
    if a.melody:
        net.add_melody()
        net.to(device)
    from .intonation import basis

    pitch = basis(device) if net.config.get("melody") else None
    data, digests = batches(
        a.source, device, a.limit, net.config.get("acting", False), a.studio_copies
    )
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    params = list(net.parameters())
    avg = list(ema.parameters())
    opt = (
        torch.optim.AdamW(
            params,
            lr=a.lr,
            betas=(0.9, 0.98),
            weight_decay=0.01,
            fused=device == "cuda",
        )
        if a.optimizer == "adamw"
        else optimizer(a.optimizer, params, a.lr)
    )
    count = sum(x.numel() for x in params)
    sizes = {k: sum(len(g[0]) for g in groups) for k, groups in data.items()}
    print("loaded", round(time.monotonic() - start, 2), count, sizes, flush=True)
    it = iter(())
    losses = []
    scores = []
    best = math.inf
    stats = {
        "config": vars(a),
        "sizes": sizes,
        "parameters": count,
        "shards": digests,
        "scores": scores,
    }
    for step in range(a.steps + 1):
        if step:
            batch = next(it, None)
            if batch is None:
                it = epoch(data["train"], a.batch, rng, True)
                batch = next(it)
            lr = (
                a.lr
                * min(step / a.warmup, 1)
                * (0.1 + 0.9 * math.cos(math.pi * step / (2 * a.steps)) ** 2)
            )
            for group in opt.param_groups:
                group["lr"] = lr
            opt.zero_grad(set_to_none=True)
            metrics = loss(
                net,
                batch,
                gen,
                device,
                True,
                pitch,
                max(0.0, min(1.0, (1.0 - step / a.steps) * 2.0 - 0.4)),
            )
            metrics[0].backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(avg, params, max(a.ema, 2 / (step + 1)))
            losses.append(metrics.detach())
        if step % a.every and step not in a.keep and step != a.steps:
            continue
        testgen = torch.Generator(device=device).manual_seed(245)
        with torch.inference_mode():
            test = (
                torch.stack(
                    [
                        len(b[0]) * loss(ema, b, testgen, device, pitch_basis=pitch)
                        for b in epoch(data["valid"], a.batch, rng, False)
                    ]
                ).sum(0)
                / sizes["valid"]
            )
            values = test.tolist()
        if not math.isfinite(values[0]):
            raise FloatingPointError("non-finite validation")
        score = {
            "step": step,
            "valid": values,
            "fit": torch.stack(losses).mean(0).tolist() if losses else None,
            "wall": round(time.monotonic() - start, 3),
        }
        losses.clear()
        scores.append(score)
        print("step", step, [round(v, 5) for v in values], score["wall"], flush=True)
        files = []
        if step and values[0] < best:
            best = values[0]
            stats["best"] = step
            files.append("best")
        if step in a.keep:
            files.append(f"step{step}")
        if files:
            tensors = {
                k: t.detach().cpu().half().contiguous()
                for k, t in ema.state_dict().items()
            }
            for name in files:
                tmp = out / "save.tmp"
                save_file(
                    tensors,
                    tmp,
                    metadata={"config": json.dumps(net.config), "step": str(step)},
                )
                tmp.replace(out / (name + ".safetensors"))
        (out / "log.tmp").write_text(json.dumps(stats, default=str, indent=2))
        (out / "log.tmp").replace(out / "report.json")
    print("best", stats["best"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "--source",
        type=Path,
        nargs="+",
        default=[Path("runs/shards"), Path("runs/names")],
    )
    p.add_argument("--out", type=Path, default=Path("runs/mel1"))
    p.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--steps", type=int, default=18000)
    p.add_argument("--every", type=int, default=500)
    p.add_argument("--batch", type=int, default=24)
    p.add_argument("--width", type=int, default=192)
    p.add_argument("--depth", type=int, default=10)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=5263)
    p.add_argument("--lr", type=float, default=0.00065)
    p.add_argument("--warmup", type=int, default=600)
    p.add_argument("--ema", type=float, default=0.015)
    p.add_argument(
        "--optimizer", choices=["adamw", "shira", "unprojected"], default="adamw"
    )
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--init", type=Path)
    p.add_argument("--studio-copies", type=int, default=1)
    p.add_argument("--acting", action="store_true")
    p.add_argument("--melody", action="store_true")
    p.add_argument("--residual", action="store_true")
    p.add_argument("--keep", type=int, nargs="*", default=[])
    train(p.parse_args())


if __name__ == "__main__":
    main()
