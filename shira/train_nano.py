"""Adapt one acoustic identity. Validation sequences never serve as prompts."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch

from .nano_train_model import Acoustic, Examples, checkpoint
from .optim import ShiraStep


def evaluate(net, ds, indices, bs, k, stride, weight):
    net.eval()
    sums = torch.zeros(k + 2, dtype=torch.float64, device=net.device)
    frames = targets = 0
    with torch.inference_mode():
        for start in range(0, len(indices), bs):
            batch = ds.batch(indices[start : start + bs], net.device, stride=stride)
            v, term, miss = net(*batch, k=k)
            count = batch[-1].sum()
            terms = batch[-1].numel()
            sums[:k] += v * count
            sums[k:] += torch.stack((term, miss)) * terms
            frames = frames + count
            targets += terms
    result = torch.cat((sums[:k] / frames, sums[k:] / targets))
    net.train()
    return {
        "nll": round(float(result[:k].mean()), 6),
        "coarse": round(float(result[: min(k, 4)].mean()), 6),
        "end": round(float(result[k]), 6),
        "errors": round(float(result[-1]), 6),
        "objective": round(float((result[:k] * weight).sum() + result[k] * 0.34), 7),
    }


def run(a):
    if not (
        0 <= a.consistency <= 10
        and 0 < a.coarse_weight <= 8
        and 0 <= a.jitter <= 1
        and a.batch > 0
        and a.stride >= 1
    ):
        raise ValueError("invalid training settings")
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    ds = Examples(a.data, reference=a.reference, seed=a.seed)
    dtype = torch.bfloat16 if a.device == "cuda" else torch.float32
    state = checkpoint(a.model)
    net = Acoustic(
        state,
        a.device,
        a.rank,
        a.depth,
        dtype,
        a.styles,
        a.local,
        a.dropout,
        n_styles=ds.n_styles,
    )
    del state
    p = list(net.parameters())
    opt = (
        ShiraStep(p, lr=a.lr, weight_decay=0.0)
        if a.optimizer == "shiro"
        else torch.optim.AdamW(p, lr=a.lr, weight_decay=0.0)
    )
    weight = torch.linspace(1.0, 0.38, a.books, device=a.device)
    weight[:4] *= a.coarse_weight
    weight /= weight.sum()
    n = sum(t.numel() for t in p)
    validation = ds.val[: a.limit] if a.limit else ds.val
    data = {
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
        "train": len(ds.train),
        "valid": len(validation),
        "trainable": n,
        "valid_extra": len(ds.newval),
        "metric": "per-frame-v2",
        "corpus": hashlib.sha256(a.data.read_bytes()).hexdigest(),
        "scores": [],
    }
    start = time.perf_counter()
    best = math.inf
    recent = []
    print("ready", a.optimizer, n, ds.rows[ds.ref][0], len(ds.train), flush=True)
    for i in range(a.steps + 1):
        if i:
            lr = (
                a.lr
                * min(1.0, i / min(10, max(1, a.steps // 5)))
                * (0.3 + 0.7 * math.cos(math.pi * 0.5 * i / a.steps) ** 2)
            )
            for g in opt.param_groups:
                g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            example = ds.batch(
                ds.sample(a.batch),
                a.device,
                jitter=a.jitter,
                stride=a.stride,
                paired=bool(a.consistency or getattr(a, "paired", False)),
            )
            v, term, _, *penalty = net(
                *example,
                k=a.books,
                paired=bool(a.consistency or getattr(a, "paired", False)),
            )
            loss = (v * weight).sum() + 0.34 * term
            if penalty:
                loss = loss + a.consistency * penalty[0]
            if not torch.isfinite(loss):
                raise ValueError("invalid training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(p, 0.5, error_if_nonfinite=True)
            opt.step()
            recent.append(float(loss.detach()))
        if i % a.every and i != a.steps:
            continue
        score = evaluate(net, ds, validation, a.batch, a.books, a.stride, weight)
        if ds.newval:
            score["extra"] = evaluate(
                net,
                ds,
                ds.newval[: a.limit or None],
                a.batch,
                a.books,
                a.stride,
                weight,
            )
        score.update(
            step=i,
            time=round(time.perf_counter() - start, 3),
            fit=round(sum(recent) / len(recent), 5) if recent else None,
        )
        recent.clear()
        if i == 0:
            base = score.copy()
        if score["objective"] < best and score["end"] <= base["end"] * 1.24:
            best = score["objective"]
            data["best"] = score
            if i:
                net.dump(out / "delta.npz")
                data["sha256"] = hashlib.sha256(
                    (out / "delta.npz").read_bytes()
                ).hexdigest()
        if i in a.keep:
            net.dump(out / f"epoch{i}.npz")
        data["scores"].append(score)
        temp = out / "report.part"
        temp.write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
        )
        temp.replace(out / "report.json")
        print(
            i,
            "valid",
            score["objective"],
            "coarse",
            score["coarse"],
            "end",
            score["end"],
            "fit",
            score["fit"],
            "s",
            score["time"],
            flush=True,
        )
        if a.patience and i - data["best"]["step"] >= a.patience:
            break
    print("best", data["best"], data.get("sha256"), flush=True)
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/raw/voice2/shiro.npz"))
    p.add_argument(
        "--model", type=Path, default=Path("data/raw/moss/pytorch_model.bin")
    )
    p.add_argument("--out", type=Path, default=Path("runs/nano"))
    p.add_argument("--optimizer", choices=["shiro", "adam"], default="shiro")
    p.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--every", type=int, default=15)
    p.add_argument("--patience", type=int, default=90)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--lr", type=float, default=0.00072)
    p.add_argument("--depth", type=int, default=8)
    p.add_argument("--rank", type=int, default=4)
    p.add_argument("--books", type=int, choices=range(1, 17), default=16)
    p.add_argument("--styles", action="store_true")
    p.add_argument("--local", action="store_true")
    p.add_argument(
        "--paired",
        action="store_true",
        help="draw paired examples even for the zero-penalty control",
    )
    p.add_argument("--consistency", type=float, default=0.0)
    p.add_argument("--coarse-weight", type=float, default=1.0)
    p.add_argument("--jitter", type=float, default=0.36)
    p.add_argument("--dropout", type=float, default=0.06)
    p.add_argument("--reference", default="studio-1-10")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--seed", type=int, default=976)
    p.add_argument("--keep", type=int, nargs="*", default=[])
    return run(p.parse_args())


if __name__ == "__main__":
    main()
