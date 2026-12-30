"""Adapt Shiro's own icon classifier to new styles, leaving the original intact."""

from __future__ import annotations

import argparse
import json
import math
import time
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch
from onnx import numpy_helper
from torch import nn
from torch.nn import functional as F

from bench.stroke_data import PARTS, samples
from bench.train_glyphs import Encoder, jitter, prepare
from shira.glyph_vocab import NAMES
from shira.ocr import session
from shira.optim import optimizer, state_bytes

WEIGHTS = Path("models/glyphs.onnx")
PIN = "b7a255b87de3b2bf5f1a92f899fd56ba77ba23b6862272f91eb77ebf6e5f5cef"
SEED = 20571
TAGS = ("svg", "atlas", "neg")
SPECS = {
    "stable": ("shira", 0.00052, 0, 0.48, 1.32, False),
    "reference": ("shira", 0.00052, 0, 0.58, 0.62, False),
    "anchor": ("shira", 0.00052, 0, 0.58, 0.62, False),
    "bridge": ("shira", 0.00052, 0, 0.58, 0.62, False),
    "tail": ("shira", 0.0011, 4, 0.60, 0.55, False),
    "all": ("shira", 0.00054, 0, 0.62, 0.52, False),
    "adam": ("adamw", 0.00054, 0, 0.62, 0.52, False),
    "new": ("shira", 0.00325, 0, 0.59, 0.0, True),
    "raw": ("shira", 0.00054, 0, 0.62, 0.0, False),
}


def original():
    if sha256(WEIGHTS.read_bytes()).hexdigest() != PIN:
        raise ValueError("Wrong base encoder")
    graph = onnx.load(WEIGHTS)
    net = Encoder().eval()
    v = {
        a.name: torch.from_numpy(numpy_helper.to_array(a).copy())
        for a in graph.graph.initializer
    }
    conv = [a for a in graph.graph.node if a.op_type == "Conv"]
    if len(conv) != 6:
        raise ValueError("Wrong architecture")
    # Fused ONNX convolutions carry both the old scale and bias. Keep those
    # biases in Conv, and make the adjacent normalization exactly the identity.
    with torch.no_grad():
        for index, node in enumerate(conv):
            layer = net.features[index * 3]
            norm = net.features[index * 3 + 1]
            layer.weight.copy_(v[node.input[1]])
            layer.bias = nn.Parameter(v[node.input[2]])
            norm.weight.fill_(math.sqrt(1 + norm.eps))
        net.features[19].weight.copy_(v["onnx::MatMul_92"].T)
        for name, t in net.state_dict().items():
            if name in v:
                t.copy_(v[name])
    return net


def compare(net, path):
    s = session(path, threads=1)
    data = np.random.default_rng(SEED).random((17, 1, 32, 32), dtype=np.float32)
    outs = s.run(None, {"pixels": data})
    net.eval()
    with torch.no_grad():
        matches = net(torch.from_numpy(data))
    err = max(
        float(np.abs(p - q.numpy()).max()) for p, q in zip(outs, matches, strict=True)
    )
    if err > 1.0e-3:
        raise ValueError("Numerical disagreement", err)
    return err


def legacy(root):
    path = root / "legacy.npz"
    if not path.is_file():
        np.savez(path, **prepare(Path("data/raw"), Path("data/cache")))
    with np.load(path, allow_pickle=False) as store:
        if tuple(store["names"]) != NAMES or not store["dual"]:
            raise ValueError(
                "Expected all original training classes and both geometries"
            )
        return {k: store[k] for k in store if k.endswith(("_x", "_y"))}


def evidence(old, part, *keys):
    xs = np.concatenate([old[k + part + "_x"] for k in keys])
    ys = np.concatenate([old[k + part + "_y"] for k in keys])
    return torch.from_numpy(xs[:, None]).float() / 255, torch.from_numpy(ys).long()


def new_data(root, i):
    x, y, _ = samples(root, i)
    return torch.from_numpy(x.reshape(-1, 1, 32, 32)).float() / 255, torch.from_numpy(
        y
    ).long().repeat_interleave(x.shape[1])


def train_data(root, old, p, reserve=False):
    x, y = evidence(old, "", *TAGS)
    counts = torch.bincount(y, minlength=len(NAMES)).float()
    if torch.any(counts == 0):
        raise ValueError("Missing base class")
    weight = counts.pow(-0.68)
    weight[0] = 0
    weight[0] = weight[y].sum() * (0.90 if reserve else 0.48) / counts[0]
    first = weight[y]
    xs, ys, ws = [x], [y], [first / first.sum() * (1 - p)]
    for i in PARTS["train"]:
        a, b = new_data(root, i)
        xs.append(a)
        ys.append(b)
        w = torch.bincount(b).float()[b].pow(-0.8)
        ws.append(w / w.sum() * (p / len(PARTS["train"])))
    return torch.cat(xs), torch.cat(ys), torch.cat(ws), len(x)


@torch.no_grad()
def quality(net, x, y):
    net.eval()
    raw = torch.cat([net(batch)[0] for batch in x.split(128)])
    pred = raw.argmax(1)
    ok = pred == y
    known = y != 0
    best = raw.topk(5, 1).indices
    correct = (best == y[:, None]).any(1)
    offer = (raw.softmax(1).amax(1) >= 0.82) & (pred > 0)
    return {
        "n": int(known.sum()),
        "negative": int((~known).sum()),
        "top1": int((ok & known).sum()),
        "top5": int((known & correct).sum()),
        "good": int((offer & ok).sum()),
        "misnamed": int((offer & known & ~ok).sum()),
        "false": int((offer & ~known).sum()),
    }


def evaluate(net, held):
    total = 0.0
    out = {}
    for tag, (x, y) in held.items():
        row = quality(net, x, y)
        n = row["n"]
        robust = (
            row["top1"] + 0.4 * row["top5"] + 0.26 * row["good"] - 1.1 * row["misnamed"]
        ) / n
        if row["negative"]:
            robust -= 3.0 * row["false"] / row["negative"]
        total += robust * {"atlas": 0.38, "fluent": 0.18, "lucide": 0.44}[tag]
        out[tag] = row
    return round(total, 7), out


def write_net(net, path):
    net.eval()
    x = torch.rand((4, 1, 32, 32), generator=torch.Generator().manual_seed(SEED))
    torch.onnx.export(
        net,
        x,
        path,
        input_names=["pixels"],
        output_names=["logits", "embedding"],
        dynamic_axes={s: {0: "N"} for s in ("pixels", "logits", "embedding")},
        opset_version=17,
        dynamo=False,
    )
    graph = onnx.load(path)
    graph.doc_string = "Shiro toolbar glyph encoder. Fluent UI, OS-Atlas, Phosphor, MDI and Remix Icon 3.5.0."
    onnx.helper.set_model_props(graph, {"labels": json.dumps(NAMES), "author": "Shiro"})
    onnx.checker.check_model(graph)
    onnx.save(graph, path)
    return compare(net, path)


def step(net, mode, scratch):
    if scratch:
        net.train()
    else:
        # Preserve the running statistics used in the folded initialization.
        net.eval()
        net.classes.train()
        for i in range(mode * 3):
            net.features[i].requires_grad_(False)
        for module in net.features:
            if isinstance(module, nn.BatchNorm2d):
                module.requires_grad_(False)


def prevent_background_promotion(student, teacher, labels, smooth):
    """Keep low-evidence negatives below their old odds bound.

    Penalize only excess odds. The teacher is fixed. Apply to weak
    negatives rejected as background by the old encoder, never to a
    labelled sign or to a newly introduced style.
    """

    def log_odds(logits):
        top = torch.logsumexp(logits[:, 1:], dim=1) if smooth else logits[:, 1:].amax(1)
        return top - logits[:, 0]

    prior = log_odds(teacher.detach())
    weaker = (labels == 0) & (prior < 0)
    increase = F.relu(log_odds(student) - prior.clamp_min(-3.8) - 0.14)
    over = F.huber_loss(increase, torch.zeros_like(prior), reduction="none", delta=1.0)
    return (over * weaker).sum() / weaker.sum().clamp(min=1)


def fit(root, name, steps, batch, seed=SEED):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(seed)
    algorithm, lr, depth, ratio, distill, scratch = SPECS[name]
    old = legacy(root)
    x, y, w, border = train_data(
        root, old, ratio, name in ("stable", "anchor", "bridge", "reference")
    )
    held = {
        "atlas": evidence(old, "_dev", "atlas"),
        "fluent": evidence(old, "_dev", "svg"),
        "lucide": new_data(root, 3),
    }
    teacher = original().eval().requires_grad_(False)
    err = compare(teacher, WEIGHTS)
    score, details = evaluate(teacher, held)
    print("before", score, details, flush=True)
    net = Encoder() if scratch else original()
    step(net, depth, scratch)
    params = [p for p in net.parameters() if p.requires_grad]
    opt = optimizer(algorithm, params, lr)
    out = root / f"{name}-{seed}"
    out.mkdir(exist_ok=True, parents=True)
    report = {
        "recipe": name,
        "optimizer": algorithm,
        "seed": seed,
        "batch": batch,
        "steps": steps,
        "lr": lr,
        "frozen_blocks": depth,
        "new_fraction": ratio,
        "distill": distill,
        "legacy_train": border,
        "additional": len(x) - border,
        "parameters": sum(p.numel() for p in params),
        "max_initial_error": err,
        "before": {"score": score, **details},
        "epochs": [],
    }
    sample = torch.Generator().manual_seed(seed + 81)
    seq = torch.multinomial(
        w, steps * batch, replacement=True, generator=sample
    ).reshape(steps, batch)
    best = -1.0e6
    recent = []
    started = time.process_time()
    for i, index in enumerate(seq, 1):
        step(net, depth, scratch)
        ins = x[index]
        yy = y[index]
        legacy_mask = index < border
        aug = jitter(ins)
        if not scratch:
            # Keep a clean, small-size raster on half of the new examples.
            direct = (~legacy_mask) & (torch.rand(len(index)) < 0.45)
            aug[direct] = ins[direct]
        if name in ("anchor", "bridge", "reference"):
            # Preserve real background strokes and old, antialiased UI contours.
            stable = legacy_mask & (torch.rand(len(index)) < 0.64)
            aug[stable] = ins[stable]
        z, _ = net(aug)
        loss = F.cross_entropy(z, yy, label_smoothing=0.009)
        if distill and legacy_mask.any():
            with torch.no_grad():
                t, _ = teacher(aug[legacy_mask])
            T = 2.0
            d = (
                F.kl_div(
                    F.log_softmax(z[legacy_mask] / T, 1),
                    F.softmax(t / T, 1),
                    reduction="batchmean",
                )
                * T
                * T
            )
            loss = loss + distill * d
            if name in ("anchor", "bridge"):
                loss = loss + prevent_background_promotion(
                    z[legacy_mask], t, yy[legacy_mask], name == "bridge"
                )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0, error_if_nonfinite=True)
        opt.param_groups[0]["lr"] = (
            lr
            * min(1.0, i / 35)
            * (0.085 + 0.915 * math.cos(i / steps * math.pi / 2.0) ** 2)
        )
        opt.step()
        recent.append(float(loss.detach()))
        if i in (1, 40, steps) or i % (100 if steps <= 1600 else 250) == 0:
            score, details = evaluate(net, held)
            item = {
                "step": i,
                "score": score,
                "mean_loss": round(float(np.mean(recent)), 6),
                "cpu_seconds": round(time.process_time() - started, 3),
                **details,
            }
            recent.clear()
            print(
                i,
                item["mean_loss"],
                score,
                *[
                    (v["top1"], v["good"], v["misnamed"], v["false"])
                    for v in details.values()
                ],
                flush=True,
            )
            report["epochs"].append(item)
            report["state_bytes"] = state_bytes(opt)
            if score > best:
                report["selected"] = i
                best = score
                report["export_error"] = write_net(net, out / "glyphs.onnx")
            (out / "log.json").write_text(
                json.dumps(report, indent=2, allow_nan=False) + "\n"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("name", choices=SPECS)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--steps", type=int, default=950)
    args = p.parse_args()
    if args.root.resolve().is_relative_to(Path.cwd().resolve()):
        p.error("Use a private scratch path")
    fit(args.root, args.name, args.steps, args.batch, args.seed)
