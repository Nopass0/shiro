"""Train a tiny shared RGB patch encoder from scratch on CPU, then export ONNX."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.drag_data import SIDE, batch


class PatchNet(nn.Module):
    """All predictions are per image. No positional or pair metadata enters this network."""

    def __init__(self):
        super().__init__()
        layers = []
        for a, b, stride in ((3, 12, 2), (12, 20, 2), (20, 32, 2), (32, 32, 1)):
            layers.extend(
                [
                    nn.Conv2d(a, b, 3, stride, padding=1, bias=False),
                    nn.BatchNorm2d(b),
                    nn.SiLU(),
                ]
            )
        self.vision = nn.Sequential(*layers, nn.Flatten())
        d = (SIDE // 8) ** 2 * 32
        self.detail = nn.Linear(d, 64)
        self.symbol = nn.Sequential(nn.Linear(d, 64), nn.SiLU(), nn.Linear(64, 9))
        self.colour = nn.Sequential(nn.Linear(d, 3), nn.Sigmoid())

    def forward(self, rgb):
        z = self.vision(rgb)
        return F.normalize(self.detail(z), dim=-1), self.symbol(z), self.colour(z)


def tensors(rng, train):
    patches, classes, tone = batch(rng)
    x = torch.from_numpy(patches).float().permute(0, 3, 1, 2).contiguous() / 255
    if train:
        x = (
            x * (1 + torch.randn(len(x), 1, 1, 1) * 0.035)
            + torch.randn(len(x), 1, 1, 1) * 0.019
        )
        x = (x + torch.randn_like(x) * 0.006).clamp_(0, 1)
    return x * 2 - 1, torch.from_numpy(classes), torch.from_numpy(tone).repeat(2, 1)


@torch.inference_mode()
def validate(net, data):
    net.eval()
    results = []
    for x, classes, tone in data:
        detail, logits, pred = net(x)
        similarity = detail[:32] @ detail[32:64].T
        hits = similarity.argmax(-1).eq(torch.arange(32))
        match = logits.argmax(-1).eq(classes)
        error = (pred[64:128] - tone).abs().mean() * 255
        results.append(
            [
                hits.float().mean().item(),
                similarity.diag().mean().item(),
                match[64:96].float().mean().item(),
                match[96:128].float().mean().item(),
                match[-6:].float().mean().item(),
                error.item(),
            ]
        )
    return dict(
        zip(
            (
                "picture_top1",
                "same_mean_cosine",
                "filled_top1",
                "outline_top1",
                "empty_top1",
                "colour_mae",
            ),
            np.mean(results, axis=0).round(5).tolist(),
        )
    )


def train(steps=1600, seed=4317, threads=1):
    if not 1 <= threads <= 2 or not 1 <= steps <= 12_000:
        raise ValueError("training range")
    cv2.setNumThreads(1)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    check_rng = np.random.default_rng(38_829)
    val = [tensors(check_rng, False) for _ in range(12)]
    net = PatchNet().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        net.parameters(), lr=0.0028, weight_decay=0.025, foreach=False
    )
    weight = torch.tensor([1.0] * 8 + [0.20])
    target = torch.arange(32)
    report = {
        "seed": seed,
        "steps": steps,
        "threads": threads,
        "parameters": sum(p.numel() for p in net.parameters()),
        "training": "Procedural RGB patch pairs from scratch. No pretrained weights or board coordinates.",
        "picture_pairs": steps * 32,
        "symbol_pairs": steps * 32,
        "blank_patches": steps * 6,
        "validation_seed": 38829,
        "validation_pairs_per_task": len(val) * 32,
        "history": [],
    }
    started = time.perf_counter()
    for i in range(steps + 1):
        if i % 200 == 0 or i == steps:
            item = {
                "step": i,
                **validate(net, val),
                "seconds": round(time.perf_counter() - started, 3),
            }
            print(json.dumps(item), flush=True)
            report["history"].append(item)
            net.train()
        if i == steps:
            break
        x, y, tone = tensors(rng, True)
        optimizer.zero_grad(set_to_none=True)
        detail, logits, pred = net(x.contiguous(memory_format=torch.channels_last))
        sim = detail[:32] @ detail[32:64].T
        contrast = (
            F.cross_entropy(sim * 17, target) + F.cross_entropy(sim.T * 17, target)
        ) * 0.5
        align = 1 - sim.diagonal().mean()
        shape = F.cross_entropy(logits, y, weight=weight, label_smoothing=0.006)
        shade = F.smooth_l1_loss(pred[64:128], tone, beta=0.06)
        loss = contrast + 0.35 * align + 1.35 * shape + 1.1 * shade
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        optimizer.param_groups[0]["lr"] = 0.0028 * (
            0.075 + 0.925 * np.cos(0.5 * np.pi * i / steps) ** 2
        )
        optimizer.step()
    net.eval()
    path = Path("models/drag.onnx")
    path.parent.mkdir(exist_ok=True)
    inputs = val[0][0][:5]
    names = ["detail", "symbol", "colour"]
    candidate = path.with_name("drag-next.onnx")
    torch.onnx.export(
        net,
        inputs,
        str(candidate),
        input_names=["rgb"],
        output_names=names,
        dynamic_axes={key: {0: "batch"} for key in ["rgb", *names]},
        opset_version=17,
        dynamo=False,
    )
    from .ocr import session

    ort = session(candidate, threads=1)
    with torch.inference_mode():
        sample = val[1][0][:17]
        expected = net(sample)
        got = ort.run(None, {"rgb": sample.numpy()})
        drift = max(float(np.abs(a.numpy() - b).max()) for a, b in zip(expected, got))
    if drift > 1e-3:
        raise RuntimeError("ONNX output differs from training model")
    del ort
    candidate.replace(path)
    report.update(onnx_bytes=path.stat().st_size, onnx_max_abs_error=drift)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/drag_train.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(json.dumps({"bytes": report["onnx_bytes"], "drift": drift}), flush=True)


class SeamNet(nn.Module):
    def __init__(self):
        super().__init__()
        chain = []
        for inp, out in ((45, 24), (24, 24), (24, 24)):
            chain.extend(
                [
                    nn.Conv1d(inp, out, 3, 2, padding=1, bias=False),
                    nn.BatchNorm1d(out),
                    nn.SiLU(),
                ]
            )
        self.vision = nn.Sequential(*chain)
        self.out = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, evidence):
        features = self.vision(evidence)
        pooled = torch.cat([features.mean(-1), features.amax(-1)], -1)
        return self.out(pooled).flatten()


def seam_examples(rng, photos):
    from scripts.drag_data import cut_art, seam_training_art

    from .drag import _evidence, _strips

    first, second = [], []
    for n in (2, 3, 4, 4):
        image = seam_training_art(rng, n, photos)
        mode = int(
            rng.choice(
                [
                    cv2.INTER_NEAREST,
                    cv2.INTER_AREA,
                    cv2.INTER_LINEAR,
                    cv2.INTER_NEAREST_EXACT,
                ]
            )
        )
        pieces = cut_art(image, n, mode)
        if rng.random() < 0.18:
            pieces = [cv2.GaussianBlur(p, (3, 3), 0.72) for p in pieces]
        a, b = _strips(pieces)
        for direction in range(2):
            # Each group contains one correct edge and four hard alternatives.
            # The latter are close in colour and come from the very same image.
            indices = np.arange(n * n).reshape(n, n)
            i = (indices[:, :-1] if direction == 0 else indices[:-1]).ravel()
            j = i + (1 if direction == 0 else n)
            gap = np.abs(a[direction, :, None, 0] - b[direction, None, :, 0]).mean(
                axis=(2, 3)
            )
            np.fill_diagonal(gap, np.inf)
            gap[i, j] = np.inf
            alt_j = np.argsort(gap[i], axis=1)[:, :2]
            alt_i = np.argsort(gap.T[j], axis=1)[:, :2]
            lhs = np.column_stack([i, i, i, alt_i]).ravel()
            rhs = np.column_stack([j, alt_j, j, j]).ravel()
            first.append(a[direction, lhs])
            second.append(b[direction, rhs])
    a, b = np.concatenate(first), np.concatenate(second)
    data = _evidence(a, b)
    physical = -np.abs(a[:, 0] - b[:, 0]).mean((1, 2))
    return torch.from_numpy(data), torch.from_numpy(physical)


@torch.inference_mode()
def seam_eval(net, examples):
    net.eval()
    values = []
    for data, baseline in examples:
        out = net(data).view(-1, 5)
        values.append(
            [
                (out[:, 0] > out[:, 1:].amax(-1)).float().mean().item(),
                (out[:, 0] > 0).float().mean().item(),
                (out[:, 1:] <= 0).float().mean().item(),
                (baseline.view(-1, 5)[:, 0] > baseline.view(-1, 5)[:, 1:].amax(-1))
                .float()
                .mean()
                .item(),
            ]
        )
    return dict(
        zip(
            ("rank1", "positive", "negative", "colour_only_rank1"),
            np.mean(values, axis=0).round(5).tolist(),
        )
    )


def train_seams(path, steps, seed, threads):
    from scripts.drag_data import FLOWERS_HASH, FLOWERS_URL, photographs

    if not 1 <= threads <= 2 or not 1 <= steps <= 12000:
        raise ValueError("training range")
    cv2.setNumThreads(1)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if path is not None:
        images, credits = photographs(path, ("train", "validation"))
    else:
        images = {"train": [], "validation": []}
        credits = {}
    net = SeamNet()
    opt = torch.optim.AdamW(
        net.parameters(), lr=0.003, weight_decay=0.025, foreach=False
    )
    vrng = np.random.default_rng(46611)
    valid = [seam_examples(vrng, images["validation"]) for _ in range(12)]
    log = {
        "steps": steps,
        "seed": seed,
        "threads": threads,
        "validation_seed": 46611,
        "training": "Directed RGB seam pairs. Same-picture, visually close negative strips.",
        "parameters": sum(x.numel() for x in net.parameters()),
        "pictures": {k: len(v) for k, v in images.items()},
        "positive_pairs": 64 * steps,
        "negative_pairs": 256 * steps,
        "history": [],
    }
    timer = time.perf_counter()
    best = -1.0
    for i in range(steps + 1):
        if i % 200 == 0 or i == steps:
            row = {
                "step": i,
                **seam_eval(net, valid),
                "seconds": round(time.perf_counter() - timer, 2),
            }
            print(json.dumps(row), flush=True)
            log["history"].append(row)
            metric = 0.70 * row["rank1"] + 0.15 * (row["positive"] + row["negative"])
            if metric > best:
                best = metric
                log["best_step"] = i
                winner = {k: v.detach().clone() for k, v in net.state_dict().items()}
            net.train()
        if i == steps:
            break
        data, _ = seam_examples(rng, images["train"])
        opt.zero_grad(set_to_none=True)
        scores = net(data).view(-1, 5)
        binary = 0.5 * (
            F.softplus(-scores[:, 0]).mean() + F.softplus(scores[:, 1:]).mean()
        )
        ranking = F.cross_entropy(scores, torch.zeros(len(scores), dtype=torch.long))
        loss = binary + 0.60 * ranking
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 3.0)
        opt.param_groups[0]["lr"] = 0.003 * (
            0.075 + 0.925 * np.cos(0.5 * np.pi * i / steps) ** 2
        )
        opt.step()
    net.load_state_dict(winner)
    net.eval()
    out = Path("models/drag_seams.onnx")
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_name("drag_seams-next.onnx")
    sample = valid[0][0][:31]
    torch.onnx.export(
        net,
        sample,
        str(temporary),
        input_names=["evidence"],
        output_names=["score"],
        dynamic_axes={"evidence": {0: "batch"}, "score": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    from .ocr import session

    runtime = session(temporary, 1)
    with torch.inference_mode():
        x = valid[1][0][:64]
        err = float(
            np.abs(runtime.run(None, {"evidence": x.numpy()})[0] - net(x).numpy()).max()
        )
    if err > 0.001:
        raise RuntimeError("ONNX mismatch")
    del runtime
    temporary.replace(out)
    log.update(onnx_bytes=out.stat().st_size, onnx_max_abs_error=err)
    folder = Path("reports")
    folder.mkdir(exist_ok=True)
    (folder / "drag_seams_train.json").write_text(
        json.dumps(log, indent=2) + "\n", encoding="utf8"
    )
    if credits:
        notice = {
            "dataset": "TensorFlow Flowers",
            "source": FLOWERS_URL,
            "sha256": FLOWERS_HASH,
            "license": "https://creativecommons.org/licenses/by/2.0/",
            "changes": "Crops, resizing, rotations, flips and strip sampling. No original photo files included.",
            "photo_credits": credits,
        }
        (folder / "drag_photo_credits.json").write_text(
            json.dumps(notice, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
        )
    print(
        json.dumps(
            {"onnx_bytes": log["onnx_bytes"], "chosen": log["best_step"], "drift": err}
        ),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1600)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=4317)
    parser.add_argument("--seams", action="store_true")
    parser.add_argument("--flowers", type=Path)
    args = parser.parse_args()
    if args.seams:
        train_seams(args.flowers, args.steps, args.seed, args.threads)
    else:
        train(args.steps, args.seed, args.threads)
