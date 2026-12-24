"""Train an icon classifier on MIT Fluent SVGs, web negatives and OS-Atlas crops."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import tarfile
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .icons import GLYPHS, LABELS, atlas_label, normalize
from .optim import optimizer


def svg_set(path):
    import cairosvg

    mapping = {
        icon: LABELS.index(label)
        for label, group in GLYPHS.items()
        for icon in group.split()
    }
    train = collections.defaultdict(list)
    val = collections.defaultdict(list)
    neg = []
    with tarfile.open(path, "r:gz") as z:
        for item in z:
            m = re.fullmatch(
                r"package/icons/(.*)_(\d+)_(filled|regular).svg", item.name
            )
            if not m:
                continue
            key = m[1]
            idx = mapping.get(key, 0)
            if not idx:
                if int(m[2]) != 20 or m[3] != "regular" or len(neg) > 800:
                    continue
                if any(key.startswith(s + "_") for s in mapping):
                    continue
                neg.append(key)
            data = z.extractfile(item).read()
            png = cairosvg.svg2png(bytestring=data, output_width=44, output_height=44)
            array = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)
            if array.ndim != 3 or array.shape[2] != 4:
                continue
            (val if int(m[2]) == 24 else train)[idx].append(normalize(array[:, :, 3]))
    for j in range(1, len(LABELS)):
        if not train[j] and val[j]:
            train[j].append(val[j].pop())
    print(
        "SVG",
        sum(map(len, train.values())),
        "holdout",
        sum(map(len, val.values())),
        "missing",
        [LABELS[i] for i in range(1, len(LABELS)) if not train[i]],
        flush=True,
    )
    return train, val


def real_set(cache):
    tr = collections.defaultdict(list)
    val = collections.defaultdict(list)
    seen = set()
    for f in sorted(cache.glob("atlas-*.npz")):
        with np.load(f) as d:
            if len(d["labels"]) == 0:
                continue
            for label, dim, tile, group in zip(
                d["labels"], d["dims"], d["crops"], d["ids"]
            ):
                i = atlas_label(label)
                if i and not 0.56 < dim[0] / dim[1] < 1.85:
                    continue
                if not i and len(tr[0]) > 6000:
                    continue
                sig = hashlib.blake2b(tile, digest_size=12).digest()
                if sig in seen:
                    continue
                seen.add(sig)
                bucket = (
                    int.from_bytes(
                        hashlib.sha256(str(group).encode()).digest()[:2], "big"
                    )
                    % 10
                )
                (tr if bucket < 8 else val)[i].append(normalize(tile))
    print("atlas", sum(map(len, tr.values())), sum(map(len, val.values())), flush=True)
    return tr, val


def build(cache, raw):
    cv2.setNumThreads(1)
    rng = random.Random(915)
    svg, held = svg_set(raw / "fluent.tgz")
    atlas, av = real_set(cache / "atlas")
    for _ in range(620):
        patch = np.zeros((42, 42), np.uint8)
        c = rng.choice("abcdefghijklmnopqrstuvwxyzABREFLHGMNYT6570123489#+%-?[]")
        cv2.putText(
            patch,
            c,
            (6, 33),
            rng.choice([0, 1, 3, 4]),
            rng.uniform(0.55, 1.25),
            255,
            rng.choice([1, 2]),
            cv2.LINE_AA,
        )
        svg[0].append(normalize(patch))

    def stack(sets):
        xx = []
        yy = []
        for source in sets:
            for k, vs in source.items():
                xx.extend(vs)
                yy.extend([k] * len(vs))
        return np.stack(xx), np.asarray(yy, np.int64)

    x, y = stack([svg, atlas])
    sx, sy = stack([held])
    rx, ry = stack([av])
    out = cache / "icons.npz"
    np.savez_compressed(out, x=x, y=y, sx=sx, sy=sy, rx=rx, ry=ry)
    return out


class GlyphNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for a, b, stride in [
            (1, 16, 2),
            (16, 24, 1),
            (24, 32, 2),
            (32, 48, 1),
            (48, 64, 2),
            (64, 96, 2),
        ]:
            layers.extend(
                [
                    nn.Conv2d(a, b, 3, stride, 1, bias=False),
                    nn.BatchNorm2d(b),
                    nn.SiLU(),
                ]
            )
        self.features = nn.Sequential(*layers)
        self.proj = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.12), nn.Linear(384, len(LABELS))
        )

    def forward(self, x):
        return self.proj(self.features(x))


def augment(x):
    n = len(x)
    device = x.device
    affine = torch.tensor(
        [[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]], device=device
    ) + torch.randn((n, 2, 3), device=device) * torch.tensor(
        [0.088, 0.035, 0.052], device=device
    )
    grid = F.affine_grid(affine, x.shape, align_corners=False)
    y = F.grid_sample(x, grid, align_corners=False)
    # Mix observed antialiasing, thin and bold strokes, and camera scaling.
    v = torch.rand(n, 1, 1, 1, device=device)
    small = F.interpolate(
        F.interpolate(y, size=random.randrange(9, 23), mode="area"),
        size=32,
        mode="bilinear",
    )
    y = torch.where(v < 0.56, small, y)
    y = torch.where(v < 0.10, F.max_pool2d(y, 3, 1, 1), y)
    y = y / (y.amax((2, 3), keepdim=True) + 0.01)
    return (y + torch.randn_like(x) * 0.028).clamp_(0, 1)


@torch.inference_mode()
def evaluate(net, x, y):
    net.eval()
    z = torch.cat([net(t) for t in x.split(256)])
    pred = z.argmax(1)
    mask = y > 0
    return dict(
        n=int(mask.sum()),
        hit=float((pred[mask] == y[mask]).float().mean()),
        background=int((~mask).sum()),
        fp=float(
            ((pred[~mask] > 0) & (z.softmax(1)[~mask].amax(1) > 0.82)).float().mean()
        )
        if (~mask).any()
        else 0.0,
    )


def train(a):
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    a.out.mkdir(exist_ok=True, parents=True)
    with np.load(a.cache / "icons.npz") as arr:
        x, y, sx, sy, rx, ry = [
            torch.as_tensor(arr[k], device=a.device).reshape(-1, 1, 32, 32).float()
            / 255
            if k.endswith("x")
            else torch.as_tensor(arr[k], device=a.device)
            for k in ["x", "y", "sx", "sy", "rx", "ry"]
        ]
    counts = torch.bincount(y, minlength=len(LABELS))
    weights = counts.clamp_min(1).float().pow(-0.67)
    weights[0] = weights[1:].mean() * counts[1:].float().median() / counts[0] * 20
    draw = torch.multinomial(weights[y], a.steps * a.batch, True).reshape(
        a.steps, a.batch
    )
    net = GlyphNet().to(a.device)
    opt = optimizer(a.optimizer, net.parameters(), a.lr)
    best = -1
    history = []
    start = time.monotonic()
    for step in range(1, a.steps + 1):
        net.train()
        ids = draw[step - 1]
        z = net(augment(x[ids]))
        loss = F.cross_entropy(z, y[ids], label_smoothing=0.015)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        opt.param_groups[0]["lr"] = a.lr * (
            0.07 + 0.93 * np.cos(step / a.steps * 1.57) ** 2
        )
        if step % 200 == 0 or step in (1, a.steps):
            s = evaluate(net, sx, sy)
            r = evaluate(net, rx, ry)
            m = dict(
                step=step,
                svg=s,
                atlas=r,
                loss=float(loss.detach()),
                seconds=round(time.monotonic() - start, 2),
            )
            history.append(m)
            print(m, flush=True)
            score = 0.35 * s["hit"] + 0.65 * r["hit"] - 1.4 * r["fp"]
            if score > best:
                best = score
                torch.save(net.state_dict(), a.out / "best.pt")
                beststep = step
    net.load_state_dict(
        torch.load(a.out / "best.pt", weights_only=True, map_location=a.device)
    )
    net.cpu().eval()
    torch.onnx.export(
        net,
        sx[:4].cpu(),
        a.out / "icons.onnx",
        input_names=["pixels"],
        output_names=["logits"],
        dynamic_axes={"pixels": {0: "N"}, "logits": {0: "N"}},
        opset_version=17,
        dynamo=False,
    )
    info = dict(
        history=history,
        best_step=beststep,
        train=len(y),
        labels=LABELS,
        optimizer=a.optimizer,
        counts=counts.cpu().tolist(),
        seed=a.seed,
    )
    (a.out / "icons.json").write_text(json.dumps(info, indent=1) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, default=Path("data/cache"))
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--build", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=Path("runs/icons"))
    p.add_argument("--seed", type=int, default=478)
    p.add_argument("--steps", type=int, default=3500)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--optimizer", default="shira")
    p.add_argument("--lr", type=float, default=0.0024)
    a = p.parse_args()
    if a.build:
        build(a.cache, a.raw)
    train(a)
