"""Center and size regression, with a shared seven-way role classifier."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .detector import HEIGHT, STRIDE, WIDTH, decode, iou
from .optim import optimizer, state_bytes
from .roles import ROLES
from .train_roles import MAP
from .train_text import atomic_json


def conv(a, b, k=3, s=1):
    return nn.Sequential(
        nn.Conv2d(a, b, k, s, k // 2, bias=False), nn.BatchNorm2d(b), nn.SiLU()
    )


class Branch(nn.Module):
    def __init__(self, n, k):
        super().__init__()
        self.f = nn.Sequential(
            conv(n, k, 1), conv(k, k), nn.Conv2d(k, n, 1, bias=False), nn.BatchNorm2d(n)
        )

    def forward(self, x):
        return F.silu(x + self.f(x))


class MapNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.s4 = nn.Sequential(
            nn.PixelUnshuffle(2), conv(12, 24, 3, 2), Branch(24, 16)
        )
        self.s8 = nn.Sequential(conv(24, 48, 3, 2), Branch(48, 28), Branch(48, 32))
        self.s16 = nn.Sequential(conv(48, 80, 3, 2), Branch(80, 48), Branch(80, 48))
        self.s32 = nn.Sequential(
            conv(80, 128, 3, 2), Branch(128, 64), Branch(128, 64), conv(128, 64, 1)
        )
        self.c16 = nn.Sequential(conv(80 + 64, 64, 1), Branch(64, 48))
        self.c8 = nn.Sequential(conv(48 + 64, 48, 1), Branch(48, 32))
        self.c4 = nn.Sequential(conv(24 + 48, 32, 1), Branch(32, 24))
        self.out = nn.Sequential(conv(32, 32), nn.Conv2d(32, 5 + len(ROLES), 1))
        self.out[-1].bias.data[0] = -3.8
        self.out[-1].bias.data[1:5] = torch.tensor([0.5, 0.5, 2.0, 1.35])

    def forward(self, image):
        a = self.s4(image)
        b = self.s8(a)
        c = self.s16(b)
        d = self.s32(c)

        def merge(x, y, layer):
            return layer(
                torch.cat((x, F.interpolate(y, scale_factor=2, mode="nearest")), 1)
            )

        return self.out(merge(a, merge(b, merge(c, d, self.c16), self.c8), self.c4))


def load(folder):
    splits = {"train": [], "val": [], "test": []}
    for spec in json.loads((folder / "web.json").read_text()):
        _, _, file, name, _ = spec
        if not file.endswith(".png"):
            continue
        f = folder / name
        image = cv2.imread(str(f))
        if image is None:
            raise ValueError(file)
        img = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        boxes = []
        for row in f.with_suffix(".txt").read_text().splitlines():
            k, x, y, w, h = map(float, row.split())
            if min(w * WIDTH, h * HEIGHT) < 3 or w > 0.95 or h > 0.85:
                continue
            boxes.append([x * WIDTH, y * HEIGHT, w * WIDTH, h * HEIGHT, MAP[int(k)]])
        splits[file.split("/")[0]].append(
            (img, np.asarray(boxes, np.float32).reshape(-1, 5))
        )
    return splits


def synthetic(seed, n):
    rng = random.Random(seed)
    samples = []
    for _ in range(n):
        v = rng.choice([250, 34, 22, 246, 234])
        bg = (v,) * 3
        fg = (24, 30, 31) if v > 120 else (243, 244, 245)
        im = np.full((HEIGHT, WIDTH, 3), bg, np.uint8)
        tab = (max(0, v - 13),) * 3 if v > 100 else (v + 15,) * 3
        accent = rng.choice(
            [(160, 109, 38), (206, 79, 105), (180, 68, 26), (148, 85, 98)]
        )
        boxes = []
        cv2.rectangle(im, (0, 0), (WIDTH, 24), tab, -1)
        cv2.rectangle(im, (0, 0), (125, HEIGHT), tab, -1)
        for row in range(0, HEIGHT - 23, 28):
            start = 0
            for col in range(17):
                if start > WIDTH - 52:
                    break
                k = rng.choices(
                    [0, 1, 2, 3, 4, 5, 6], weights=[20, 15, 7, 9, 5, 6, 10]
                )[0]
                h = rng.randint(12, 21)
                w = rng.randint(40, 104)
                if k == 2:
                    w = rng.randint(100, 195)
                if k in (5, 6):
                    w = h = rng.randint(9, 16)
                if start + w + 6 > WIDTH:
                    break
                if rng.random() < 0.25:
                    start += w + 4
                    continue
                x = start + rng.randint(2, 4)
                y = row + rng.randint(1, 4)
                p = (x, y)
                q = (x + w, y + h)
                if k in (1, 2, 3, 5):
                    color = rng.choice([accent, tab, bg]) if k == 1 else bg
                    cv2.rectangle(im, p, q, color, -1)
                    cv2.rectangle(im, p, q, (147, 144, 138), 1)
                    if k == 5 and rng.random() < 0.5:
                        cv2.line(im, p, q, fg, 1)
                if k == 6:
                    cv2.circle(im, (x + w // 2, y + h // 2), w // 3, fg, 1, cv2.LINE_AA)
                    cv2.line(im, p, q, accent, 1)
                if k == 3:
                    cv2.polylines(
                        im,
                        [
                            np.int32(
                                [
                                    [x + w - 9, y + 5],
                                    [x + w - 6, y + 8],
                                    [x + w - 3, y + 5],
                                ]
                            )
                        ],
                        False,
                        fg,
                        1,
                    )
                if k < 5:
                    word = "".join(
                        rng.choices("WqpRUmnabdfjwA03592lh -/", k=max(2, (w - 6) // 6))
                    )
                    cv2.putText(
                        im,
                        word,
                        (x + 2, y + h // 2 + 3),
                        0,
                        rng.uniform(0.24, 0.32),
                        accent if k == 0 else fg,
                        1,
                        cv2.LINE_AA,
                    )
                boxes.append([x + w / 2, y + h / 2, w, h, k])
                start += w + rng.randint(6, 20)
        samples.append((im, np.array(boxes, np.float32)))
    return samples


def pack(items):
    imgs = []
    centers = []
    for i, (img, labels) in enumerate(items):
        imgs.append(img)
        if len(labels):
            centers.append(np.column_stack((np.full(len(labels), i), labels)))
    table = np.concatenate(centers).astype(np.float32)
    table[:, 1:5] /= STRIDE
    return np.stack(imgs), table


def batch(images, table, ids, device):
    # Random crop + scale directly in GPU coordinates. Ground truth follows exactly.
    b = len(ids)
    img = images[ids]
    sl = table[ids]
    scales = torch.empty(b, 2, device=device).uniform_(0.84, 1.24)
    shifts = torch.empty(b, 2, device=device).uniform_(-0.105, 0.105)
    zero = torch.zeros_like(scales[:, 0])
    m = torch.stack(
        (
            1 / scales[:, 0],
            zero,
            -shifts[:, 0] / scales[:, 0],
            zero,
            1 / scales[:, 1],
            -shifts[:, 1] / scales[:, 1],
        ),
        1,
    ).reshape(-1, 2, 3)
    grid = F.affine_grid(m, img.shape, align_corners=False)
    x = F.grid_sample(img.float(), grid, padding_mode="border", align_corners=False)
    x = x / 127.5 - 1.0
    x = (
        x * (0.7 + 0.55 * torch.rand(b, 1, 1, 1, device=device))
        + torch.randn(b, 3, 1, 1, device=device) * 0.1
    )
    x = torch.where(torch.rand(b, 1, 1, 1, device=device) < 0.13, -x, x)
    x = x.contiguous(memory_format=torch.channels_last)
    size = torch.tensor([WIDTH / STRIDE, HEIGHT / STRIDE], device=device)
    center = (sl[:, :, :2] - size * 0.5) * scales[:, None] + size * 0.5 * (
        1.0 + shifts[:, None]
    )
    wh = sl[:, :, 2:4] * scales[:, None]
    valid = (center >= 0).all(-1) & (center < size).all(-1) & (wh > 0.49).all(-1)
    i, j = torch.where(valid)
    return x, i, center[i, j], wh[i, j], sl[i, j, -1].long()


def objective(pred, bids, xy, wh, label):
    z = pred.float()
    out = z[:, 0]
    heat = torch.full_like(out, 0.0)
    u, v = xy.long().T
    # Suppress focal loss within a narrow zone around UI labels.
    for d in (-1, 1):
        heat[bids, v, (u + d).clamp(0, out.size(2) - 1)] = 0.5
        heat[bids, (v + d).clamp(0, out.size(1) - 1), u] = 0.5
    heat[bids, v, u] = 1
    p = out.sigmoid()
    neg = F.softplus(out) * p.square() * (1.0 - heat).pow(4)
    positive = out[bids, v, u]
    loc = F.softplus(-positive) * (-positive).sigmoid().square()
    center = (neg.sum() + loc.sum()) / max(1, len(label))
    flat = z[bids, :, v, u]
    offset = F.smooth_l1_loss(
        flat[:, 1:3], xy - xy.floor(), beta=0.2, reduction="sum"
    ) / max(1, len(label))
    size = F.smooth_l1_loss(flat[:, 3:5], wh.log(), beta=0.25, reduction="sum") / max(
        1, len(label)
    )
    role = F.cross_entropy(flat[:, 5:], label, label_smoothing=0.02)
    return center + offset * 0.65 + size * 0.85 + role * 0.38


def compare(pairs):
    stats = []
    for limit in (0.12, 0.2, 0.3, 0.4, 0.5):
        n = m = hit = joint = point = 0
        for boxes, labels in pairs:
            matched = set()
            matched_p = set()
            m += len(labels)
            for box, k, conf in boxes:
                if conf < limit:
                    continue
                n += 1
                x, y, r, b = box
                best = -1
                score = 0.0
                for j, (truth, _) in enumerate(labels):
                    value = iou(box, truth)
                    if j not in matched and value > score:
                        best = j
                        score = value
                    if (
                        j not in matched_p
                        and truth[0] <= (x + r) / 2 < truth[2]
                        and truth[1] <= (y + b) / 2 < truth[3]
                    ):
                        matched_p.add(j)
                if score >= 0.5:
                    hit += 1
                    joint += int(k == labels[best][1])
                    matched.add(best)
            point += len(matched_p)
        stats.append(
            dict(
                conf=limit,
                targets=m,
                predicted=n,
                iou50=hit,
                role_and_iou50=joint,
                point_coverage=round(point / max(m, 1), 5),
                precision=round(hit / max(1, n), 5),
                recall=round(hit / max(1, m), 5),
                f1=round(2 * hit / max(1, n + m), 5),
            )
        )
    return stats


@torch.no_grad()
def evaluate(net, items, dev):
    net.eval()
    out = []
    for i in range(0, len(items), 6):
        sub = items[i : i + 6]
        x = (
            torch.as_tensor(np.stack([x for x, y in sub]), device=dev)
            .permute(0, 3, 1, 2)
            .float()
            / 127.5
            - 1
        )
        pred = net(x).float().cpu().numpy()
        for z, (_, labels) in zip(pred, sub):
            truth = [
                (
                    (
                        float((x - w / 2) / WIDTH),
                        float((y - h / 2) / HEIGHT),
                        float((x + w / 2) / WIDTH),
                        float((y + h / 2) / HEIGHT),
                    ),
                    int(k),
                )
                for x, y, w, h, k in labels
            ]
            out.append((decode(z, 0.12, 180), truth))
    return compare(out)


def main(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    cv2.setNumThreads(1)
    dev = a.device
    data = load(a.raw)
    if dev == "cpu" and a.steps < 15:
        data = {k: v[:8] for k, v in data.items()}
    print("data", [(k, len(v)) for k, v in data.items()], flush=True)
    counts = len(data["train"])
    data["train"].extend(synthetic(123, a.synthetic))
    images, table = pack(data["train"])
    img = torch.from_numpy(images).to(dev).permute(0, 3, 1, 2)
    pad = np.zeros((len(img), max(np.bincount(table[:, 0].astype(int))), 5), np.float32)
    for i in range(len(img)):
        rows = table[table[:, 0] == i]
        pad[i, : len(rows)] = rows[:, 1:]
    labels = torch.as_tensor(pad, device=dev)
    net = MapNet().to(dev, memory_format=torch.channels_last)
    opt = optimizer(a.opt, net.parameters(), a.lr)
    a.out.mkdir(exist_ok=True, parents=True)
    report = dict(
        samples=counts,
        boxes=len(table),
        synthetic=a.synthetic,
        params=sum(p.numel() for p in net.parameters()),
        optimizer=a.opt,
        lr=a.lr,
        seed=a.seed,
        batch=a.batch,
        history=[],
    )
    t = time.perf_counter()
    best = -1.0
    for step in range(a.steps + 1):
        if step % a.every == 0 or step == a.steps:
            levels = evaluate(net, data["val"], dev)
            row = max(levels, key=lambda v: v["f1"])
            report["history"].append(
                dict(step=step, seconds=round(time.perf_counter() - t, 2), **row)
            )
            print(report["history"][-1], flush=True)
            if row["f1"] > best:
                best = row["f1"]
                report["best_step"] = step
                report["threshold"] = row["conf"]
                state = {k: v.cpu().clone() for k, v in net.state_dict().items()}
            atomic_json(report, a.out / "training.json")
        if step == a.steps:
            break
        net.train()
        opt.param_groups[0]["lr"] = (
            a.lr
            * min(1.0, (step + 1) / min(180, max(1, a.steps // 10)))
            * (0.08 + 0.92 * np.cos(step / a.steps * np.pi * 0.5) ** 2)
        )
        ids = torch.randint(len(img), (a.batch,), device=dev)
        x, *targets = batch(img, labels, ids, dev)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", torch.bfloat16, enabled=dev == "cuda"):
            loss = objective(net(x), *targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
        opt.step()
        if step % 100 == 0:
            print(
                "train",
                step,
                round(float(loss.detach()), 4),
                round(time.perf_counter() - t, 2),
                flush=True,
            )
    net.load_state_dict(state)
    report["test"] = next(
        r for r in evaluate(net, data["test"], dev) if r["conf"] == report["threshold"]
    )
    report["opt_bytes"] = state_bytes(opt)
    report["max_allocated"] = torch.cuda.max_memory_allocated() if dev == "cuda" else 0
    net.cpu().eval()
    dest = a.out / "detector.onnx"
    torch.onnx.export(
        net,
        torch.zeros(1, 3, HEIGHT, WIDTH),
        str(dest),
        input_names=["image"],
        output_names=["heatmap"],
        opset_version=17,
        dynamo=False,
    )
    report["sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
    atomic_json(report, a.out / "training.json")
    print("test", report["test"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--out", type=Path, default=Path("runs/detect"))
    p.add_argument("--seed", type=int, default=263)
    p.add_argument("--batch", type=int, default=12)
    p.add_argument("--steps", type=int, default=11500)
    p.add_argument("--every", type=int, default=500)
    p.add_argument("--synthetic", type=int, default=54)
    p.add_argument("--lr", type=float, default=0.0025)
    p.add_argument("--opt", default="shira")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    main(p.parse_args())
