"""Train coarse patch roles on public site annotations + procedurally drawn controls."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .optim import optimizer
from .roles import ROLES, patch

MAP = [0, 1, 2, 3, 2, 4, 5, 5, 3, 5, 5, 3, 1, 6, 6, 4]


def real(folder):
    files = json.loads((folder / "web.json").read_text())
    for _, _, name, local, _ in files:
        if not name.endswith(".png"):
            continue
        src = folder / local
        im = cv2.imread(str(src))
        for line in src.with_suffix(".txt").read_text().splitlines():
            k, cx, cy, w, h = map(float, line.split())
            box = (
                max(0, cx - w / 2),
                max(0, cy - h / 2),
                min(1, cx + w / 2),
                min(1, cy + h / 2),
            )
            if box[2] - box[0] < 0.002 or box[3] - box[1] < 0.004:
                continue
            yield name.split("/")[0], *patch(im, box), MAP[int(k)]


def drawings(n, seed=7):
    rng = random.Random(seed)
    for i in range(n):
        label = i % len(ROLES)
        w, h = rng.randint(52, 186), rng.randint(20, 40)
        if label in [5, 6]:
            h = w = rng.randint(14, 28)
        elif label == 2:
            w = rng.randint(120, 355)
        elif label in [0, 4]:
            h = rng.randint(14, 20)
        v = rng.choice([246, 255, 31, 19, 236])
        back = (v,) * 3
        im = np.full((h * 3, w * 2, 3), v, np.uint8)
        l = w // 2
        t = h
        a = (l, t)
        b = (l + w - 1, t + h - 1)
        front = (31, 37, 47) if v > 150 else (240, 235, 231)
        accent = rng.choice(
            [(188, 106, 24), (197, 83, 113), (102, 161, 30), (230, 134, 90)]
        )
        if label in [1, 2, 3, 5]:
            color = (
                accent if rng.random() < 0.6 and label == 1 else (min(v + 16, 255),) * 3
            )
            cv2.rectangle(im, a, b, color, -1)
            if color == accent:
                front = (255,) * 3
            if label != 1 or rng.random() < 0.5:
                cv2.rectangle(im, a, b, (133, 136, 138), 1)
        if label == 5 and rng.random() < 0.6:
            cv2.line(im, (l + 3, t + h // 2), (l + w // 2, t + h - 4), accent, 2)
            cv2.line(im, (l + w // 2, t + h - 4), (l + w - 3, t + 2), accent, 2)
        if label == 6:
            cv2.circle(im, (l + w // 2, t + h // 2), w // 3, accent, 2, cv2.LINE_AA)
            cv2.line(im, (l + w // 2, t + 3), (l + w // 2, t + h - 3), front, 1)
        if label == 3:
            cv2.fillConvexPoly(
                im,
                np.int32(
                    [
                        [l + w - 14, t + h // 2 - 3],
                        [l + w - 5, t + h // 2 - 3],
                        [l + w - 9, t + h // 2 + 3],
                    ]
                ),
                front,
            )
        if label in (0, 1, 2, 3, 4):
            if label == 0:
                front = accent
            txt = "".join(
                rng.choices(
                    "abcdefghijklmnopqrs yw012345", k=rng.randint(3, max(4, w // 10))
                )
            )
            cv2.putText(
                im,
                txt,
                (l + rng.randint(1, 8), t + h // 2 + 5),
                0,
                rng.uniform(0.37, 0.53),
                front,
                1,
                cv2.LINE_AA,
            )
            if label == 0 and rng.random() < 0.6:
                cv2.line(im, (l + 3, t + h - 1), (l + w - 2, t + h - 1), accent, 1)
        pic, geo = patch(im, (0.25, 1 / 3, 0.75, 2 / 3))
        geo[0:4] = [rng.random(), rng.random(), w / 1920, h / 960]
        yield "train", pic, geo, label


def cache():
    f = Path("data/cache/role_data.npz")
    f.parent.mkdir(exist_ok=True, parents=True)
    if not f.exists():
        data = list(real(Path("data/raw")))
        data.extend(drawings(4200))
        tag, x, g, y = zip(*data)
        np.savez(f, tag=tag, x=np.stack(x), g=np.stack(g), y=y)
    with np.load(f) as d:
        tag = d["tag"]
        x = torch.tensor(d["x"]).float().permute(0, 3, 1, 2).contiguous() / 127.5 - 1
        g = torch.tensor(d["g"])
        y = torch.tensor(d["y"])
        return {
            k: (x[tag == k], g[tag == k], y[tag == k]) for k in ["train", "val", "test"]
        }


class RoleNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for i, o in [(3, 16), (16, 24), (24, 40), (40, 56)]:
            layers.extend(
                [
                    nn.Conv2d(i, o, 3, 2, padding=1, bias=False),
                    nn.BatchNorm2d(o),
                    nn.SiLU(),
                ]
            )
        self.vision = nn.Sequential(*layers, nn.Flatten())
        self.geo = nn.Sequential(nn.Linear(7, 48), nn.SiLU())
        self.out = nn.Sequential(
            nn.Linear(336 + 48, 96),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(96, len(ROLES)),
        )

    def forward(self, image, geo):
        return self.out(torch.cat([self.vision(image), self.geo(geo)], -1))


@torch.no_grad()
def val(net, batch):
    net.eval()
    x, g, y = batch
    z = torch.cat([net(x[i : i + 160], g[i : i + 160]) for i in range(0, len(x), 160)])
    correct = z.argmax(-1) == y
    prob = z.softmax(-1).amax(-1)
    mask = prob >= 0.7
    avg = lambda t: float(t.float().mean()) if len(t) else None
    rep = dict(
        accuracy=avg(correct),
        per_role={label: avg(correct[y == i]) for i, label in enumerate(ROLES)},
        n=len(y),
        confident_accuracy=avg(correct[mask]),
        confident_coverage=avg(mask),
        loss=float(F.cross_entropy(z, y)),
    )
    rep["macro"] = float(
        np.mean([s for s in rep["per_role"].values() if s is not None])
    )
    return rep


def train(a):
    torch.set_num_threads(2)
    torch.manual_seed(82)
    cv2.setNumThreads(1)
    data = cache()
    x, g, y = data["train"]
    net = RoleNet()
    opt = optimizer(a.opt, net.parameters(), a.lr)
    out = a.out
    out.mkdir(exist_ok=True, parents=True)
    log = dict(
        train=len(y),
        synthetic=4200,
        optimizer=a.opt,
        lr=a.lr,
        parameters=sum(p.numel() for p in net.parameters()),
        history=[],
    )
    weights = torch.bincount(y).float()[y] ** (-0.46)
    start = time.perf_counter()
    best = -1.0
    for i in range(a.steps + 1):
        if i % 200 == 0 or i == a.steps:
            row = val(net, data["val"])
            log["history"].append(
                dict(step=i, seconds=time.perf_counter() - start, **row)
            )
            print(i, row["accuracy"], row["macro"], row["loss"], flush=True)
            score = row["macro"] * 0.65 + row["accuracy"] * 0.35
            if score > best:
                best = score
                win = {k: v.detach().clone() for k, v in net.state_dict().items()}
                log["step"] = i
        if i == a.steps:
            break
        net.train()
        idx = torch.multinomial(weights, 112, replacement=True)
        image = (
            x[idx] * (1 + torch.randn(len(idx), 1, 1, 1) * 0.08)
            + torch.randn(len(idx), 3, 1, 1) * 0.05
        )
        geom = g[idx] + torch.randn_like(g[idx]) * 0.015
        opt.zero_grad(set_to_none=True)
        pred = net(image, geom)
        loss = F.cross_entropy(pred, y[idx], label_smoothing=0.025)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        opt.param_groups[0]["lr"] = a.lr * (
            0.15 + 0.85 * np.cos(i / a.steps * np.pi * 0.5) ** 2
        )
        opt.step()
    net.load_state_dict(win)
    log["test"] = val(net, data["test"])
    print("test", log["test"], flush=True)
    torch.onnx.export(
        net,
        (x[:3], g[:3]),
        str(out / "roles.onnx"),
        input_names=["image", "geo"],
        output_names=["scores"],
        dynamic_axes={key: {0: "batch"} for key in ["image", "geo", "scores"]},
        opset_version=17,
        dynamo=False,
    )
    (out / "roles.json").write_text(json.dumps(log, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/roles"))
    p.add_argument("--opt", default="adamw")
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--steps", type=int, default=3000)
    train(p.parse_args())
