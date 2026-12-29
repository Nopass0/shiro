"""Обучение независимого чтения глифа на системных шрифтах Linux."""

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import ImageFont
from torch import nn

from integrations.office.initial import HIDDEN, SIZE, SYMBOLS, Initial, features
from shira.optim import ShiraStep

FONTS = Path("/usr/share/fonts/truetype")
TRAIN = (
    "dejavu/DejaVuSans.ttf",
    "dejavu/DejaVuSans-Bold.ttf",
    "dejavu/DejaVuSerif.ttf",
    "dejavu/DejaVuSerif-Bold.ttf",
    "liberation/LiberationSans-Regular.ttf",
    "liberation/LiberationSerif-Regular.ttf",
    "liberation/LiberationSerif-Bold.ttf",
    "open-sans/OpenSans-Regular.ttf",
    "noto/NotoSans-Regular.ttf",
    "noto/NotoSerif-Regular.ttf",
    "noto/NotoSans-Bold.ttf",
    "noto/NotoSerifDisplay-Regular.ttf",
    "dejavu/DejaVuSansMono.ttf",
)
DEV = (
    "dejavu/DejaVuSerifCondensed.ttf",
    "liberation/LiberationMono-Regular.ttf",
    "noto/NotoSansDisplay-Regular.ttf",
    "noto/NotoSerif-Bold.ttf",
)


def render(face, ch):
    mask = face.getmask(ch, mode="L")
    return np.asarray(mask, dtype=np.uint8).reshape(mask.size[1], mask.size[0])


def collect(fonts):
    bank = {s: [] for s in SYMBOLS}
    for path in fonts:
        for size in range(13, 30):
            face = ImageFont.truetype(str(FONTS / path), size)
            unknown = render(face, "\uffff")
            for s in SYMBOLS:
                for ch in sorted({s, s.upper()}):
                    patch = render(face, ch)
                    if not patch.size or np.array_equal(unknown, patch):
                        continue
                    bank[s].append(
                        cv2.copyMakeBorder(
                            patch, 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=0
                        )
                    )
    return bank


def sample(fonts, per_class, seed):
    bank = collect(fonts)
    rng = random.Random(seed)
    x = []
    y = []
    for j, s in enumerate(SYMBOLS):
        for _ in range(per_class):
            for _ in range(30):
                a = rng.choice(bank[s])
                m = np.float32(
                    [
                        [rng.uniform(0.80, 1.15), 0, rng.uniform(-0.48, 0.48)],
                        [0, rng.uniform(0.94, 1.05), rng.uniform(-0.5, 0.5)],
                    ]
                )
                a = cv2.warpAffine(a, m, (a.shape[1] + 4, a.shape[0] + 3))
                if rng.random() < 0.34:
                    _, a = cv2.threshold(
                        a, rng.randint(53, 177), 255, cv2.THRESH_BINARY
                    )
                if rng.random() < 0.35:
                    a = cv2.GaussianBlur(a, (3, 3), rng.uniform(0.28, 0.82))
                if rng.random() < 0.24:
                    q = rng.choice([cv2.erode, cv2.dilate])(a, np.ones((2, 2), "B"))
                    f = rng.uniform(0.1, 0.55)
                    a = cv2.addWeighted(a, 1 - f, q, f, 0)
                v = features(a)
                if v is not None:
                    break
            else:
                raise RuntimeError("Нет глифов")
            x.append(v)
            y.append(j)
    return np.stack(x), np.asarray(y, dtype=np.int64)


def metrics(p, y):
    correct = p.argmax(1) == y
    sure = p.max(1) >= 0.98
    return {
        "n": len(y),
        "correct": int(correct.sum()),
        "confident": int(sure.sum()),
        "wrong_confident": int((~correct & sure).sum()),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=912531)
    ap.add_argument("--epochs", type=int, default=24)
    args = ap.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    cv2.setNumThreads(1)
    start = time.perf_counter()
    train = sample(TRAIN, 950, args.seed)
    valid = sample(DEV, 110, args.seed + 1)
    x, y = map(torch.from_numpy, train)
    u, v = map(torch.from_numpy, valid)
    net = nn.Sequential(
        nn.Linear(SIZE, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, len(SYMBOLS))
    )
    opt = ShiraStep(net.parameters(), lr=0.003)
    data = {
        "seed": args.seed,
        "optimizer": "ShiraStep",
        "lr": 0.003,
        "n": len(y),
        "fonts_train": TRAIN,
        "fonts_dev": DEV,
        "parameters": sum(p.numel() for p in net.parameters()),
        "torch": torch.__version__,
        "initial": metrics(net(u).softmax(1).detach().numpy(), v.numpy()),
        "epochs": [],
    }
    best = -1
    for epoch in range(1, args.epochs + 1):
        for i in torch.randperm(len(y)).split(192):
            loss = nn.functional.cross_entropy(net(x[i]), y[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            row = metrics(net(u).softmax(1).numpy(), v.numpy())
            row["epoch"] = epoch
            data["epochs"].append(row)
            score = row["correct"] - 2 * row["wrong_confident"]
            if score > best:
                best = score
                data["best_epoch"] = epoch
                np.savez_compressed(
                    args.out,
                    w=net[0].weight.numpy().T.astype("f2"),
                    b=net[0].bias.numpy().astype("f2"),
                    v=net[2].weight.numpy().T.astype("f2"),
                    c=net[2].bias.numpy().astype("f2"),
                )
        print(row, flush=True)
    data["export"] = metrics(Initial(args.out).scores(valid[0]), valid[1])
    data["seconds"] = round(time.perf_counter() - start, 3)
    data["sha256"] = hashlib.sha256(args.out.read_bytes()).hexdigest()
    args.report.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
