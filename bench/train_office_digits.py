"""Классификатор цифр для независимой сверки целого числа в мелком шрифте."""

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

from bench.train_office_initial import DEV, FONTS, TRAIN, metrics
from integrations.office.digits import DIGITS, EXTRA, HIDDEN, SIZE, Digits, vector
from shira.optim import ShiraStep

TRAIN = (
    *TRAIN,
    "dejavu/DejaVuSansCondensed.ttf",
    "noto/NotoSansDisplay-Bold.ttf",
    "open-sans/OpenSans-Light.ttf",
    "liberation/LiberationSans-Bold.ttf",
)


def bank(fonts):
    glyphs = [[] for _ in range(DIGITS)]
    for p in fonts:
        for n in range(10, 21):
            font = ImageFont.truetype(str(FONTS / p), n)
            for digit, images in enumerate(glyphs):
                for mode in ("1", "L"):
                    mask = font.getmask(str(digit), mode=mode)
                    strip = np.asarray(mask, dtype="B").reshape(mask.size[::-1])
                    images.append(
                        cv2.copyMakeBorder(
                            strip, 4, 4, 4, 4, cv2.BORDER_CONSTANT, value=0
                        )
                    )
    return glyphs


def sample(fonts, per_class, seed):
    rng = random.Random(seed)
    glyphs = bank(fonts)
    x = np.empty((DIGITS * per_class, SIZE + EXTRA), dtype="f")
    y = np.repeat(np.arange(DIGITS), per_class)
    for i, j in enumerate(y):
        for _ in range(30):
            patch = rng.choice(glyphs[j])
            if rng.random() < 0.78:
                matrix = np.float32(
                    [
                        [
                            rng.uniform(0.83, 1.15),
                            rng.uniform(-0.048, 0.048),
                            rng.uniform(-0.5, 0.5),
                        ],
                        [0, rng.uniform(0.90, 1.07), rng.uniform(-0.45, 0.45)],
                    ]
                )
                transform = (
                    cv2.INTER_NEAREST if rng.random() < 0.22 else cv2.INTER_LINEAR
                )
                patch = cv2.warpAffine(
                    patch,
                    matrix,
                    (patch.shape[1] + 2, patch.shape[0] + 2),
                    flags=transform,
                )
            if rng.random() < 0.43:
                patch = cv2.threshold(
                    patch, rng.randint(60, 158), 255, cv2.THRESH_BINARY
                )[1]
            if rng.random() < 0.14:
                patch = cv2.GaussianBlur(patch, (3, 3), rng.uniform(0.3, 0.76))
            features = vector(patch)
            if features is not None:
                x[i] = features
                break
        else:
            raise RuntimeError("Не получены примеры для цифры.")
    return x, y


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--report", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=275801)
    cli.add_argument("--epochs", type=int, default=23)
    cli.add_argument("--extra-font", type=Path, action="append", default=[])
    cli.add_argument("--per-class", type=int, default=3600)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    start = time.perf_counter()
    fonts = (*TRAIN, *(f.resolve() for f in args.extra_font))
    if any(f.resolve() in (FONTS / p for p in DEV) for f in args.extra_font):
        raise ValueError("Дополнительный шрифт входит в валидацию.")
    train = sample(fonts, args.per_class, args.seed)
    valid = sample(DEV, 720, args.seed + 1)
    x, y = map(torch.from_numpy, train)
    u, v = map(torch.from_numpy, valid)
    net = nn.Sequential(
        nn.Linear(SIZE + EXTRA, HIDDEN), nn.ReLU(), nn.Linear(HIDDEN, DIGITS)
    )
    opt = ShiraStep(net.parameters(), lr=0.003)
    report = {
        "seed": args.seed,
        "optimizer": "ShiraStep",
        "lr": 0.003,
        "train_fonts": TRAIN,
        "extra_train_fonts": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in args.extra_font
        },
        "per_class": args.per_class,
        "validation_fonts": DEV,
        "train": len(y),
        "validation": len(v),
        "parameters": sum(q.numel() for q in net.parameters()),
        "torch": torch.__version__,
        "epochs": [],
    }
    best = -10000
    for epoch in range(1, args.epochs + 1):
        for idx in torch.randperm(len(y)).split(224):
            pred = net(x[idx])
            loss = nn.functional.cross_entropy(pred, y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            p = net(u).softmax(1)
            row = metrics(p.numpy(), v.numpy())
            row["epoch"] = epoch
            report["epochs"].append(row)
            score = row["correct"] - 2 * row["wrong_confident"]
            if score > best:
                best = score
                report["best_epoch"] = epoch
                np.savez_compressed(
                    args.out,
                    w=net[0].weight.numpy().T.astype("f2"),
                    b=net[0].bias.numpy().astype("f2"),
                    v=net[2].weight.numpy().T.astype("f2"),
                    c=net[2].bias.numpy().astype("f2"),
                )
            print(row, flush=True)
    report["export"] = metrics(Digits(args.out).scores(valid[0]), valid[1])
    report["seconds"] = round(time.perf_counter() - start, 3)
    report["sha256"] = hashlib.sha256(args.out.read_bytes()).hexdigest()
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
