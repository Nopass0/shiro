"""Дополнительное чтение неуверенных цифр по отдельным синтетическим глифам.

Нет обучения на итогах, строках, пользовательских документах и проверочных
кадрах. Для выбора эпохи оставлены нечётные размеры шрифта. Рисунки цифр,
уже попавшие в обучение, не используются для валидации.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn

from integrations.office.pair_pixels import vector
from shira.optim import optimizer

from .office_pair_variants import FONTS, digest
from .train_office_pair_pixels import measure
from .train_read import serialize


def glyphs(fonts, sizes, exclude=()):
    samples = {}
    for path in FONTS:
        for size in sizes:
            font = ImageFont.truetype(str(fonts / path), size)
            for digit in range(10):
                for dx in (0.0, 0.5):
                    surface = Image.new("L", (50, 56))
                    ImageDraw.Draw(surface).text(
                        (8 + dx, 4), str(digit), font=font, fill=255
                    )
                    raster = np.asarray(surface)
                    for blur in (0, 0.48):
                        patch = (
                            cv2.GaussianBlur(raster, (3, 3), blur) if blur else raster
                        )
                        ink = cv2.convertScaleAbs(patch, alpha=255 / int(patch.max()))
                        for threshold in (76, 108, 147):
                            y, x = np.where(ink >= threshold)
                            if np.ptp(y) < 6:
                                continue
                            raw = ink[y.min() : y.max() + 1, x.min() : x.max() + 1]
                            v = vector(raw)
                            k = v.tobytes()
                            if k in exclude:
                                continue
                            if k in samples and samples[k][1] != digit:
                                raise ValueError(
                                    "Два разных символа имеют один рисунок"
                                )
                            samples[k] = (v, digit)
    x, y = zip(*samples.values(), strict=True)
    return np.stack(x), np.array(y, np.int64), samples.keys()


def train(fonts, path, report):
    seed = 2057263
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cv2.setNumThreads(1)
    x, y, keys = glyphs(fonts, range(12, 33, 2))
    vx, vy, _ = glyphs(fonts, range(13, 32, 2), keys)
    model = nn.Sequential(nn.Linear(141, 48), nn.ReLU(), nn.Linear(48, 10))
    step = optimizer("shira", model.parameters(), 0.004)
    tx, ty = torch.from_numpy(x), torch.from_numpy(y)
    weights = torch.bincount(ty).float().rsqrt()
    best = None
    history = []
    for epoch in range(61):
        if epoch:
            for idx in torch.randperm(len(tx)).split(96):
                step.zero_grad(set_to_none=True)
                logits = model(
                    (tx[idx] + 0.026 * torch.randn_like(tx[idx])).clamp(0, 1.1)
                )
                loss = nn.functional.cross_entropy(logits, ty[idx], weight=weights)
                loss.backward()
                step.step()
        if epoch % 5:
            continue
        candidate = serialize(model)
        val = measure(vx, vy, candidate)
        row = {
            "epoch": epoch,
            "train": measure(x, y, candidate),
            "validation": val,
        }
        history.append(row)
        quality = (val["confident_errors"], val["wrong"], val["weak"], val["log_loss"])
        if best is None or quality < best[0]:
            best = (quality, row, candidate)
    _, selected, state = best
    np.savez_compressed(path, **state)
    result = {
        "seed": seed,
        "train": len(y),
        "validation": len(vy),
        "sha256": digest(path.read_bytes()),
        "bytes": path.stat().st_size,
        "fonts": {name: digest((fonts / name).read_bytes()) for name in FONTS},
        "layers": [141, 48, 10],
        "parameters": sum(v.size for v in state.values()),
        "optimizer": "ShiraStep",
        "step": 0.004,
        "batch": 96,
        "history": history,
        "best": selected,
    }
    report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(len(y), len(vy), selected, result["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fonts", type=Path, default=Path("/usr/share/fonts/truetype"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    train(args.fonts, args.weights, args.report)
