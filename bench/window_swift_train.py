"""Train a compact text detector with subpixel output positions from scratch.

Only procedurally drawn captions and the earlier monitor training textures
enter the batches. Weight selection is on a fixed synthetic development set.
No labels, images or responses from the evaluation corpus are used here.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bench.window_caption_train import FONTS, ROOT, digest, words
from bench.window_ribbon_train import (
    H,
    Scenes,
    W,
    backgrounds,
    conv,
    losses,
    validate,
)
from scripts.get_data import CORPORA
from shira.optim import optimizer
from shira.window_units import session


class Detector(nn.Module):
    """Represent 4 by 4 input cells and emit four adjacent text vectors."""

    def __init__(self):
        super().__init__()
        self.fine = nn.Sequential(conv(1, 16, stride=4, kernel=5), conv(16, 16))
        self.context = nn.Sequential(
            conv(16, 32, stride=2), conv(32, 32), conv(32, 32), conv(32, 16)
        )
        self.head = nn.Sequential(
            conv(32, 16),
            conv(16, 16),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.PixelShuffle(2),
        )
        with torch.no_grad():
            # One logit for each parity of the output mask. Recycle
            # identical priors in every cell, not a grid-aligned bias.
            self.head[2].bias.zero_()
            self.head[2].bias[:4] = -2.2

    def forward(self, light):
        cells = self.fine(light)
        global_features = self.context(cells)
        low = F.interpolate(global_features, scale_factor=2, mode="nearest")
        return self.head(torch.cat((cells, low), 1))


class Changes(Scenes):
    """Occasionally reduce local contrast after subpixel camera motion."""

    def scene(self):
        image, target = super().scene()
        rng = self.rng
        if rng.uniform() < 0.48:
            # Fixed scale of the detector input, after local normalisation.
            # Partial glare reduces contrast without hiding all target ink.
            cx = rng.uniform(0, W)
            cy = rng.uniform(0, H)
            sx = rng.uniform(12, 105)
            sy = rng.uniform(12, 81)
            x = np.arange(W, dtype=np.float32)[None, :]
            y = np.arange(H, dtype=np.float32)[:, None]
            light = np.exp(-0.5 * ((x - cx) ** 2 / sx**2 + (y - cy) ** 2 / sy**2))
            image *= 1 - rng.uniform(0.22, 0.74) * light
        if rng.uniform() < 0.42:
            # Centred optical motion blur keeps every geometry target valid.
            dx, dy = rng.uniform(-1.40, 1.40, 2)
            matrix = np.float32([[1, 0, dx], [0, 1, dy]])
            left = cv2.warpAffine(image, matrix, (W, H))
            matrix[:, 2] *= -1.0
            right = cv2.warpAffine(image, matrix, (W, H))
            image = 0.48 * image + 0.26 * (left + right)
        if rng.uniform() < 0.45:
            image = -image
        return image, target


def export(net, filename, reference):
    net = net.eval()
    torch.onnx.export(
        net,
        reference,
        filename,
        input_names=["light"],
        output_names=["ribbons"],
        dynamic_axes={
            "light": {2: "height", 3: "width"},
            "ribbons": {2: "rows", 3: "cols"},
        },
        opset_version=17,
        dynamo=False,
    )
    reader = session(filename)
    gap = 0.0
    with torch.inference_mode():
        for x in (reference, reference[:, :, :120, :176], reference.repeat(1, 1, 2, 2)):
            expected = net(x).numpy()
            actual = reader.run(None, {"light": x.numpy()})[0]
            gap = max(gap, float(np.max(np.abs(expected - actual))))
    if gap >= 0.001:
        raise ValueError("Export mismatch")
    return gap


def train(output, report, *, seed=69131, steps=7600, batch=8, lr=0.0022):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(seed)
    net = Detector().to(memory_format=torch.channels_last)
    terms = words()
    textures = backgrounds()
    sampler = Changes(terms, False, seed, textures["train"])
    standard = Scenes(terms, True, 384762, textures["validation"])
    holdout = Changes(terms, True, seed + 1, textures["validation"])
    ordinary = [standard.batch(8) for _ in range(12)]
    altered = [holdout.batch(8) for _ in range(12)]
    reference = ordinary[0][0][:1]
    start = time.monotonic()
    log = {
        "seed": seed,
        "steps": steps,
        "batch": batch,
        "lr": lr,
        "sources": [
            "reports/panel_training_sources.json",
            "reports/panel_more_sources.json",
        ],
        "textures": {k: len(v) for k, v in textures.items()},
        "qa_sha256": CORPORA["qa"][-1],
        "fonts": {f: digest(ROOT / f) for f in FONTS},
        "optimizer": "ShiraStep",
        "parameters": sum(p.numel() for p in net.parameters()),
        "validation": [],
    }
    opt = optimizer("shira", net.parameters(), lr)
    best = float("inf")
    for step in range(steps + 1):
        if step:
            for group in opt.param_groups:
                group["lr"] = lr * (
                    0.10 + 0.90 * (1 + math.cos(math.pi * step / steps)) * 0.5
                )
            x, target = sampler.batch(batch)
            pred = net(x)
            loss = losses(pred, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if step % 200 == 0 or step in (25, 100, steps):
            first = validate(net, ordinary)
            second = validate(net, altered)
            measurement = {"step": step, "normal": first, "changes": second}
            log["validation"].append(measurement)
            print(
                measurement, "seconds", round(time.monotonic() - start, 1), flush=True
            )
            value = 0.6 * first[0] + 0.4 * second[0]
            if value < best:
                best = value
                log["best_step"] = step
                log["max_export_error"] = export(net, output, reference)
                log["sha256"] = digest(output)
                net.train()
            report.write_text(json.dumps(log, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=7600)
    args = ap.parse_args()
    train(args.out, args.report, steps=args.steps)
