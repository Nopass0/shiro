"""Train a small independent verifier for printed dates, amounts and numbers."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn

from bench.window_caption_train import FONTS, ROOT, digest, glyphs
from shira.optim import optimizer
from shira.quick_ocr import prepare
from shira.train_print import Unit, conv
from shira.window_numbers import SYMBOLS, WIDTH, decode
from shira.window_units import session

FACES = tuple(
    dict.fromkeys(
        FONTS
        + (
            "dejavu/DejaVuSansMono.ttf",
            "liberation/LiberationMono-Bold.ttf",
            "dejavu/DejaVuSerif-Bold.ttf",
        )
    )
)
RUBLES = tuple(f for f in FACES if f.startswith("dejavu/"))


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            conv(1, 12, stride=2),
            conv(12, 20, stride=2),
            Unit(20),
            conv(20, 28, stride=(2, 1)),
            Unit(28),
            conv(28, 32, stride=(2, 1)),
            nn.Conv2d(32, 48, (2, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.Conv2d(48, len(SYMBOLS) + 1, 1),
        )

    def forward(self, x):
        return self.net(x)[:, :, 0].transpose(1, 2)


class Data:
    def __init__(self, seed, valid=False):
        self.rng = np.random.default_rng(seed)
        self.valid = valid
        self.canvas = Image.new("L", (620, 68))
        self.draw = ImageDraw.Draw(self.canvas)

    def choose(self, seq):
        return seq[int(self.rng.integers(len(seq)))]

    def token(self):
        rng = self.rng
        u = rng.random()
        if u < 0.31:
            y = rng.integers(1950, 2099)
            m, d = rng.integers(1, 13), rng.integers(1, 32)
            if rng.random() < 0.27:
                return f"{y}-{m:02d}-{d:02d}"
            sep = self.choose(".../-")
            return f"{d:02d}{sep}{m:02d}{sep}{y}"
        if u < 0.77:
            integer = str(rng.integers(10 ** int(rng.integers(1, 8))))
            if rng.random() < 0.6:
                integer = f"{int(integer):,}".replace(",", " ")
            prefix = self.choose(("", "", "", "", "", "-", "+"))
            cents = self.choose(",.") + f"{rng.integers(100):02d}"
            unit = self.choose(("", "", "", "", " ₽", "₽", " $", " €", "$", "€"))
            return prefix + integer + cents + unit
        if u < 0.91:
            return "".join(
                self.choose("0123456789") for _ in range(rng.integers(3, 10))
            )
        # An invalid crop must not turn into a valid amount by deleting a
        # percent sign, a footnote, a letter, or the rest of a timestamp.
        sign = self.choose("ррPРЗOоХАФвIlS₽.,/%*?:)")
        return f"{rng.integers(49999)}{self.choose('.,:')}{rng.integers(100):02d}{sign}"

    def render(self):
        phrase = self.token()
        rng = self.rng
        face = self.choose(RUBLES if "₽" in phrase else FACES)
        # Separate nominal font sizes for training and development.
        size = int(
            self.choose(
                (14, 17, 20, 23, 27, 31)
                if self.valid
                else (12, 13, 15, 16, 18, 19, 21, 22, 24, 25, 26, 28, 29, 32, 33)
            )
        )
        self.canvas.paste(0, (0, 0, *self.canvas.size))
        self.draw.text((8, 48), phrase, font=glyphs(face, size), fill=255, anchor="ls")
        x, y, r, b = self.canvas.getbbox()
        im = np.asarray(self.canvas.crop((x - 3, y - 3, r + 3, b + 3)))
        if rng.random() < 0.32:
            im = cv2.resize(
                im,
                None,
                fx=rng.uniform(0.81, 1.22),
                fy=1,
                interpolation=cv2.INTER_LINEAR,
            )
        if rng.random() < 0.42:
            im = cv2.GaussianBlur(im, (3, 3), rng.uniform(0.41, 0.82))
        im = np.uint8((im.astype(np.float32) / 255) ** rng.uniform(0.61, 1.52) * 255)
        if rng.random() < 0.12:
            im = np.uint8(im >= rng.uniform(75, 155)) * 255
        patch = prepare(
            im, (0, 0, *im.shape[::-1]), int(rng.integers(16, 28)), WIDTH - 12
        )
        label = [1 + SYMBOLS.index(c if c in SYMBOLS else "#") for c in phrase]
        return patch, label

    def batch(self, n):
        x = np.zeros((n, 1, 32, WIDTH), np.float32)
        y = np.zeros((n, 18), np.int64)
        expected = []
        lengths = []
        for i in range(n):
            for _ in range(8):
                patch, label = self.render()
                if patch is not None:
                    break
            else:
                raise RuntimeError("No readable ink")
            h, w = patch.shape
            a = (32 - h) // 2 + int(self.rng.integers(-1, 2))
            b = int(self.rng.integers(4, 7))
            x[i, 0, a : a + h, b : b + w] = patch / 255
            y[i, : len(label)] = label
            lengths.append(len(label))
            expected.append("".join(SYMBOLS[k - 1] for k in label))
        return torch.from_numpy(x), torch.from_numpy(y), torch.tensor(lengths), expected


@torch.inference_mode()
def measure(net, validation):
    net.eval()
    exact = wrong_high = accepted = n = 0
    for x, _, _, expected in validation:
        for s, (ans, p) in zip(expected, decode(net(x).numpy()), strict=True):
            n += 1
            exact += s == ans
            if p >= 0.78:
                accepted += 1
                wrong_high += ans != s
    return {"n": n, "exact": exact, "p078": accepted, "p078_wrong": wrong_high}


@torch.inference_mode()
def export(net, path, sample):
    net.eval()
    torch.onnx.export(
        net,
        sample,
        path,
        opset_version=17,
        input_names=["ink"],
        output_names=["scores"],
        dynamic_axes={"ink": {0: "batch"}, "scores": {0: "batch"}},
        dynamo=False,
    )
    error = float(
        np.max(
            np.abs(
                net(sample).numpy()
                - session(path).run(None, {"ink": sample.numpy()})[0]
            )
        )
    )
    if not error < 0.001:
        raise ValueError("Bad export")
    return error


def train(path, report, steps=4200, n=40, seed=103245, lr=0.0021):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = Reader().to(memory_format=torch.channels_last)
    start = time.monotonic()
    data = Data(seed)
    dev = Data(seed + 1, True)
    validation = [dev.batch(40) for _ in range(20)]
    log = {
        "seed": seed,
        "steps": steps,
        "batch": n,
        "lr": lr,
        "optimizer": "ShiraStep",
        "symbols": SYMBOLS,
        "parameters": sum(p.numel() for p in net.parameters()),
        "fonts": {p: digest(ROOT / p) for p in FACES},
        "validation": [],
    }
    print("Parameters", log["parameters"], flush=True)
    opt = optimizer("shira", net.parameters(), lr)
    loss = nn.CTCLoss(blank=0, zero_infinity=True)
    full = torch.full((n,), WIDTH // 4, dtype=torch.long)
    best = -1
    for i in range(steps + 1):
        if i:
            net.train()
            x, y, lengths, _ = data.batch(n)
            for g in opt.param_groups:
                g["lr"] = (
                    lr
                    * min(i / 100.0, 1.0)
                    * (0.09 + 0.91 * 0.5 * (1 + math.cos(math.pi * i / steps)))
                )
            err = loss(net(x).log_softmax(-1).transpose(0, 1), y, full, lengths)
            opt.zero_grad(set_to_none=True)
            err.backward()
            opt.step()
        if i in (0, 50, steps) or i % 200 == 0:
            record = {"step": i, **measure(net, validation)}
            if i:
                record["loss"] = round(float(err.detach()), 6)
            log["validation"].append(record)
            print(record, round(time.monotonic() - start, 1), flush=True)
            quality = record["exact"] - 2 * record["p078_wrong"]
            if quality > best and i:
                best = quality
                log["best_step"] = i
                log["max_export_error"] = export(net, path, validation[0][0][:5])
                log["sha256"] = digest(path)
            report.write_text(
                json.dumps(log, ensure_ascii=False, indent=2) + "\n", "utf8"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--steps", type=int, default=4200)
    a = p.parse_args()
    train(a.weights, a.report, a.steps)
