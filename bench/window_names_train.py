"""Train an independent tiny CTC verifier for short document names.

All labels are randomly generated strings, including repeated characters,
special marks and standalone numbers. The training process never reads a
screenshot or dictionary from the native list challenge.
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
from PIL import Image, ImageDraw
from torch import nn

from bench.window_caption_train import FONTS, ROOT, digest, glyphs
from bench.window_names_read import ALPHABETS, SYMBOLS, WIDTH, decode
from bench.window_numbers_train import export
from shira.optim import optimizer
from shira.quick_ocr import prepare
from shira.train_print import Unit, conv

FACES = FONTS + (
    "dejavu/DejaVuSansMono.ttf",
    "dejavu/DejaVuSerif-Bold.ttf",
    "open-sans/OpenSans-Semibold.ttf",
)
VOWELS = ("eaoiuy", "оеаияыуэёю")


class Verifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.ops = nn.Sequential(
            conv(1, 12, stride=2),
            conv(12, 22, stride=2),
            Unit(22),
            conv(22, 32, stride=(2, 1)),
            Unit(32),
            conv(32, 40, stride=(2, 1)),
            Unit(40),
            nn.Conv2d(40, 64, (2, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.Conv2d(64, len(SYMBOLS) + 1, 1),
        )

    def forward(self, x):
        return self.ops(x)[:, :, 0].transpose(1, 2)


class Patches:
    def __init__(self, seed, validation=False):
        self.rng = np.random.default_rng(seed)
        self.valid = validation
        self.canvas = Image.new("L", (540, 64))
        self.draw = ImageDraw.Draw(self.canvas)

    def pick(self, seq):
        return seq[int(self.rng.integers(len(seq)))]

    def token(self):
        rng = self.rng
        if rng.random() < 0.19:
            n = int(rng.integers(3, 8))
            return f"{rng.integers(10**n):0{n}}"
        lang = int(rng.integers(2))
        n = int(rng.integers(4, 12))
        vowels = VOWELS[lang]
        alphabet = ALPHABETS[lang]
        consonants = "".join(c for c in alphabet if c not in vowels)
        letters = []
        for j in range(n):
            chars = alphabet
            if j and rng.random() < 0.62:
                chars = vowels if letters[-1] not in vowels else consonants
            letters.append(self.pick(chars))
        if rng.random() < 0.35:
            k = int(rng.integers(1, n))
            letters[k] = letters[k - 1]
        if rng.random() < 0.08:
            letters[int(rng.integers(1, n))] = self.pick("-./_#%?")
        word = "".join(letters)
        return word.capitalize() if rng.random() < 0.8 else word

    def render(self):
        text = self.token()
        rng = self.rng
        face = self.pick(FACES)
        size = int(
            self.pick(
                (15, 19, 22, 26)
                if self.valid
                else (13, 14, 16, 17, 18, 20, 21, 23, 24, 25, 27, 28, 29, 32)
            )
        )
        self.canvas.paste(0, (0, 0, *self.canvas.size))
        self.draw.text((8, 43), text, font=glyphs(face, size), fill=255, anchor="ls")
        x, y, r, b = self.canvas.getbbox()
        im = np.asarray(self.canvas.crop((x - 3, y - 3, r + 3, b + 3)))
        if rng.random() < 0.24:
            im = cv2.GaussianBlur(im, (3, 3), rng.uniform(0.39, 0.82))
        im = np.uint8((im.astype(np.float32) / 255) ** rng.uniform(0.57, 1.58) * 255)
        if rng.random() < 0.09:
            im = np.uint8(im >= rng.uniform(65, 165)) * 255
        if rng.random() < 0.31:
            im = cv2.resize(im, None, fx=rng.uniform(0.78, 1.22), fy=1)
        ink = prepare(
            im, (0, 0, *im.shape[::-1]), int(rng.integers(17, 27)), WIDTH - 12
        )
        word = "".join(c if c in SYMBOLS else "#" for c in text.lower())
        return ink, word

    def batch(self, n):
        x = np.zeros((n, 1, 32, WIDTH), np.float32)
        y = np.zeros((n, 14), np.int64)
        expected, lengths = [], []
        for i in range(n):
            for _ in range(8):
                patch, text = self.render()
                if patch is not None:
                    break
            else:
                raise ValueError("Empty generated patches")
            h, w = patch.shape
            a = (32 - h) // 2 + int(self.rng.integers(-1, 2))
            b = int(self.rng.integers(4, 7))
            x[i, 0, a : a + h, b : b + w] = patch / 255
            y[i, : len(text)] = [SYMBOLS.index(c) + 1 for c in text]
            lengths.append(len(text))
            expected.append(text)
        return torch.from_numpy(x), torch.from_numpy(y), torch.tensor(lengths), expected


@torch.inference_mode()
def score(net, samples):
    net.eval()
    n = exact = wrong = certain = 0
    for x, _, _, expected in samples:
        for wanted, (word, p) in zip(expected, decode(net(x).numpy()), strict=True):
            n += 1
            exact += wanted == word
            certain += p >= 0.7
            wrong += p >= 0.7 and word != wanted
    return {"n": n, "exact": exact, "min070": certain, "min070_wrong": wrong}


def train(path, report, steps=6100, n=40, seed=587021, lr=0.0021):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = Verifier().to(memory_format=torch.channels_last)
    start = time.monotonic()
    data = Patches(seed)
    dev = Patches(seed + 1, True)
    samples = [dev.batch(n) for _ in range(24)]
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
    opt = optimizer("shira", net.parameters(), lr)
    loss = nn.CTCLoss(blank=0, zero_infinity=True)
    full = torch.full((n,), WIDTH // 4, dtype=torch.long)
    best = -math.inf
    for i in range(steps + 1):
        if i:
            net.train()
            x, y, lengths, _ = data.batch(n)
            for g in opt.param_groups:
                g["lr"] = (
                    lr
                    * min(i / 125.0, 1.0)
                    * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * i / steps)))
                )
            err = loss(net(x).log_softmax(-1).transpose(0, 1), y, full, lengths)
            opt.zero_grad(set_to_none=True)
            err.backward()
            opt.step()
        if i in (0, 50, steps) or i % 300 == 0:
            record = {"step": i, **score(net, samples)}
            if i:
                record["loss"] = round(float(err.detach()), 6)
            log["validation"].append(record)
            print(record, round(time.monotonic() - start, 1), flush=True)
            quality = record["exact"] - 2 * record["min070_wrong"]
            if quality > best and i:
                best = quality
                log["best_step"] = i
                log["max_export_error"] = export(net, path, samples[0][0][:5])
                log["sha256"] = digest(path)
            report.write_text(
                json.dumps(log, ensure_ascii=False, indent=2) + "\n", "utf8"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--steps", type=int, default=6100)
    a = p.parse_args()
    train(a.weights, a.report, a.steps)
