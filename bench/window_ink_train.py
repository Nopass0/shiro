"""Adapt Shiro's CTC network on renderings with camera and border artefacts.

No real evaluation photos, OCR suggestions, identities or screen labels enter
these batches. The log records font, vocabulary and predecessor hashes.
"""

from __future__ import annotations

import argparse
import json
import math
import string
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import torch

from bench.window_caption_train import (
    FONTS,
    ROOT,
    Batches,
    digest,
    exact,
    glyphs,
    load_net,
    parity,
    words,
)
from bench.window_lens_train import LensBatches, export
from scripts.get_data import CORPORA
from shira.optim import optimizer
from shira.quick_ocr import prepare
from shira.window_ink import surface

SOURCE = Path("models/window_lens.onnx")
EXPECTED = "582a331e261c1ad4f7c0597b82ef4c9b41ff0e34b5bc8a2d6fae316617d898bb"
FACES = FONTS + (
    "liberation/LiberationSans-Italic.ttf",
    "liberation/LiberationSans-BoldItalic.ttf",
    "liberation/LiberationSerif-Italic.ttf",
    "dejavu/DejaVuSansCondensed.ttf",
    "dejavu/DejaVuSansCondensed-Bold.ttf",
    "open-sans/OpenSans-CondBold.ttf",
    "open-sans/OpenSans-Light.ttf",
    "open-sans/OpenSans-Semibold.ttf",
    "open-sans/OpenSans-Italic.ttf",
)


class ThroughGlass(LensBatches):
    def phrase(self):
        v = self.rng.random()
        if v < 0.42:
            return super().phrase()
        if v < 0.54:
            word = self.choose(self.ru)
        elif v < 0.80:
            word = self.choose(self.en)
            if self.rng.random() < 0.45:
                word += " " + self.choose(self.en)[:7]
        else:
            a = self.choose(self.en)
            b = self.choose(self.en)
            n = int(self.rng.integers(2, 6))
            word = a[:n] + b[-int(self.rng.integers(2, 7)) :]
            if self.rng.random() < 0.25:
                word += self.choose(string.digits)
        x = self.rng.random()
        word = word[:17].strip()
        return word.upper() if x < 0.22 else word.title() if x < 0.80 else word

    def image(self, phrase):
        u = self.rng.uniform
        if u() < 0.17 or "₽" in phrase:
            return super().image(phrase)
        face = self.choose(FACES)
        size = int(self.rng.integers(15, 33))
        self.canvas.paste(0, (0, 0, *self.canvas.size))
        self.draw.text((10, 46), phrase, font=glyphs(face, size), anchor="ls", fill=255)
        l, t, r, b = self.canvas.getbbox()
        if r > self.canvas.width - 4:
            return None
        # Camera captures display-grid rendering then resamples a tilted
        # crop. The final local affine deskew is slightly imperfect.
        h = b - t
        out_h = math.exp(u(math.log(5), math.log(17)))
        sy = out_h / h
        sx = sy * u(0.68, 1.30)
        out_w = (r - l) * sx
        if out_w < 6:
            return None
        pad = u(0.13, 0.34) * out_h
        width = round(out_w + 2 * pad)
        height = round(out_h + 2 * pad)
        shear = u(-0.27, 0.27)
        skew = u(-0.23, 0.23) * out_h / max(out_h, out_w)
        xoff = u(-0.09, 0.09) * out_h
        yoff = u(-0.09, 0.09) * out_h
        matrix = np.float32(
            [
                [sx, shear * sy, pad + xoff - l * sx - (t + h * 0.5) * shear * sy],
                [skew * sx, sy, pad + yoff - skew * (l + r) * 0.5 * sx - sy * t],
            ]
        )
        source = np.asarray(self.canvas)
        hi = cv2.warpAffine(
            source, 2 * matrix, (2 * width, 2 * height), flags=cv2.INTER_LINEAR
        )
        if u() < 0.36:
            kernel = np.ones(self.choose(((2, 1), (1, 2), (2, 2))), np.uint8)
            hi = cv2.dilate(hi, kernel)
        sample = cv2.resize(hi, (width, height), interpolation=cv2.INTER_AREA)
        contrast = u(38, 232)
        bg = u(0, 255 - contrast)
        image = bg + sample.astype(np.float32) * (contrast / 255)
        if u() < 0.62:
            image = 255 - image
        if u() < 0.45:
            image += (
                np.linspace(-1, 1, width, dtype=np.float32)[None, :]
                * u(-0.38, 0.38)
                * contrast
            )
        if u() < 0.42:
            side = self.choose(["left", "right", "top", "bottom"])
            k = max(1, round(pad * u(0.19, 0.64)))
            color = u(0, 255)
            if side == "left":
                image[:, :k] = color
            if side == "right":
                image[:, -k:] = color
            if side == "top":
                image[:k] = color
            if side == "bottom":
                image[-k:] = color
        if u() < 0.38:
            y = np.arange(height, dtype=np.float32)
            image += u(1, 9) * np.sin(y[:, None] * u(0.9, 3) + u(0, 6))
        if u() < 0.83:
            image = cv2.GaussianBlur(image, (5, 5), u(0.36, 1.05), sigmaY=u(0.35, 0.98))
        if u() < 0.42:
            image += self.rng.normal(0, u(1, 6), image.shape)
        image = np.uint8(np.clip(image, 0, 255))
        if u() < 0.5:
            ok, buff = cv2.imencode(
                ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, int(u(59, 99))]
            )
            if not ok:
                raise ValueError("JPEG")
            image = cv2.imdecode(buff, cv2.IMREAD_GRAYSCALE)
        resized_h = max(12, min(46, height))
        resized_w = max(8, round(width * resized_h / height))
        image = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_CUBIC)
        if u() < 0.83:
            image = surface(image)
        return prepare(
            image,
            (0, 0, *image.shape[::-1]),
            int(self.choose([18, 21, 22, 22, 22, 24])),
            177,
        )


def train(out, report, steps=2500, batch=32, seed=197221, lr=0.000095):
    start = time.monotonic()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(seed)
    if digest(SOURCE) != EXPECTED:
        raise ValueError("Run from the camera CTC model")
    model = onnx.load(SOURCE)
    net = load_net(model)
    terms = words()
    sampler = ThroughGlass(terms, False, seed)
    difficult = ThroughGlass(terms, True, seed + 1)
    ordinary = LensBatches(terms, True, seed + 2)
    plain = Batches(terms, True, seed + 3)
    v = [difficult.batch(32) for _ in range(24)]
    u = [ordinary.batch(32) for _ in range(8)]
    a = [plain.batch(32) for _ in range(4)]
    ref = v[0][0][:6]
    log = {
        "seed": seed,
        "steps": steps,
        "batch": batch,
        "lr": lr,
        "optimizer": "ShiraStep",
        "qa_sha256": CORPORA["qa"][-1],
        "words": len(terms),
        "fonts": {p: digest(ROOT / p) for p in FACES},
        "source_sha256": EXPECTED,
        "parameters": sum(p.numel() for p in net.parameters()),
        "transfer_error": parity(net, SOURCE, ref),
        "validation": [],
    }
    opt = optimizer("shira", net.parameters(), lr)
    loss = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    full = torch.full((batch,), 48, dtype=torch.long)
    best = -1
    for i in range(steps + 1):
        if i:
            for group in opt.param_groups:
                group["lr"] = lr * (
                    0.22 + 0.78 * 0.5 * (1 + math.cos(math.pi * i / steps))
                )
            x, y, lengths, _ = sampler.batch(batch)
            err = loss(net(x).log_softmax(-1).transpose(0, 1), y, full, lengths)
            opt.zero_grad(set_to_none=True)
            err.backward()
            opt.step()
        if i in (0, 25, steps) or i % 100 == 0:
            record = {
                "step": i,
                "difficult": exact(net, v)[0],
                "ordinary": exact(net, u)[0],
                "plain": exact(net, a)[0],
            }
            if i:
                record["loss"] = round(float(err.detach()), 6)
            log["validation"].append(record)
            print(record, "seconds", round(time.monotonic() - start, 1), flush=True)
            score = (
                record["difficult"] + 0.34 * record["ordinary"] + 0.22 * record["plain"]
            )
            if score > best:
                best = score
                log["best_step"] = i
                data = export(net, model)
                out.write_bytes(data)
                log["sha256"] = digest(out)
                log["max_export_error"] = max(
                    parity(net, data, ref[:, :, :, :w]) for w in (80, 144, 192)
                )
            report.write_text(json.dumps(log, indent=2) + "\n", "utf8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=2500)
    args = ap.parse_args()
    train(args.out, args.report, steps=args.steps)
