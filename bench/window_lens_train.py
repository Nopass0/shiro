"""Teach the small caption reader to recover from camera resampling.

This adapter never opens a photograph or a target list. Instances are rendered
from the same public vocabulary and fonts as the caption reader, then sampled
at different pixel phases, sizes, angles and JPEG quality settings.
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
from onnx import numpy_helper

from bench.window_caption_train import (
    FONTS,
    ROOT,
    Batches,
    digest,
    exact,
    glyphs,
    layers,
    load_net,
    parity,
    words,
)
from scripts.get_data import CORPORA
from shira.optim import optimizer
from shira.quick_ocr import prepare

SOURCE = Path("models/window_caption.onnx")
WEIGHTS = "8a68138dd75c537be6d65a016659e6d198c25b0e674bf94b56b28552fc8ab4f3"


def export(net, model):
    targets = {v.name: v for v in model.graph.initializer}
    for op, ids in layers(net, model):
        for parameter, name in zip((op.weight, op.bias), ids, strict=True):
            targets[name].CopyFrom(
                numpy_helper.from_array(parameter.detach().numpy(), name)
            )
    model.doc_string = (
        "Shiro resampled caption reader, dynamic widths divisible by four."
    )
    onnx.checker.check_model(model)
    return model.SerializeToString()


class LensBatches(Batches):
    def phrase(self):
        r = self.rng.random()
        if r < 0.38:
            return super().phrase()
        vocab = self.choose((self.ru, self.en, self.en))
        a = self.choose(vocab)
        if r < 0.60:
            b = self.choose(vocab)
            phrase = a[:7] + " " + b[:8]
        elif r < 0.80:
            n = int(self.rng.integers(10, 990))
            phrase = a[:8] + self.choose([" ", " ", "-", "."]) + str(n)
        else:
            phrase = a
            if r < 0.845:
                phrase += self.choose([".com", ".exe", ".org", ".txt"])
            elif r < 0.92:
                phrase = "".join(
                    self.choose(string.ascii_lowercase)
                    for _ in range(int(self.rng.integers(3, 11)))
                )
        case = self.rng.random()
        return (
            phrase.upper() if case < 0.23 else phrase.title() if case < 0.8 else phrase
        )

    def image(self, phrase):
        if self.rng.random() < 0.12 or "₽" in phrase:
            return super().image(phrase)
        u = self.rng.uniform
        font = glyphs(self.choose(FONTS), int(self.rng.integers(19, 32)))
        self.canvas.paste(0, (0, 0, *self.canvas.size))
        self.draw.text((10, 46), phrase, font=font, anchor="ls", fill=255)
        l, t, r, b = self.canvas.getbbox()
        if r + 4 > self.canvas.width:
            return None
        # Keep the original font's x-height. Draw a distribution of residual
        # slopes after imperfect image rectification. Blur pixels before the
        # final decimation to approximate the integration area of the sensor.
        h = b - t
        sensor_h = np.exp(u(np.log(4.75), np.log(16.5)))
        sy = min(1.0, sensor_h / max(1, h))
        sx = sy * u(0.73, 1.32)
        w = math.ceil((r - l) * sx)
        size = (w + 6, math.ceil(h * sy) + 6)
        slope = u(-0.14, 0.14) * min(1.0, h * sy / max(1, w))
        phase_x, phase_y = u(-0.5, 0.5, size=2)
        m = np.float32(
            [
                [sx, 0, 3 - sx * l + phase_x],
                [
                    slope * sx,
                    sy,
                    3 - sy * t - slope * (l + r) * sx * 0.5 + phase_y,
                ],
            ]
        )
        high = cv2.warpAffine(
            np.asarray(self.canvas), 2 * m, tuple(v * 2 for v in size)
        )
        small = cv2.resize(high, size, interpolation=cv2.INTER_AREA)
        if u() < 0.84:
            small = cv2.GaussianBlur(small, (3, 3), u(0.25, 0.68))
        contrast = u(65, 255)
        base = u(0, 255 - contrast)
        shot = np.float32(small) * (contrast / 255) + base
        if u() < 0.5:
            shot = 255 - shot
        if u() < 0.52:
            shot += self.rng.normal(0, u(0.7, 5.5), shot.shape)
        shot = np.uint8(np.clip(shot, 0, 255))
        if u() < 0.44:
            ok, buf = cv2.imencode(
                ".jpg", shot, [cv2.IMWRITE_JPEG_QUALITY, int(u(59, 99))]
            )
            if not ok:
                raise ValueError("JPEG encoding failed")
            shot = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        if u() < 0.70:
            factor = u(1.1, 2.0)
            shot = cv2.resize(
                shot, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC
            )
            shot = cv2.addWeighted(
                shot, 1.5, cv2.GaussianBlur(shot, (5, 5), 1.0), -0.5, 0
            )
        height = int(self.choose([17, 19, 22, 22, 22, 25]))
        return prepare(shot, (0, 0, shot.shape[1], shot.shape[0]), height, 177)


def train(output, report, *, seed=890427, steps=2800, batch=32, lr=0.000125):
    start = time.monotonic()
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(seed)
    if digest(SOURCE) != WEIGHTS:
        raise ValueError("expected the folded caption checkpoint")
    model = onnx.load(SOURCE)
    net = load_net(model)
    terms = words()
    dev = LensBatches(terms, True, seed + 1)
    batches = LensBatches(terms, False, seed)
    valid = [dev.batch(32) for _ in range(24)]
    plain = Batches(terms, True, seed + 2)
    control = [plain.batch(32) for _ in range(8)]
    reference = valid[0][0][:6]
    log = {
        "seed": seed,
        "steps": steps,
        "batch": batch,
        "lr": lr,
        "optimizer": "ShiraStep",
        "qa_sha256": CORPORA["qa"][-1],
        "words": len(terms),
        "fonts": {f: digest(ROOT / f) for f in FONTS},
        "initial_sha256": WEIGHTS,
        "parameters": sum(p.numel() for p in net.parameters()),
        "transfer_error": parity(net, SOURCE, reference),
        "validation": [],
    }
    print(
        "loaded", log["parameters"], "initial error", log["transfer_error"], flush=True
    )
    opt = optimizer("shira", net.parameters(), lr)
    loss = torch.nn.CTCLoss(blank=0, zero_infinity=True)
    full = torch.full((batch,), 48, dtype=torch.long)
    best = -1
    for step in range(steps + 1):
        if step:
            x, y, length, _ = batches.batch(batch)
            error = loss(net(x).log_softmax(-1).transpose(0, 1), y, full, length)
            opt.zero_grad(set_to_none=True)
            error.backward()
            opt.step()
        if step in (0, 25, steps) or step % 100 == 0:
            value, n = exact(net, valid)
            plain_right, plain_n = exact(net, control)
            heartbeat = {
                "step": step,
                "right": value,
                "n": n,
                "plain": plain_right,
                "plain_n": plain_n,
            }
            if step:
                heartbeat["batch_loss"] = round(float(error.detach()), 6)
            log["validation"].append(heartbeat)
            print(heartbeat, "seconds", round(time.monotonic() - start, 1), flush=True)
            if value > best:
                best = value
                data = export(net, model)
                log["best_step"] = step
                log["max_export_error"] = max(
                    parity(net, data, reference[:, :, :, :width])
                    for width in (80, 144, 192)
                )
                output.write_bytes(data)
                log["sha256"] = digest(output)
            report.write_text(json.dumps(log, indent=2) + "\n", encoding="utf8")
    return log


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=2800)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=0.000125)
    a = parser.parse_args()
    train(a.out, a.report, steps=a.steps, batch=a.batch, lr=a.lr)
