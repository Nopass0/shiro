"""Train a four-channel, half-resolution, rotation-aware line detector on CPU.

The network learns an inner text mask and predicts a signed centre offset,
local log-height and slope on the support of that mask. Targets never use
evaluation photographs, display captions or answers from another model.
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

from bench.window_caption_train import FONTS, ROOT, digest, glyphs, words
from bench.window_lens_train import LensBatches
from bench.window_panel_train import original
from scripts.get_data import CORPORA
from shira.optim import optimizer
from shira.window_ribbon import HEIGHT, STRIDE, contrast, session

W, H = 256, 128


def conv(first, last, *, stride=1, kernel=3):
    return nn.Sequential(
        nn.Conv2d(first, last, kernel, stride, kernel // 2, bias=False),
        nn.BatchNorm2d(last),
        nn.ReLU(inplace=True),
    )


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.fine = nn.Sequential(conv(1, 8, stride=2), conv(8, 8))
        self.middle = nn.Sequential(conv(8, 16, stride=2), conv(16, 16))
        self.context = nn.Sequential(conv(16, 24, stride=2), conv(24, 24), conv(24, 16))
        self.skip = nn.Sequential(conv(32, 16), conv(16, 12))
        self.head = nn.Sequential(conv(20, 12), conv(12, 8), nn.Conv2d(8, 4, 1))
        with torch.no_grad():
            self.head[-1].bias.zero_()
            self.head[-1].bias[0] = -2.2

    def forward(self, image):
        a = self.fine(image)
        b = self.middle(a)
        c = self.context(b)
        d = self.skip(
            torch.cat([b, F.interpolate(c, scale_factor=2, mode="nearest")], 1)
        )
        return self.head(
            torch.cat([a, F.interpolate(d, scale_factor=2, mode="nearest")], 1)
        )


def backgrounds():
    """Use texture from the known panel-training set only."""
    output = {"train": [], "validation": []}
    for _, group, img, _ in original():
        plane = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(plane, (W, H), interpolation=cv2.INTER_AREA)
        output[group].append(cv2.GaussianBlur(small, (9, 9), 2.3))
    return output


class Scenes(LensBatches):
    def __init__(self, terms, valid, seed, texture):
        super().__init__(terms, valid, seed)
        self.texture = texture
        self.x = (np.arange(W // 2, dtype=np.float32) * STRIDE + 0.5)[None, :]
        self.y = (np.arange(H // 2, dtype=np.float32) * STRIDE + 0.5)[:, None]

    def patch(self):
        phrase = self.phrase()
        face = self.choose(FONTS)
        size = int(self.rng.integers(13, 32))
        self.canvas.paste(0, (0, 0, *self.canvas.size))
        self.draw.text((10, 46), phrase, font=glyphs(face, size), anchor="ls", fill=255)
        plane = np.asarray(self.canvas.crop(self.canvas.getbbox()))
        h, w = plane.shape
        height = int(np.exp(self.rng.uniform(np.log(5.5), np.log(29))))
        width = int(w * height / h * self.rng.uniform(0.81, 1.28))
        if width <= height or width > W - 12:
            return None
        return cv2.resize(plane, (width, height), interpolation=cv2.INTER_AREA)

    def scene(self):
        rng = self.rng
        uniform = rng.uniform
        slope = uniform(-0.46, 0.46) if uniform() < 0.5 else uniform(-0.065, 0.065)
        bg = int(rng.integers(0, 98) if uniform() < 0.37 else rng.integers(146, 256))
        canvas = np.full((H, W), bg, np.uint8)
        # Sparse horizontal and vertical high-contrast strokes, marker boxes
        # and blobs deliberately lack labels. They are negative examples.
        for _ in range(int(rng.integers(9))):
            x, y = int(rng.integers(W)), int(rng.integers(H))
            fg = int(rng.integers(256))
            mode = uniform()
            if mode < 0.36:
                cv2.line(
                    canvas,
                    (x, y),
                    (x + int(rng.integers(36, W)), y),
                    fg,
                    int(rng.integers(1, 3)),
                )
            elif mode < 0.68:
                cv2.rectangle(
                    canvas,
                    (x, y),
                    (x + int(rng.integers(7, 130)), y + int(rng.integers(5, 91))),
                    fg,
                    1,
                )
            else:
                cv2.circle(canvas, (x, y), int(rng.integers(2, 18)), fg, -1)
        zones = []
        targets = []
        for _ in range(int(rng.integers(3, 12))):
            patch = self.patch()
            if patch is None:
                continue
            h, w = patch.shape
            for _ in range(8):
                left = int(rng.integers(3, W - w - 2))
                top = int(rng.integers(3, H - h - 2))
                if not any(
                    left + w > a and left < b and top + h > c and top < d
                    for a, b, c, d in zones
                ):
                    break
            else:
                continue
            amount = uniform(0.37, 1.0)
            if bg < 128:
                ink = bg + (255 - bg) * amount * patch / 255
            else:
                ink = bg - bg * amount * patch / 255
            canvas[top : top + h, left : left + w] = np.uint8(ink)
            # Horizontal gaps vary to teach separation of nearby words.
            zones.append((left - 4, left + w + 4, top - 2, top + h + 2))
            targets.append((left + 0.5 * (w - 1), top + 0.5 * (h - 1), w, h))
        angle = -math.degrees(math.atan(slope))
        matrix = cv2.getRotationMatrix2D(((W - 1) / 2, (H - 1) / 2), angle, 1.0)
        matrix[:, 2] += uniform(-0.5, 0.5, 2)
        canvas = cv2.warpAffine(canvas, matrix, (W, H), borderValue=bg)
        if uniform() < 0.86:
            alpha = uniform(0.04, 0.43)
            canvas = cv2.addWeighted(
                canvas, 1 - alpha, self.choose(self.texture), alpha, 0
            )
        if uniform() < 0.74:
            canvas = cv2.GaussianBlur(canvas, (3, 3), uniform(0.29, 0.89))
        if uniform() < 0.51:
            canvas = np.uint8(
                np.clip(
                    np.float32(canvas) + rng.normal(0, uniform(0.9, 5), canvas.shape),
                    0,
                    255,
                )
            )
        if uniform() < 0.35:
            ok, buf = cv2.imencode(
                ".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(52, 99))]
            )
            if not ok:
                raise ValueError("JPEG")
            canvas = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
        out = np.zeros((4, H // 2, W // 2), np.float32)
        cosine, sine = matrix[0, 0], matrix[1, 0]
        for x, y, w, h in targets:
            cx, cy = matrix @ [x, y, 1]
            X, Y = self.x - cx, self.y - cy
            along = cosine * X + sine * Y
            across = cosine * Y - sine * X
            mask = (np.abs(along) < max(1, w * 0.5 - h * 0.385)) & (
                np.abs(across) < h * 0.29
            )
            out[0, mask] = 1
            out[1, mask] = across[mask] / (h * cosine)
            out[2, mask] = math.log(h / HEIGHT)
            out[3, mask] = slope / 0.45
        return contrast(canvas), out

    def batch(self, count):
        xs, ys = zip(*(self.scene() for _ in range(count)), strict=True)
        x = torch.from_numpy(np.stack(xs))[:, None]
        y = torch.from_numpy(np.stack(ys))
        return x, y


def losses(pred, goal):
    mask = goal[:, 0]
    logits = pred[:, 0]
    prob = torch.sigmoid(logits)
    fg = mask.sum().clamp_min(1)
    ce = F.binary_cross_entropy_with_logits(logits, mask, reduction="none")
    cls = (ce * (prob - mask).abs() * (1 + 2 * mask)).mean()
    dice = 1 - (2 * (prob * mask).sum() + 1) / (prob.sum() + fg + 1)
    err = F.smooth_l1_loss(pred[:, 1:], goal[:, 1:], beta=0.15, reduction="none")
    reg = err.mul(mask[:, None]).sum((0, 2, 3)) / fg
    return 2.0 * cls + dice + 1.5 * reg[0] + 0.5 * reg[1] + 0.35 * reg[2]


@torch.inference_mode()
def validate(net, valid):
    net.eval()
    score = []
    for x, y in valid:
        z = net(x)
        value = losses(z, y).item()
        active = z[:, 0] > 0
        fg = y[:, 0] > 0
        p = (active & fg).sum().item()
        precision = p / max(1, active.sum().item())
        recall = p / max(1, fg.sum().item())
        score.append((value, precision, recall))
    net.train()
    return np.mean(score, axis=0).round(6).tolist()


def train(output, report, *, seed=384761, steps=3500, batch=8, lr=0.002):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    cv2.setNumThreads(1)
    net = Detector().to(memory_format=torch.channels_last)
    terms = words()
    textures = backgrounds()
    sampler = Scenes(terms, False, seed, textures["train"])
    holdout = Scenes(terms, True, seed + 1, textures["validation"])
    valid = [holdout.batch(batch) for _ in range(12)]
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
                    0.17 + 0.83 * (1 + math.cos(math.pi * step / steps)) * 0.5
                )
            x, y = sampler.batch(batch)
            pred = net(x)
            loss = losses(pred, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if step % 100 == 0 or step in (25, steps):
            value, precision, recall = validate(net, valid)
            line = {
                "step": step,
                "loss": value,
                "precision": precision,
                "recall": recall,
            }
            print(line, "seconds", round(time.monotonic() - start, 1), flush=True)
            log["validation"].append(line)
            if value < best:
                best = value
                state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                log["best_step"] = step
            report.write_text(json.dumps(log, indent=2) + "\n", "utf8")
    net.load_state_dict(state)
    net.eval()
    ref = valid[0][0][:1]
    torch.onnx.export(
        net,
        ref,
        output,
        input_names=["light"],
        output_names=["ribbons"],
        dynamic_axes={
            "light": {2: "height", 3: "width"},
            "ribbons": {2: "rows", 3: "cols"},
        },
        opset_version=17,
        dynamo=False,
    )
    engine = session(output)
    delta = 0.0
    with torch.inference_mode():
        for test in (ref, ref[:, :, :120, :176], ref.repeat(1, 1, 2, 2)):
            a = net(test).numpy()
            b = engine.run(None, {"light": test.numpy()})[0]
            delta = max(delta, float(np.max(np.abs(a - b))))
    if not delta < 0.001:
        raise ValueError("ONNX export error")
    log["max_export_error"] = delta
    log["sha256"] = digest(output)
    report.write_text(json.dumps(log, indent=2) + "\n", "utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3500)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    train(args.out, args.report, steps=args.steps)
