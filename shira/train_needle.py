"""Train local RGB agreement and adjacent glyph classification on synthetic pairs."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn
from torch.nn import functional as F

from .ocr import session


class NeedleNet(nn.Module):
    """No image location, page number or identity ever enters either head."""

    def __init__(self):
        super().__init__()
        self.glyph = nn.Sequential(
            nn.Conv2d(1, 12, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * 5 * 3, 24),
            nn.ReLU(),
            nn.Linear(24, 1),
        )
        self.agree = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(8, 12, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d((22, 13)),
            nn.Flatten(),
            nn.Linear(12, 1),
        )

    def forward(self, rgb):
        a, b = rgb[:, :3], rgb[:, 3:]
        diff = a - b
        local = (diff - diff.mean((2, 3), keepdim=True)).abs()
        return self.agree(local * 5), self.glyph(1 - a.mean(1, keepdim=True))


def alphabet(fonts):
    boundary = ' .,!?:;…()[]{}"“”«»„’/|+*'
    letters = "абвгдеёжзийклмнопрстуфхцчшщъыьэюяabcdefghijklmnopqrstuvwxyz0123456789_-"
    groups = (letters + letters.upper(), boundary)
    samples = [[], []]
    for path in fonts:
        for size in range(16, 22):
            font = ImageFont.truetype(path, size)
            for k, chars in enumerate(groups):
                for ch in chars:
                    canvas = Image.new("L", (13, 22))
                    ImageDraw.Draw(canvas).text(
                        (6, 16), ch, font=font, fill=255, anchor="ms"
                    )
                    samples[k].append(np.asarray(canvas))
    return [torch.from_numpy(np.stack(group)).float() / 255 for group in samples]


def batch(glyphs, n=96):
    # Two thirds are antialiased Cyrillic/Latin glyphs, one third is a local
    # crop from a procedural two-colour drawing. The label of a pair depends
    # only on whether a local stroke or detail was changed.
    m = n // 3
    alpha = torch.cat([g[torch.randint(len(g), (m,))] for g in glyphs])
    r = torch.randint(-1, 2, (2, 2 * m, 1, 1))
    rows = (torch.arange(22)[None, :, None] + r[0]).clamp(0, 21)
    cols = (torch.arange(13)[None, None] + r[1]).clamp(0, 12)
    alpha = alpha[torch.arange(2 * m)[:, None, None], rows, cols]
    ink = torch.rand(2 * m, 3, 1, 1) * 0.20 + 0.04
    paper = torch.rand(2 * m, 3, 1, 1) * 0.10 + 0.89
    text = paper * (1 - alpha[:, None]) + ink * alpha[:, None]
    mask = (
        F.interpolate(torch.rand(m, 1, 6, 5), size=(22, 13), mode="bilinear") > 0.51
    ).float()
    visual = 0.10 + torch.rand(m, 3, 1, 1) * 0.77 * mask
    a = torch.cat([text, visual])
    b = a.clone()
    idx = torch.randperm(n)[: n // 2]
    changed = torch.zeros(n, 1, 22, 13)
    ys = torch.randint(1, 21, (len(idx),))
    xs = torch.randint(1, 12, (len(idx),))
    changed[idx, 0, ys, xs] = 1
    changed[idx[:m]] = F.max_pool2d(changed[idx[:m]], 3, 1, 1)
    changed[idx[: m // 2]] = F.max_pool2d(changed[idx[: m // 2]], (5, 1), 1, (2, 0))
    which = torch.randint(3, (n,))
    color = F.one_hot(which, 3)[:, :, None, None] + torch.rand(n, 3, 1, 1) * 0.3
    amount = torch.rand(n, 1, 1, 1) * 0.49 + 0.14
    b += changed * color * torch.where(a > 0.5, -amount, amount)
    b += torch.randn_like(b) * 0.007 + (torch.rand(n, 3, 1, 1) - 0.5) * 0.085
    b += (a - 0.5) * (torch.rand(n, 1, 1, 1) - 0.5) * 0.04
    same = torch.ones(n)
    same[idx] = 0
    sep = torch.cat([torch.zeros(m), torch.ones(m)])
    return torch.cat([a, b.clamp(0, 1)], 1), same, sep


@torch.inference_mode()
def measure(net, examples):
    net.eval()
    scores = []
    for data, exact, sep in examples:
        pair, glyph = net(data)
        sim = pair.flatten().sigmoid()
        boundary = glyph.flatten()[: len(sep)].sigmoid()
        scores.append(
            [
                (sim[exact == 1] > 0.95).float().mean().item(),
                (sim[exact == 0] > 0.95).float().mean().item(),
                (boundary[sep == 1] > 0.98).float().mean().item(),
                (boundary[sep == 0] > 0.98).float().mean().item(),
            ]
        )
    return dict(
        zip(
            (
                "pair_recall",
                "pair_false_positive",
                "boundary_recall",
                "boundary_false_positive",
            ),
            np.mean(scores, axis=0).round(6).tolist(),
        )
    )


def train(steps, seed):
    if not 1 <= steps <= 10000:
        raise ValueError("training range")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(seed)
    start = time.monotonic()
    training = ["DejaVuSansMono.ttf", "LiberationMono-Regular.ttf"]
    validation = ["NotoSansMono-Regular.ttf"]
    train_alphabet = alphabet(training)
    other = alphabet(validation)
    examples = [batch(other) for _ in range(24)]
    net = NeedleNet()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.004)
    log = {
        "seed": seed,
        "steps": steps,
        "train_fonts": training,
        "validation_fonts": validation,
        "training_pairs": steps * 96,
        "validation_pairs": len(examples) * 96,
        "parameters": sum(p.numel() for p in net.parameters()),
        "history": [],
    }
    for step in range(1, steps + 1):
        net.train()
        data, exact, sep = batch(train_alphabet)
        same, boundary = net(data)
        loss = F.binary_cross_entropy_with_logits(same.flatten(), exact)
        loss += F.binary_cross_entropy_with_logits(boundary.flatten()[: len(sep)], sep)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 250 == 0 or step == steps:
            metrics = measure(net, examples)
            log["history"].append(dict(step=step, **metrics))
            print(json.dumps(log["history"][-1]), flush=True)
    out = Path("models/needle.onnx")
    out.parent.mkdir(exist_ok=True)
    temp = out.with_name("needle-next.onnx")
    probe = examples[0][0]
    torch.onnx.export(
        net.eval(),
        probe[:2],
        temp,
        input_names=["rgb"],
        output_names=["agreement", "boundary"],
        dynamic_axes={k: {0: "pairs"} for k in ("rgb", "agreement", "boundary")},
        opset_version=17,
        dynamo=False,
    )
    model = session(temp, 1)
    result = model.run(None, {"rgb": probe.numpy()})
    drift = max(
        float(np.max(np.abs(pred - ref.detach().numpy())))
        for pred, ref in zip(result, net(probe))
    )
    if not drift < 0.001:
        raise RuntimeError("ONNX mismatch")
    del model
    temp.replace(out)
    log.update(
        seconds=round(time.monotonic() - start, 2),
        onnx_bytes=out.stat().st_size,
        onnx_max_abs_error=drift,
    )
    report = Path("reports/needle_train.json")
    report.parent.mkdir(exist_ok=True)
    report.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print(log["seconds"], "s", log["onnx_bytes"], "bytes", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=83217)
    args = parser.parse_args()
    train(args.steps, args.seed)
