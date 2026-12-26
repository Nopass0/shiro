"""Fast convolutional CTC trained on progressively degraded desktop print."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from .printnet import ALPHABET


def conv(ci, co, k=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(ci, co, k, stride, padding=k // 2, bias=False),
        nn.BatchNorm2d(co),
        nn.SiLU(),
    )


class Unit(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(
            conv(c, c), nn.Conv2d(c, c, 3, 1, padding=1, bias=False), nn.BatchNorm2d(c)
        )

    def forward(self, x):
        return F.silu(x + self.net(x))


class Reader(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.PixelUnshuffle(2),
            conv(4, 24),
            conv(24, 32, stride=2),
            Unit(32),
            conv(32, 56, stride=(2, 1)),
            Unit(56),
            Unit(56),
            conv(56, 84, stride=(2, 1)),
            Unit(84),
            Unit(84),
            nn.Conv2d(84, 128, (2, 1), bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.Conv2d(128, 128, (1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(128),
            nn.SiLU(),
            nn.Conv2d(128, len(ALPHABET) + 1, 1),
        )

    def forward(self, x):
        return self.net(x)[:, :, 0].transpose(1, 2)


class SmallReader(nn.Module):
    """Reduce high-resolution convolutions. Preserve all 48 CTC time steps."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.PixelUnshuffle(2),
            conv(4, 16),
            conv(16, 24, stride=2),
            Unit(24),
            conv(24, 32, stride=(2, 1)),
            Unit(32),
            conv(32, 48, stride=(2, 1)),
            Unit(48),
            Unit(48),
            nn.Conv2d(48, 96, (2, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(),
            nn.Conv2d(96, 96, (1, 3), padding=(0, 1), bias=False),
            nn.BatchNorm2d(96),
            nn.SiLU(),
            nn.Conv2d(96, len(ALPHABET) + 1, 1),
        )

    def forward(self, x):
        return self.net(x)[:, :, 0].transpose(1, 2)


class Data:
    def __init__(self, path, device):
        with np.load(path, allow_pickle=False) as z:
            self.x = torch.from_numpy(z["x"]).to(device)
            self.t = torch.from_numpy(z["t"].astype("i")).to(device)
            self.width = torch.from_numpy(z["widths"].astype("f")).to(device)
            self.length = torch.from_numpy(z["lengths"].astype("i")).to(device)
        self.device = device
        self.u = torch.arange(192, device=device)[None, None, :].float()
        self.v = torch.arange(32, device=device)[None, :, None].float()
        self.n = len(self.x) - max(16, len(self.x) // 30)

    @torch.no_grad()
    def batch(self, bs, g, s, valid=False):
        d = self.device
        i = torch.randint(
            self.n if valid else 0,
            len(self.x) if valid else self.n,
            (bs,),
            device=d,
            generator=g,
        )

        def rand(low, high):
            return low + (high - low) * torch.rand(bs, 1, 1, device=d, generator=g)

        width = self.width[i, None, None]
        sx = rand(0.83 - 0.24 * s, 1.16 + 0.22 * s).minimum(185 / width)
        sy = rand(0.92 - 0.30 * s, 1.04 + 0.18 * s)
        x = (self.u - rand(2.0, 6.0 + 6 * s)) / sx
        y = (self.v - 15.5 - rand(-1 - 2 * s, 1 + 2 * s)) / sy
        v = y + 15.5 + rand(-0.042, 0.042) * s * (x - width * 0.5)
        u = x + y * rand(-0.15, 0.15) * s
        grid = torch.stack([(2 * u + 1) / 192 - 1, (2 * v + 1) / 32 - 1], -1)
        image = F.grid_sample(self.x[i, None].float() / 255, grid, align_corners=False)
        k = rand(0.0, 1.0)[:, None]
        soft = F.avg_pool2d(image, 3, 1, 1)
        more = F.avg_pool2d(soft, 3, 1, 1)
        smooth = soft.lerp(more, k * 0.96 * s)
        image = image.lerp(smooth, (k * (0.6 + 0.78 * s)).clamp(0, 1))
        rough = F.interpolate(
            F.avg_pool2d(image, 2, 2),
            size=(32, 192),
            mode="bilinear",
            align_corners=False,
        )
        image = image.lerp(rough, rand(0.0, 0.93 * s)[:, None])
        image = image / image.amax((2, 3), keepdim=True).clamp_min(0.12)
        image = image.pow(rand(0.64, 1.45)[:, None]) * rand(0.76, 1.2)[:, None]
        image = (
            image
            + torch.randn(image.shape, device=d, generator=g)
            * rand(0.005, 0.012 + 0.095 * s)[:, None]
        )
        image = image + rand(-0.08, 0.075)[:, None]
        return image.abs().clamp(0, 1), self.t[i], self.length[i]


def run(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    d = a.device
    amp = d == "cuda"
    g = torch.Generator(device=d).manual_seed(a.seed)
    model = (SmallReader() if a.small else Reader()).to(
        d, memory_format=torch.channels_last
    )
    if a.init:
        from safetensors.torch import load_file

        model.load_state_dict(load_file(a.init))
    data = Data(a.source, d)
    extra = Data(a.mix, d) if a.mix else None
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, fused=amp)
    lossfn = nn.CTCLoss(blank=0, zero_infinity=True)
    width = torch.full((a.batch,), 48, dtype=torch.int32, device=d)
    a.out.mkdir(parents=True, exist_ok=True)
    report = {
        "settings": {k: str(v) for k, v in vars(a).items()},
        "parameters": sum(p.numel() for p in model.parameters()),
        "train": data.n,
        "metrics": [],
    }
    start = time.monotonic()
    print("loaded", data.n, len(ALPHABET), flush=True)
    best = -1
    for t in range(1, a.steps + 1):
        model.train()
        strength = min(1.0, t / (0.40 * a.steps))
        current = extra if extra is not None and t % 3 == 0 else data
        x, y, n = current.batch(a.batch, g, strength * a.noise)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
            out = model(x.contiguous(memory_format=torch.channels_last))
        loss = lossfn(out.float().log_softmax(-1).transpose(0, 1), y, width, n)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.param_groups[0]["lr"] = (
            a.lr
            * min(1.0, t / 160)
            * (0.05 + 0.95 * np.cos(t / a.steps * np.pi / 2) ** 2)
        )
        opt.step()
        if t % a.every and t != a.steps and t != 1:
            continue
        model.eval()
        rng = torch.Generator(device=d).manual_seed(234)
        correct = 0
        count = 0
        with torch.no_grad():
            for _ in range(6):
                x, y, n = data.batch(a.batch, rng, 1.0, True)
                o = model(x).argmax(2)
                mask = (o > 0) & F.pad(o[:, 1:] != o[:, :-1], (1, 0), value=True)
                index = (mask.int().cumsum(1) - 1).clamp(0, 19)
                good = ((y.gather(1, index) == o) | ~mask).all(1) & (mask.sum(1) == n)
                correct += int(good.sum())
                count += a.batch
        record = {
            "step": t,
            "loss": round(float(loss.detach()), 5),
            "exact": correct,
            "n": count,
            "elapsed": round(time.monotonic() - start, 2),
        }
        print(record, flush=True)
        report["metrics"].append(record)
        if correct > best:
            best = correct
            report["best"] = t
            save_file(
                {k: v.contiguous() for k, v in model.state_dict().items()},
                a.out / "best.safetensors",
            )
        (a.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    from safetensors.torch import load_file

    model.load_state_dict(load_file(a.out / "best.safetensors"))
    torch.onnx.export(
        model.eval().cpu(),
        torch.zeros(2, 1, 32, 192),
        a.out / "print.onnx",
        input_names=["ink"],
        output_names=["scores"],
        dynamic_axes={"ink": {0: "b"}, "scores": {0: "b"}},
        dynamo=False,
        opset_version=17,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--source", type=Path, default=Path("runs/atlas/glyphs.npz"))
    p.add_argument("--out", type=Path, default=Path("runs/print1"))
    p.add_argument("--small", action="store_true")
    p.add_argument("--init", type=Path)
    p.add_argument("--mix", type=Path)
    p.add_argument("--noise", type=float, default=1.0)
    p.add_argument("--batch", type=int, default=192)
    p.add_argument("--steps", type=int, default=10500)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--seed", type=int, default=9635)
    p.add_argument("--every", type=int, default=300)
    run(p.parse_args())
