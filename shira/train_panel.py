"""Small camera-to-monitor rectifier. Supervision is projected OS-Atlas desktop imagery.

The model sees one downsampled BGR frame and predicts four ordered corner
distributions and a screen mask. Source names and polygons never enter the model.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

W, H = 256, 160
SIDE = (H // 4, W // 4)


def conv(ci, co, stride=1, kernel=3):
    return nn.Sequential(
        nn.Conv2d(ci, co, kernel, stride, kernel // 2, bias=False),
        nn.BatchNorm2d(co),
        nn.SiLU(),
    )


class Unit(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.path = nn.Sequential(
            conv(c, c), nn.Conv2d(c, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c)
        )

    def forward(self, x):
        return F.silu(x + self.path(x))


class Panel(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = nn.Sequential(conv(3, 16, 2), conv(16, 24, 2), Unit(24))
        self.down = nn.Sequential(conv(24, 40, 2), Unit(40))
        self.wide = nn.Sequential(
            conv(40, 64, 2),
            Unit(64),
            Unit(64),
            conv(64, 96, 2),
            Unit(96),
            conv(96, 48, kernel=1),
        )
        self.up = nn.Sequential(conv(88, 40), Unit(40))
        self.head = nn.Sequential(conv(64, 32), Unit(32), nn.Conv2d(32, 5, 1))

    def forward(self, frame):
        a = self.first(frame)
        b = self.down(a)
        c = self.wide(b)
        d = self.up(
            torch.cat(
                [
                    b,
                    F.interpolate(
                        c, scale_factor=4, mode="bilinear", align_corners=False
                    ),
                ],
                1,
            )
        )
        return self.head(
            torch.cat(
                [
                    a,
                    F.interpolate(
                        d, scale_factor=2, mode="bilinear", align_corners=False
                    ),
                ],
                1,
            )
        )


def read(folder, device):
    meta = json.loads((folder / "frames.json").read_text())
    groups = {"train": [], "validation": [], "test": []}
    used = set()
    for file, (width, height, sha, group) in sorted(meta.items()):
        # Keep every source slice on one side. Reserve complete capture dates.
        if sha in used:
            continue
        used.add(sha)
        day = file[:8]
        split = {"20240821": "validation", "20240827": "test"}.get(day, "train")
        frame = cv2.imread(
            str(folder / (file[:-4] + ".jpg")), cv2.IMREAD_REDUCED_COLOR_2
        )
        if frame is None:
            raise ValueError("bad frame")
        small = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
        groups[split].append(small)
    if min(map(len, groups.values())) < 25:
        raise ValueError("need separate days of Windows screens")
    return {
        k: torch.from_numpy(np.stack(v)).to(device).permute(0, 3, 1, 2)
        for k, v in groups.items()
    }


def grid(h, w, device):
    return torch.stack(
        torch.meshgrid(
            (torch.arange(w, device=device) + 0.5) / w,
            (torch.arange(h, device=device) + 0.5) / h,
            indexing="xy",
        ),
        -1,
    )[None]


class Camera:
    def __init__(self, device):
        self.device = device
        self.xy = grid(H, W, device)
        self.small = grid(*SIDE, device)
        self.corners = torch.tensor(
            [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], device=device
        )[None]
        self.size = torch.tensor([W, H], device=device)

    def sample(self, data, bs, g, hard=False, title_bars=False, rooms=None):
        dev = self.device

        def rand(*s):
            return torch.rand((bs, *s), generator=g, device=dev)

        def uniform(low, high, *s):
            return low + (high - low) * rand(*s)

        def frame():
            ids = torch.randint(len(data), (bs,), generator=g, device=dev)
            return data.index_select(0, ids).float() / 255

        # Project a physical plane in a camera with yaw, pitch and roll. Fit
        # the projected corners within the photograph while preserving keystone.
        yaw = uniform(-0.99, 0.99, 1) if hard else uniform(-0.80, 0.80, 1)
        pitch = uniform(-0.55, 0.55, 1)
        roll = uniform(-0.25, 0.25, 1)
        x = (self.corners[..., 0] - 0.5) * uniform(1.38, 1.95, 1)
        y = self.corners[..., 1] - 0.5
        X = x * yaw.cos() + y * pitch.sin() * yaw.sin()
        Y = y * pitch.cos()
        Z = uniform(2.0, 5.2, 1) - x * yaw.sin() + y * pitch.sin() * yaw.cos()
        p = torch.stack(
            [
                (X * roll.cos() - Y * roll.sin()) / Z,
                (X * roll.sin() + Y * roll.cos()) / Z,
            ],
            -1,
        )
        p = p / torch.stack([uniform(1.28, 1.95, 1), torch.ones_like(roll)], -1)
        p = p - p.amin(1, True)
        p = p * uniform(0.54 if hard else 0.56, 0.975, 1, 1) / p.amax((1, 2), True)
        p = p + (1 - p.amax(1, True)) * rand(1, 2)
        # Homography from distorted camera plane into screen coordinates.
        pts = torch.cat([p, torch.ones_like(p[..., :1])], -1)
        dst = self.corners.expand(bs, -1, -1)
        mat = torch.cat(
            [
                torch.cat([pts, 0 * pts], -1).reshape(bs, 4, 1, 6),
                torch.cat([0 * pts, pts], -1).reshape(bs, 4, 1, 6),
            ],
            2,
        )
        mat = torch.cat([mat, -p[:, :, None, :] * dst[..., None]], -1).reshape(bs, 8, 8)
        t = torch.linalg.solve_ex(mat, dst.reshape(bs, 8, 1)).result.reshape(bs, 8)
        xy = self.xy.reshape(1, -1, 2)
        loc = (
            xy @ t[:, :6].reshape(bs, 2, 3)[:, :, :2].transpose(1, 2)
            + t[:, None, [2, 5]]
        )
        den = xy @ t[:, 6:, None] + 1
        uv = ((loc / den.clamp_min(1.0e-3)).view(bs, H, W, 2) - 0.5) * 2
        rad = uv.abs().amax(-1)[:, None]
        base = frame()
        photo = F.grid_sample(
            base, uv, mode="bilinear", padding_mode="border", align_corners=False
        )
        bg = frame()
        # Defocused room, window, visible second screen, clutter or uniform wall.
        noise = F.interpolate(
            rand(3, 5, 7), size=(H, W), mode="bilinear", align_corners=False
        )
        bg = torch.where(rand(1, 1, 1) < 0.55, F.avg_pool2d(bg, 9, 1, 4), bg)
        bg = bg * uniform(0, 0.75, 1, 1, 1) + noise * uniform(0.1, 0.86, 1, 1, 1)
        rim = uniform(0.009, 0.114, 1, 1, 1)
        color = (
            uniform(0.015, 0.22, 1, 1, 1)
            + rand(3, 1, 1) * 0.048
            + (rand(1, 1, 1) < 0.09) * 0.54
        )
        if title_bars:
            # Low-contrast bezels and dark/light application strips often look
            # identical to an extra rim. Vary both features independently.
            rim = torch.where(rand(1, 1, 1) < 0.32, rim * 0.04, rim)
            bar = uv[..., 1][:, None] + 1 < uniform(0.065, 0.39, 1, 1, 1)
            bar = bar & (rand(1, 1, 1) < 0.43)
            tint = uniform(0.02, 0.19, 1, 1, 1) + rand(3, 1, 1) * 0.12
            tint = torch.where(rand(1, 1, 1) < 0.27, 1 - tint, tint)
            photo = torch.where(
                bar, photo.lerp(tint, uniform(0.78, 1.0, 1, 1, 1)), photo
            )
            wall = 0.03 + rand(1, 1, 1) * 0.9 + rand(3, 1, 1) * 0.055
            bg = torch.where(rand(1, 1, 1) < 0.18, wall, bg)
        if rooms is not None and len(rooms):
            idx = torch.randint(len(rooms), (bs,), generator=g, device=dev)
            bg = torch.where(rand(1, 1, 1) < 0.26, rooms[idx], bg)
        border = torch.where(rad < (1 + rim), color, bg)
        photo = photo * uniform(0.52, 1.12, 1, 1, 1) + uniform(-0.02, 0.15, 1, 1, 1)
        soft = ((1 - rad) * uniform(16.0, 138.0, 1, 1, 1) + 0.5).clamp(0, 1)
        out = photo * soft + border * (1 - soft)
        # Oblique glare, planar gradients and camera blur.
        streak = (self.xy[..., 0] - rand(1, 1)) + uniform(-0.55, 0.55, 1, 1) * (
            self.xy[..., 1] - 0.5
        )
        out = (
            out
            + (
                torch.exp(-streak.square() * uniform(6, 125, 1, 1))
                * uniform(0, 0.42, 1, 1)
            )[:, None]
        )
        out = out * uniform(0.78, 1.17, 3, 1, 1)
        out = (
            out
            + uniform(-0.035, 0.035, 1, 1, 1)
            * torch.sin(self.xy[..., 1] * uniform(130, 491, 1, 1))[:, None]
        )
        out = out.lerp(
            F.avg_pool2d(out, 3, 1, 1, count_include_pad=False),
            uniform(0, 0.88, 1, 1, 1),
        )
        out = out + torch.randn(out.shape, device=dev, generator=g) * uniform(
            0.002, 0.042, 1, 1, 1
        )
        visible = rand(1, 1, 1) > 0.10
        out = torch.where(visible, out, bg)
        mask = F.avg_pool2d((rad <= 1).float(), 4, 4) * visible
        return (
            (out.clamp(0, 1) * 2 - 1).contiguous(memory_format=torch.channels_last),
            p,
            mask,
            visible.flatten(),
        )

    def targets(self, p):
        xy = (self.small[:, None] - p[:, :, None, None, :]) * (self.size / 4)
        return (-xy.square().sum(-1) / 1.1).flatten(2).softmax(2)

    def measure(self, y, p):
        pred = y[:, :4].float().flatten(2)
        xy = self.small.flatten(1, 2)[0]
        peak = xy[pred.argmax(-1)]
        win = ((xy[None, None] - peak[:, :, None]) * self.size).abs().amax(-1) < 9
        pts = (pred.masked_fill(~win, -10000) * 1.12).softmax(-1) @ xy
        err = ((pts - p) * self.size).norm(dim=-1)
        return err


def run(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    device = a.device
    shape = Camera(device)
    data = read(a.source, device)
    sizes = {k: len(v) for k, v in data.items()}
    print("source images", sizes, flush=True)
    net = Panel().to(device, memory_format=torch.channels_last)
    steps = a.steps
    training = torch.Generator(device=device).manual_seed(a.seed)
    amp = device == "cuda"
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, fused=amp, weight_decay=0.01)
    start = time.monotonic()
    a.out.mkdir(parents=True, exist_ok=True)
    report = {
        "seed": a.seed,
        "samples": sizes,
        "batch": a.batch,
        "steps": steps,
        "parameters": sum(p.numel() for p in net.parameters()),
        "metrics": [],
    }

    def objective(y, p, m, vis):
        z = y[:, :4].float().flatten(2)
        target = shape.targets(p)
        ce = -(z.log_softmax(2) * target).sum(2).mean(1)
        ce = (ce * vis).sum() / vis.sum().clamp_min(1)
        mask = F.binary_cross_entropy_with_logits(y[:, 4:5].float(), m)
        return ce + 0.9 * mask

    @torch.inference_mode()
    def score(split):
        g = torch.Generator(device=device).manual_seed(
            181113 if split == "validation" else 8255
        )
        net.eval()
        errors = []
        overlaps = []
        null = []
        for i in range(a.val_batches):
            x, p, m, vis = shape.sample(data[split], a.batch, g, split == "test")
            y = net(x)
            err = shape.measure(y, p)
            errors.append(err[vis])
            hit = y[:, 4:5] > 0
            iou = (hit & (m > 0.5)).sum((1, 2, 3)) / (
                (hit | (m > 0.5)).sum((1, 2, 3)).clamp_min(1)
            )
            overlaps.append(iou[vis])
            null.append(hit.float().mean((1, 2, 3))[~vis])
        allerr = torch.cat(errors)
        worst = allerr.max(1).values
        return {
            "valid": len(worst),
            "median_corner_px": float(allerr.median()),
            "p90_worst_px": float(torch.quantile(worst, 0.9)),
            "all4_lt_4px": float((worst < 4).float().mean()),
            "mask_iou": float(torch.cat(overlaps).mean()),
            "negative_mask_area": float(torch.cat(null).mean())
            if sum(map(len, null))
            else 0.0,
        }

    best = -1e9
    for i in range(steps + 1):
        if i:
            net.train()
            opt.param_groups[0]["lr"] = (
                a.lr
                * min(i / 180, 1)
                * (0.1 + 0.9 * np.cos(np.pi * i / steps / 2) ** 2)
            )
            opt.zero_grad(set_to_none=True)
            x, p, m, vis = shape.sample(data["train"], a.batch, training)
            with torch.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
                loss = objective(net(x), p, m, vis)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        if i % a.every and i != steps:
            continue
        row = score("validation")
        row["step"] = i
        row["elapsed"] = round(time.monotonic() - start, 2)
        key = (
            row["all4_lt_4px"] + 0.4 * row["mask_iou"] - 0.2 * row["negative_mask_area"]
        )
        report["metrics"].append(row)
        print(i, {k: round(v, 4) for k, v in row.items()}, flush=True)
        if best < key:
            best = key
            report["best"] = i
            save_file(
                {k: v.contiguous() for k, v in net.state_dict().items()},
                a.out / "best.safetensors",
            )
        (a.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    from safetensors.torch import load_file

    net.load_state_dict(load_file(a.out / "best.safetensors", device=device))
    report["test"] = score("test")
    print("test", report["test"], flush=True)
    (a.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    torch.onnx.export(
        net.cpu().eval(),
        torch.zeros(1, 3, H, W),
        a.out / "panel.onnx",
        input_names=["frame"],
        output_names=["maps"],
        dynamo=False,
        opset_version=17,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path("runs/atlas"))
    p.add_argument("--out", type=Path, default=Path("runs/panel"))
    p.add_argument("--seed", type=int, default=1724)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch", type=int, default=40)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--every", type=int, default=400)
    p.add_argument("--val-batches", type=int, default=10)
    run(p.parse_args())
