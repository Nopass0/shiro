"""Mix independent genuine photos with projected desktops. Select by photographer."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from .train_panel import Camera, H, Panel, W, read


class Photos:
    def __init__(self, path, device):
        self.arrays = {}
        with np.load(path, allow_pickle=False) as data:
            for key in ("train", "validation"):
                imgs = data[key]
                pts = data[key + "_corners"]
                masks = np.zeros((len(imgs), H, W), dtype=np.uint8)
                for mask, quad in zip(masks, pts):
                    if quad.any():
                        cv2.fillConvexPoly(
                            mask,
                            np.int32(np.rint((quad * [W, H] - 0.5) * 16)),
                            1,
                            shift=4,
                        )
                x = torch.from_numpy(imgs).to(device).permute(0, 3, 1, 2).float() / 255
                q = torch.from_numpy(pts).to(device)
                m = torch.from_numpy(masks).to(device)[:, None].float()
                self.arrays[key] = (x, q, m, q.sum((1, 2)) > 0)

    def batch(self, shape, bs, g):
        dev = shape.device

        def rnd(*s):
            return torch.rand((bs, *s), generator=g, device=dev)

        source = self.arrays["train"]
        ids = torch.randint(len(source[0]), (bs,), device=dev, generator=g)
        x, p, m, vis = (t[ids] for t in source)
        flip = rnd(1, 1) < 0.5
        x = torch.where(flip[..., None], x.flip(3), x)
        m = torch.where(flip[..., None], m.flip(3), m)
        p = torch.where(
            flip, p[:, [1, 0, 3, 2]] * p.new_tensor([-1, 1]) + p.new_tensor([1, 0]), p
        )
        # Invertible affine perturbation of the camera, preserve the bezel.
        angle = 0.4 * (rnd(1) - 0.5)
        c = angle.cos()
        s = angle.sin()
        r = torch.stack([torch.cat([c, s], 1), torch.cat([-s, c], 1)], 1)
        r = r * (0.85 + 0.3 * rnd(1, 2))
        y = (p - 0.5) @ r
        scale = (0.72 + 0.26 * rnd(1, 1)) / y.amax(1, True).sub(y.amin(1, True)).amax(
            2, True
        ).clamp_min(0.6)
        scale = scale.clamp(max=1.28)
        r = r * scale
        y = (p - 0.5) @ r
        offset = -y.amin(1, True) + (1 - (y.amax(1, True) - y.amin(1, True))) * rnd(
            1, 2
        )
        offset = torch.where(vis[:, None, None], offset, 0.4 + 0.2 * rnd(1, 2))
        p = y + offset
        xy = (shape.xy.reshape(1, -1, 2) - offset) @ torch.linalg.inv_ex(r).inverse
        xy = (xy * 2).reshape(bs, H, W, 2)
        x = F.grid_sample(x, xy, padding_mode="border", align_corners=False)
        m = F.grid_sample(m, xy, align_corners=False)
        x = x.pow(0.65 + 0.7 * rnd(1, 1, 1)) * (0.66 + 0.6 * rnd(3, 1, 1)) + (
            0.22 * rnd(1, 1, 1) - 0.07
        )
        x = x.lerp(
            F.avg_pool2d(x, 3, 1, 1, count_include_pad=False), 0.62 * rnd(1, 1, 1)
        )
        x = x + torch.randn(x.shape, device=dev, generator=g) * 0.045 * rnd(1, 1, 1)
        return x.clamp(0, 1) * 2 - 1, p, F.avg_pool2d(m, 4, 4), vis


def run(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    device = a.device
    sim = Camera(device)
    photos = Photos(a.photos, device)
    source = read(a.source, device)
    tx, _, _, tv = photos.arrays["train"]
    rooms = tx[~tv] if a.titles else None
    net = Panel()
    net.load_state_dict(load_file(a.pretrained))
    net.to(device, memory_format=torch.channels_last)
    amp = device == "cuda"
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, fused=amp)
    g = torch.Generator(device=device).manual_seed(a.seed)
    a.out.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    report = {"settings": {k: str(v) for k, v in vars(a).items()}, "metrics": []}

    @torch.no_grad()
    def measure(x, p, m, vis):
        net.eval()
        y = net(x)
        err = sim.measure(y, p)[vis]
        mx = err.amax(1)
        overlap = ((y[:, 4:5] > 0) & (m > 0.5)).sum((1, 2, 3)) / (
            (y[:, 4:5] > 0) | (m > 0.5)
        ).sum((1, 2, 3)).clamp_min(1)
        return {
            "n": len(err),
            "worst_median": float(mx.median()),
            "worst_p90": float(torch.quantile(mx, 0.90)),
            "all4_lt_8px": int((mx < 8).sum()),
            "all4_lt_16px": int((mx < 16).sum()),
            "mask_iou": float(overlap[vis].mean()),
            "negative_area": float((y[~vis, 4] > 0).float().mean())
            if (~vis).any()
            else 0.0,
        }

    best = -float("inf")
    for i in range(a.steps + 1):
        if i:
            net.train()
            synth = sim.sample(
                source["train"], a.synth, g, hard=True, title_bars=a.titles, rooms=rooms
            )
            real = photos.batch(sim, a.real, g)
            x, p, m, vis = (torch.cat([s, r], 0) for s, r in zip(synth, real))
            opt.param_groups[0]["lr"] = (
                a.lr
                * min(1, i / 45)
                * (0.09 + 0.91 * math.cos(i * math.pi / (2 * a.steps)) ** 2)
            )
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=amp, dtype=torch.bfloat16):
                y = net(x.contiguous(memory_format=torch.channels_last))
                target = sim.targets(p)
                logits = y[:, :4].flatten(2).float()
                ce = -(logits.log_softmax(2) * target).sum(2).mean(1)
                loss = (ce * vis).sum() / vis.sum().clamp_min(
                    1
                ) + F.binary_cross_entropy_with_logits(y[:, 4:5].float(), m)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        if i % a.every and i != a.steps:
            continue
        x, p, m, v = photos.arrays["validation"]
        r = measure(2 * x - 1, p, F.avg_pool2d(m, 4), v)
        s = measure(
            *sim.sample(
                source["validation"],
                128,
                torch.Generator(device=device).manual_seed(912),
                True,
            )
        )
        key = (
            (r["all4_lt_8px"] + r["all4_lt_16px"]) / r["n"]
            + r["mask_iou"]
            - 0.32 * r["negative_area"]
            + 0.25 * s["mask_iou"]
            + 0.35 * s["all4_lt_8px"] / s["n"]
        )
        report["metrics"].append({"step": i, "photo": r, "sim": s, "key": key})
        print(
            i,
            "photo",
            r,
            "sim",
            s["all4_lt_8px"],
            round(time.monotonic() - start, 2),
            flush=True,
        )
        if key > best:
            best = key
            report["best"] = i
            save_file(
                {k: v.contiguous() for k, v in net.state_dict().items()},
                a.out / "best.safetensors",
            )
        (a.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    net.load_state_dict(load_file(a.out / "best.safetensors", device=device))
    torch.onnx.export(
        net.cpu().eval(),
        torch.zeros(1, 3, H, W),
        a.out / "panel.onnx",
        input_names=["frame"],
        output_names=["maps"],
        opset_version=17,
        dynamo=False,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--photos", type=Path, default=Path("runs/panel-training.npz"))
    p.add_argument("--source", type=Path, default=Path("runs/atlas"))
    p.add_argument(
        "--pretrained", type=Path, default=Path("runs/panel/best.safetensors")
    )
    p.add_argument("--out", type=Path, default=Path("runs/panelc"))
    p.add_argument("--steps", type=int, default=2600)
    p.add_argument("--lr", type=float, default=0.00045)
    p.add_argument("--real", type=int, default=16)
    p.add_argument("--synth", type=int, default=24)
    p.add_argument("--seed", type=int, default=1802)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--titles", action="store_true")
    run(p.parse_args())
