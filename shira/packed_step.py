"""Experimental projected optimizer with two four-bit momentum codes per byte.

For each group within a row, fit the offset and scale of the already rounded
codes by least squares. Reconstruct the mean exactly in real arithmetic. The
descent projection is evaluated on the current, uncompressed direction.
"""

from __future__ import annotations

import torch
from torch.nn import functional as F

from .optim import ShiraStep, project


def encode(x, block=64, affine=True):
    """Return packed uint8 nibbles, scale, offset. Zero padding has no vote."""
    if x.ndim != 2 or min(x.shape) < 1 or not 2 <= block <= 1024 or block % 2:
        raise ValueError("expected nonempty rows and an even block width")
    rows, width = x.shape
    count = (width + block - 1) // block
    pad = count * block - width
    data = F.pad(x.float(), (0, pad)) if pad else x.float()
    data = data.reshape(rows, count, block)
    scale = data.abs().amax(-1, keepdim=True) / 7.0
    levels = (data / scale.clamp_min(1.0e-30)).round_().clamp_(-7, 7)
    if affine:
        # Use sums, so a ragged last group needs no extra masked temporary.
        n = torch.full((1, count, 1), block, device=x.device, dtype=torch.float32)
        n[:, -1] -= pad
        sx = data.sum(-1, True)
        sq = levels.sum(-1, True)
        num = (data * levels).sum(-1, True) - sx * sq / n
        den = levels.square().sum(-1, True) - sq.square() / n
        slope = num / den.clamp_min(1.0e-7)
        # For constant codes the optimal approximation is the true mean.
        scale = torch.where(den > 1.0e-6, slope, 0.0)
        center = (sx - scale * sq) / n
    else:
        center = data.new_empty(0)
    # Omit padded tail nibbles even for unusual layer widths.
    codes = levels.reshape(rows, -1)[:, :width].add(7).to(torch.uint8)
    if width % 2:
        codes = F.pad(codes, (0, 1), value=7)
    bits = codes[:, ::2] | (codes[:, 1::2] << 4)
    return bits, scale, center


def decode(bits, scale, center, width, block=64):
    rows = bits.shape[0]
    codes = torch.stack([bits & 15, bits >> 4], -1).reshape(rows, -1)[:, :width]
    pad = (-width) % block
    v = codes.float().sub_(7)
    if pad:
        v = F.pad(v, (0, pad))
    v = v.reshape(rows, -1, block)
    v.mul_(scale)
    if center.numel():
        v.add_(center)
    return v.reshape(rows, -1)[:, :width]


class PackedStep(ShiraStep):
    def __init__(self, params, *, block=64, affine=True, **kwargs):
        if not isinstance(block, int) or block < 2 or block > 1024 or block % 2:
            raise ValueError("expected even block width")
        super().__init__(params, **kwargs)
        for group in self.param_groups:
            group["block"] = block
            group["affine"] = affine

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure:
            with torch.enable_grad():
                loss = closure()
        for h in self.param_groups:
            b1, b2 = h["betas"]
            lr = h["lr"]
            for p in h["params"]:
                if p.grad is None:
                    continue
                if p.grad.is_sparse:
                    raise ValueError("Use dense batched gradients")
                g = (
                    p.grad.detach()
                    .float()
                    .reshape(p.shape[0] if p.ndim >= 2 else 1, -1)
                )
                row_count, width = g.shape
                s = self.state[p]
                if not s:
                    s.update(
                        t=0,
                        row=g.new_zeros((row_count, 1)),
                        col=g.new_zeros((1, width)),
                    )
                    m = torch.zeros_like(g)
                else:
                    m = decode(s["bits"], s["scale"], s["center"], width, h["block"])
                s["t"] += 1
                gg = g.square()
                row = s["row"].lerp_(gg.mean(1, True), 1 - b2)
                col = s["col"].lerp_(gg.mean(0, True), 1 - b2)
                var = row * col / (row.mean().clamp_min(1e-30) * (1 - b2 ** s["t"]))
                a = (g / (var.sqrt() + h["eps"])).clamp_(-4.0, 4.0)
                m.lerp_(a, 1 - b1)
                s["bits"], s["scale"], s["center"] = encode(m, h["block"], h["affine"])
                m.div_(1 - b1 ** s["t"])
                d = project(g, a, m, h["floor"]) if h["project_step"] else m
                d.mul_(h["cap"] / d.square().mean(1, True).sqrt().clamp_min(h["cap"]))
                if h["weight_decay"]:
                    p.mul_(1 - lr * h["weight_decay"])
                p.add_(d.reshape(p.shape), alpha=-lr)
        return loss

    def load_state_dict(self, state_dict):
        # Optimizer.load_state_dict normally converts all tensors to p.dtype.
        # Restore the original statistics before that cast can lose precision.
        states = state_dict["state"]
        ids = [i for g in state_dict["param_groups"] for i in g["params"]]
        torch.optim.Optimizer.load_state_dict(self, state_dict)
        params = [p for g in self.param_groups for p in g["params"]]
        for i, p in zip(ids, params, strict=True):
            if i not in states:
                continue
            src = states[i]
            if not {"bits", "scale", "center", "t", "row", "col"}.issubset(src):
                raise ValueError("not a packed optimizer state")
            for name in ("bits", "scale", "center", "row", "col"):
                dtype = torch.uint8 if name == "bits" else torch.float32
                self.state[p][name] = src[name].to(
                    device=p.device, dtype=dtype, copy=True
                )
