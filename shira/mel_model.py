"""A compact conditional rectified flow on pairs of consecutive mel frames."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, h, dil, drop=0.08):
        super().__init__()
        self.norm = nn.LayerNorm(h)
        self.mix = nn.Conv1d(h, h, 3, dilation=dil, padding=dil)
        self.expand = nn.Linear(h, 2 * h)
        self.out = nn.Linear(2 * h, h)
        self.dropout = nn.Dropout(drop)

    def forward(self, x, mask):
        a = self.norm(x) * mask
        a = self.mix(a.transpose(1, 2)).transpose(1, 2)
        return x + self.out(self.dropout(F.silu(self.expand(a))))


class Context(nn.Module):
    """Let each letter see other words without a frame-rate attention map."""

    def __init__(self, h):
        super().__init__()
        self.norm = nn.LayerNorm(h)
        self.qkv = nn.Linear(h, 3 * h)
        self.mix = nn.Linear(h, h)
        self.h = h

    def forward(self, x, mask):
        b, n, _ = x.shape
        z = self.qkv(self.norm(x)).reshape(b, n, 3, 4, self.h // 4)
        q, k, v = z.permute(2, 0, 3, 1, 4).unbind()
        y = (
            q @ k.transpose(-1, -2) / math.sqrt(self.h // 4)
            + (mask[:, None, :, :].transpose(-1, -2) - 1) * 1e4
        )
        y = y.softmax(-1) @ v
        return x + self.mix(y.transpose(1, 2).reshape(b, n, self.h))


class Voice(nn.Module):
    def __init__(self, width=192, depth=10, residual=False, acting=False, melody=False):
        super().__init__()
        self.config = {"width": width, "depth": depth, "residual": residual}
        h = width
        self.emb = nn.Embedding(80, h)
        self.hints = nn.Linear(12, h)
        if acting:
            self.config["acting"] = True
        self.style = nn.Linear(10 if acting else 4, h)
        self.enc = nn.ModuleList(
            [
                Block(h, 1),
                Block(h, 1),
                Block(h, 2),
                Context(h),
                Block(h, 1),
                Block(h, 2),
                Block(h, 1),
            ]
        )
        self.norm = nn.LayerNorm(h)
        self.timing = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))
        self.pair = nn.Linear(2 * (h + 8), h)
        self.mid = nn.ModuleList(Block(h, d) for d in (1, 2, 4, 1))
        self.mid_norm = nn.LayerNorm(h)
        self.guess = nn.Linear(h, 200)
        self.noise = nn.Linear(200, h)
        self.time = nn.Sequential(nn.Linear(16, h), nn.SiLU(), nn.Linear(h, h))
        self.register_buffer("freq", torch.arange(1, 9) * math.pi)
        self.flow = nn.ModuleList(
            Block(h, [1, 2, 4, 8, 1][i % 5], 0.04) for i in range(depth)
        )
        if residual:
            self.reinject = nn.ModuleList(
                nn.Linear(h, h) for _ in range((depth - 1) // 3)
            )
        self.velocity = nn.Sequential(nn.LayerNorm(h), nn.Linear(h, 200))

        if melody:
            self.add_melody()

    def add_melody(self):
        if self.config.get("melody"):
            return
        h = self.config["width"]
        self.config["melody"] = True
        self.contour = nn.Sequential(nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 4))
        self.tune = nn.Sequential(nn.Linear(12, h), nn.SiLU(), nn.Linear(h, h))
        self.tune[-1].weight.data.zero_()
        self.tune[-1].bias.data.zero_()

    def add_delivery(self):
        if self.config.get("acting"):
            return
        old = self.style
        self.style = nn.Linear(10, old.out_features, device=old.weight.device)
        with torch.no_grad():
            self.style.weight[:, :4].copy_(old.weight)
            self.style.weight[:, 4:].zero_()
            self.style.bias.copy_(old.bias)
        self.config["acting"] = True

    def encode(self, ids, hints, style, valid):
        x = self.emb(ids) + self.hints(hints) + self.style(style)[:, None]
        for block in self.enc:
            x = block(x, valid)
        x = self.norm(x) * valid
        return x, self.timing(x).squeeze(-1)

    def condition(self, x, indices, phase, mask, curves=None):
        b = indices.size(0)
        features = torch.gather(x, 1, indices.unsqueeze(-1).expand(-1, -1, x.size(2)))
        both = torch.cat((features, phase), dim=-1) * mask
        h = self.pair(both.reshape(b, -1, 2 * (self.config["width"] + 8)))
        for block in self.mid:
            h = block(h, mask[:, ::2])
        h = self.mid_norm(h) * mask[:, ::2]
        if self.config.get("melody"):
            estimate = self.contour(h).float()
            curve = (
                estimate
                if curves is None
                else curves[1] * curves[0] + (1 - curves[1]) * estimate
            )
            marks = curve[..., 0:1] * curve.new_tensor([1.0, 2.0, 4.0, 8.0])
            detail = self.tune(torch.cat([curve, marks.sin(), marks.cos()], dim=-1))
            h = h + detail * mask[:, ::2]
            if curves is not None:
                return h, self.guess(h), estimate
        return h, self.guess(h)

    def rotate(self, cond, spec, t, mask):
        # Normalize the linear interpolant. The analytic skip below keeps
        # the network from wasting capacity reproducing iid input noise.
        den = (t.square() + (1 - t).square()).sqrt()
        phase = t * self.freq
        time = self.time(torch.cat((phase.cos(), phase.sin()), -1))
        pos = time + self.noise(spec / den)
        z = cond + pos
        for k, block in enumerate(self.flow):
            if k and k % 3 == 0:
                z = z + self.reinject[k // 3 - 1](cond + pos)
            z = block(z, mask)
        return self.velocity(z)

    def predict(self, cond, spec, t, mask):
        if self.config["residual"]:
            v = self.rotate(cond, spec, t, mask)
            d = t.square() + (1 - t).square()
            return ((2 * t - 1) / d) * spec + v / d.sqrt()
        phase = t * self.freq
        time = self.time(torch.cat([phase.cos(), phase.sin()], -1))
        z = cond + time + self.noise(spec)
        for block in self.flow:
            z = block(z, mask)
        return self.velocity(z)

    def forward(
        self,
        ids,
        hints,
        style,
        durations,
        valid,
        indices,
        phase,
        mask,
        mel,
        t,
        noise,
        curves=None,
    ):
        x, d = self.encode(ids, hints, style, valid)
        cond, guess, *additional = self.condition(x, indices, phase, mask, curves)
        if self.config["residual"]:
            y = (mel - guess.detach().float()) * 2
            state = (1 - t) * noise + t * y
            rot = self.rotate(cond, state, t, mask[:, ::2])
            target = ((1 - t) * y - t * noise) / (t.square() + (1 - t).square()).sqrt()
            return d, guess, rot.float() - target, *additional
        state = (1 - t) * noise + t * mel
        v = self.predict(cond, state, t, mask[:, ::2])
        return d, guess, v, *additional


def load(path):
    import json

    from safetensors import safe_open

    with safe_open(path, framework="pt") as f:
        net = Voice(**json.loads(f.metadata()["config"]))
        net.load_state_dict({k: f.get_tensor(k) for k in f.keys()})  # noqa: SIM118
    return net.eval()
