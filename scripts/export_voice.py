"""ONNX deployment of the adapted VITS model, split at the duration boundary."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from shira.train_voice import base, condition, restore, tone


def inverse(y, parameters, bins, scale, bound):
    # Vectorized inverse rational-quadratic spline. Avoid data-dependent indexing
    # and in-place assignments that freeze duration shapes when traced.
    def knots(raw):
        widths = F.softmax(raw / math.sqrt(scale), dim=-1) * (1 - 0.001 * bins) + 0.001
        return F.pad(widths.cumsum(-1), (1, 0)) * 2 * bound - bound

    xk = knots(parameters[..., :bins])
    yk = knots(parameters[..., bins : 2 * bins])
    deriv = F.pad(F.softplus(parameters[..., 2 * bins :]) + 0.001, (1, 1), value=1.0)
    inside = y.abs() < bound
    v = torch.where(inside, y, 0.0)
    i = (v.unsqueeze(-1) >= yk[..., 1:-1]).long().sum(-1, keepdim=True)

    def at(t, index=i):
        return torch.gather(t, -1, index).squeeze(-1)

    x0 = at(xk)
    y0 = at(yk)
    width = at(xk, i + 1) - x0
    height = at(yk, i + 1) - y0
    left = at(deriv)
    right = at(deriv, i + 1)
    slope = height / width
    w = (v - y0) * (left + right - 2 * slope)
    a = height * (slope - left) + w
    b = height * left - w
    c = -slope * (v - y0)
    r = 2 * c / (-b - (b.square() - 4 * a * c).clamp_min(0).sqrt())
    return torch.where(inside, x0 + width * r, y)


class Encoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.enc = m.text_encoder
        self.dp = m.duration_predictor
        self.register_buffer("voice", condition(m).detach().clone())
        self.register_buffer(
            "styles",
            getattr(m, "shira_prosody", self.voice.new_zeros((2, self.voice.size(1))))
            .detach()
            .clone(),
        )

    def forward(self, ids, noise, mood):
        voice = self.voice + (mood @ self.styles).unsqueeze(-1)
        mask = torch.ones_like(ids, dtype=torch.float32)[:, None]
        y = self.enc(ids, mask.transpose(1, 2))
        dp = self.dp
        x = dp.conv_pre(y.last_hidden_state.transpose(1, 2)) + dp.cond(voice)
        h = dp.conv_proj(dp.conv_dds(x, mask))
        z = noise
        for f in reversed(list(dp.flows)[2:]):
            left, right = z.flip(1).chunk(2, dim=1)
            t = f.conv_proj(f.conv_dds(f.conv_pre(left), mask, h))
            params = t.transpose(1, 2)[:, None, :, :]
            right = inverse(right, params, f.num_bins, f.filter_channels, f.tail_bound)
            z = torch.cat((left, right), dim=1)
        out = (z.flip(1) - dp.flows[0].translate) * torch.exp(-dp.flows[0].log_scale)
        return y.prior_means, y.prior_log_variances, out[:, 0, :]


class Decoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.flow = m.flow
        self.decoder = m.decoder
        self.register_buffer("voice", condition(m).detach().clone())
        self.register_buffer(
            "styles",
            getattr(m, "shira_prosody", self.voice.new_zeros((2, self.voice.size(1))))
            .detach()
            .clone(),
        )

    def forward(self, prior, mood):
        voice = self.voice + (mood @ self.styles).unsqueeze(-1)
        z = self.flow(prior, torch.ones_like(prior[:, :1]), voice, reverse=True)
        return self.decoder(z, voice).squeeze(1)


@torch.no_grad()
def export(output, weights):
    torch.set_num_threads(2)
    torch.manual_seed(42)
    output.mkdir(exist_ok=True, parents=True)
    m = restore(base(), weights)
    enc = Encoder(m).eval()
    dec = Decoder(m).eval()
    ids = torch.randint(0, 32, (1, 67))
    noise = torch.randn(1, 2, 67) * 0.25
    prior = torch.randn(1, 96, 34)
    torch.onnx.export(
        enc,
        (ids, noise, tone(m, [0])),
        str(output / "say.onnx"),
        input_names=["ids", "noise", "mood"],
        output_names=["mean", "log_s", "log_d"],
        dynamic_axes={
            "ids": {1: "n"},
            "noise": {2: "n"},
            "mean": {1: "n"},
            "log_s": {1: "n"},
            "log_d": {1: "n"},
        },
        opset_version=17,
        dynamo=False,
    )
    torch.onnx.export(
        dec,
        (prior, tone(m, [0])),
        str(output / "wave.onnx"),
        input_names=["prior", "mood"],
        output_names=["wave"],
        dynamic_axes={"prior": {2: "frames"}, "wave": {1: "samples"}},
        opset_version=17,
        dynamo=False,
    )
    import numpy as np

    from shira.ocr import session

    es = session(output / "say.onnx", 2)
    ds = session(output / "wave.onnx", 2)
    for i, length in enumerate([5, 31, 96, 182]):
        mood = tone(m, [i % 3])
        ids = torch.randint(0, 36, (1, length))
        torch.manual_seed(length)
        noise = torch.randn(1, 2, length) * 0.28
        torch.manual_seed(length)
        mask = torch.ones_like(ids, dtype=torch.float32)[:, None]
        text = m.text_encoder(ids, mask.transpose(1, 2))
        d = m.duration_predictor(
            text.last_hidden_state.transpose(1, 2),
            mask,
            condition(m, mood),
            reverse=True,
            noise_scale=0.28,
        )
        outs = es.run(
            None, {"ids": ids.numpy(), "noise": noise.numpy(), "mood": mood.numpy()}
        )
        for got, want in zip(
            outs, [text.prior_means, text.prior_log_variances, d[:, 0]]
        ):
            np.testing.assert_allclose(got, want.numpy(), atol=0.0015, rtol=0.001)
        prior = torch.randn(1, 96, length)
        wav = ds.run(None, {"prior": prior.numpy(), "mood": mood.numpy()})[0]
        err = np.abs(wav - dec(prior, mood).numpy())
        print(length, "voice", float(err.mean()), float(err.max()), flush=True)
        if err.mean() > 0.001 or not np.isfinite(err).all():
            raise ValueError("ONNX waveform disagreement")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", type=Path)
    p.add_argument("--out", type=Path, default=Path(".local/models"))
    a = p.parse_args()
    export(a.out, a.weights)
