"""Training-only speaker embedding metric from a fixed ONNX graph."""

from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F


def filters(n_fft, bins=80, low=20.0, high=8000.0):
    # Kaldi HTK mel scale. Triangles are in mel units.
    axis = np.linspace(0.0, 8000.0, n_fft // 2 + 1)
    mel = lambda f: 1127 * np.log(1 + f / 700.0)
    bands = np.linspace(mel(low), mel(high), bins + 2)
    d = bands[1] - bands[0]
    return torch.tensor(
        np.maximum(1.0 - np.abs((mel(axis)[None] - bands[1:-1, None]) / d), 0),
        dtype=torch.float32,
    )


def fbank(x, bank=None):
    f = x.float().unfold(-1, 400, 160) * 32768.0
    f = f - f.mean(dim=-1, keepdim=True)
    f = f - 0.97 * torch.cat((f[..., :1], f[..., :-1]), dim=-1)
    f = f * torch.hamming_window(400, periodic=False, device=x.device)
    spec = torch.fft.rfft(f, 512).abs().square()
    if bank is None:
        bank = filters(512).to(x.device)
    y = (spec @ bank.T).clamp_min(1.192093e-7).log()
    return y - y.mean(dim=1, keepdim=True)


class Speaker:
    """Differentiable frozen convolutional trunk, able to evaluate synthetic voice similarity."""

    def __init__(self, path, device):
        import onnx
        from onnx import helper, numpy_helper

        g = onnx.load(str(path)).graph
        self.bank = filters(512).to(device)
        self.params = {
            w.name: torch.as_tensor(numpy_helper.to_array(w).copy(), device=device)
            for w in g.initializer
        }
        self.ops = []
        for node in g.node:
            if node.op_type == "ReduceMean":
                break
            if node.op_type in ["Transpose", "Unsqueeze"]:
                continue
            if node.op_type not in ("Conv", "Relu", "Add"):
                raise ValueError("unexpected graph")
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            self.ops.append(
                (
                    node.op_type,
                    node.input[0],
                    node.input[1:],
                    node.output[0],
                    attrs.get("strides", [1])[0],
                    attrs.get("pads", [0])[0],
                )
            )

    def __call__(self, x):
        return self.embed(fbank(x, self.bank))

    def embed(self, fb):
        p = self.params
        y = {self.ops[0][1]: fb.transpose(1, 2).unsqueeze(1)}
        for op, name, rest, dest, stride, pad in self.ops:
            z = y[name]
            if op == "Conv":
                z = F.conv2d(z, p[rest[0]], p[rest[1]], stride=stride, padding=pad)
            elif op == "Add":
                z = z + y[rest[0]]
            else:
                z = F.relu(z)
            y[dest] = z
        summary = torch.cat(
            [z.mean(-1).flatten(1), (z.var(-1) + 1e-7).sqrt().flatten(1)], dim=-1
        )
        return F.normalize(
            F.linear(summary, p["model.seg_1.weight"], p["model.seg_1.bias"])
            - p["mean_vec"]
        )
