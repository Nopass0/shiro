"""Non-causal denoiser with fused projections and trainable low-rank updates.

Only safetensors weights and the tokenizer vocabulary are imported, no external
modeling code. All learned deltas can be folded into the on-disk weights.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

from .text_codec import BASE, CHECKSUM, REV

DEPTH = 28
D = 1024
HD = 128
QH = 16
KH = 8
FF = 3072
SIZES = {
    "qkv": (D, (QH + 2 * KH) * HD),
    "out": (HD * QH, D),
    "gu": (D, 2 * FF),
    "down": (FF, D),
}


CAUSAL = "Qwen/Qwen3-0.6B"
CAUSAL_REV = "c1899de289a04d12100db370d81485cdf75e47ca"
CAUSAL_SHA = {
    "model.safetensors": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
}


def verify_base(folder, block=False):
    for filename, expected in (CAUSAL_SHA if block else CHECKSUM).items():
        with (folder / filename).open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError("Invalid base model file: " + filename)


def load_layers(path):
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as f:
        for layer in range(DEPTH):

            def read(name):
                return f.get_tensor(f"model.layers.{layer}.{name}.weight")

            yield dict(
                qkv=torch.cat(
                    [read("self_attn." + s + "_proj") for s in ["q", "k", "v"]]
                ),
                out=read("self_attn.o_proj"),
                gu=torch.cat([read("mlp." + s + "_proj") for s in ["gate", "up"]]),
                down=read("mlp.down_proj"),
                pre=read("input_layernorm"),
                post=read("post_attention_layernorm"),
                kn=read("self_attn.k_norm"),
                qn=read("self_attn.q_norm"),
            )


def base_io(path):
    with safe_open(path / "model.safetensors", framework="pt", device="cpu") as f:
        return f.get_tensor("model.embed_tokens.weight"), f.get_tensor(
            "model.norm.weight"
        )


class Adapter(nn.Module):
    def __init__(self, rank=16, device="cpu", modules=("qkv", "out", "down")):
        super().__init__()
        if not (1 <= rank <= 128) or not set(modules) <= set(SIZES):
            raise ValueError("invalid adapter")
        self.rank = rank
        self.modules_used = tuple(modules)
        for name in self.modules_used:
            n, m = SIZES[name]
            setattr(
                self,
                name + "_a",
                nn.Parameter(torch.randn(DEPTH * rank, n, device=device) / n**0.5),
            )
            setattr(
                self,
                name + "_b",
                nn.Parameter(torch.zeros(DEPTH * rank, m, device=device)),
            )

    def matrices(self, layer, name):
        sl = slice(layer * self.rank, (layer + 1) * self.rank)
        return getattr(self, name + "_a")[sl], getattr(self, name + "_b")[sl]

    def delta(self, layer, name, x):
        a, b = self.matrices(layer, name)
        return F.linear(F.linear(x, a.to(x.dtype)), b.to(x.dtype).T)

    @torch.no_grad()
    def merge(self, layer, ws):
        for name in self.modules_used:
            a, b = self.matrices(layer, name)
            ws[name] = ws[name].float() + b.T @ a
        return ws

    def save(self, path, block=False):
        path = Path(path)
        tmp = path.with_suffix(".tmp")
        save_file(
            {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()},
            str(tmp),
            metadata={
                "shira": "1",
                "rank": str(self.rank),
                "modules": ",".join(self.modules_used),
                "base": CAUSAL if block else BASE,
                "revision": CAUSAL_REV if block else REV,
            },
        )
        os.replace(tmp, path)

    @classmethod
    def open(cls, path, device="cpu", block=False):
        with safe_open(path, framework="pt") as f:
            meta = f.metadata()
        if meta["revision"] != (CAUSAL_REV if block else REV) or meta["base"] != (
            CAUSAL if block else BASE
        ):
            raise ValueError("different base model")
        net = cls(int(meta["rank"]), device, meta["modules"].split(","))
        net.load_state_dict(load_file(path, device=str(device)))
        return net


def rms(x, w):
    return F.rms_norm(x, (x.size(-1),), w, 1e-6)


def rotate(t, cos, sin):
    a, b = t.chunk(2, dim=-1)
    return t * cos + torch.cat([-b, a], -1) * sin


class Denoiser(nn.Module):
    def __init__(self, folder, adapter=None, device="cpu", dtype=torch.bfloat16):
        super().__init__()
        self.adapter = adapter
        self.device = torch.device(device)
        self.dtype = dtype
        self.emb, self.final = (v.to(self.device, dtype) for v in base_io(folder))
        self.layers = [
            {k: v.to(self.device, dtype) for k, v in ws.items()}
            for ws in load_layers(folder)
        ]
        pos = torch.arange(2048, device=self.device).float()[:, None]
        inv = 1.0 / (
            1_000_000 ** (torch.arange(0, HD, 2, device=self.device).float() / HD)
        )
        freq = (pos * inv).repeat(1, 2)[None, None, :, :]
        self.cos, self.sin = freq.cos().to(dtype), freq.sin().to(dtype)

    def forward(
        self,
        ids,
        visible=None,
        adapter_on=True,
        positions=None,
        attention=None,
        mask_id=None,
    ):
        b, n = ids.shape
        if n > self.cos.size(2):
            raise ValueError("Use retrieval for longer inputs")
        cos = self.cos[:, :, :n]
        sin = self.sin[:, :, :n]
        x = F.embedding(ids, self.emb)
        if mask_id is not None:
            from .text_codec import MASK

            x = torch.where((ids == MASK)[..., None], mask_id.to(x.dtype), x)
        if positions is not None:
            cos = self.cos[0, 0, positions][:, None, :, :]
            sin = self.sin[0, 0, positions][:, None, :, :]
        mask = (
            attention
            if attention is not None
            else (None if visible is None else visible[:, None, None, :])
        )
        factors = {}
        if adapter_on and self.adapter is not None:
            for name in self.adapter.modules_used:
                a, bx = [
                    getattr(self.adapter, name + suffix)
                    .to(self.dtype)
                    .reshape(DEPTH, self.adapter.rank, -1)
                    .unbind(0)
                    for suffix in ("_a", "_b")
                ]
                factors[name] = list(zip(a, bx))
        for i, w in enumerate(self.layers):

            def proj(name, h):
                z = F.linear(h, w[name])
                if name in factors:
                    aa, bb = factors[name][i]
                    z = z + F.linear(F.linear(h, aa), bb.T)
                return z

            q, k, v = proj("qkv", rms(x, w["pre"])).split(
                [HD * QH, HD * KH, HD * KH], -1
            )
            q = rotate(rms(q.view(b, n, QH, HD).transpose(1, 2), w["qn"]), cos, sin)
            k = rotate(rms(k.view(b, n, KH, HD).transpose(1, 2), w["kn"]), cos, sin)
            v = v.view(b, n, KH, HD).transpose(1, 2)
            y = F.scaled_dot_product_attention(
                q,
                k.repeat_interleave(QH // KH, 1),
                v.repeat_interleave(QH // KH, 1),
                attn_mask=mask,
            )
            x = x + proj("out", y.transpose(1, 2).reshape(b, n, QH * HD))
            gate, up = proj("gu", rms(x, w["post"])).chunk(2, -1)
            x = x + proj("down", F.silu(gate) * up)
        return rms(x, self.final)

    @torch.inference_mode()
    def logits(self, ids, positions):
        x = torch.as_tensor(ids, dtype=torch.long, device=self.device)[None, :]
        y = self(x)[0, positions]
        return F.linear(y, self.emb).float().cpu().numpy()
