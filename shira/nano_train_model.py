"""Shiro acoustic adaptation and offline, trainable reference implementation.

The two decoders here are small pre-norm Transformers. The local decoder
has depth one; positions 1..16 use only the previous symbol as input.
"""

from __future__ import annotations

import hashlib
import json
import math
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .moss import prompt

MODEL_SHA = "24003f2f11ac8a2cbf70514db2d8f1c02fb451aa6b3c0bffc9da09f31cd7caa5"
MODEL_URL = "https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M/resolve/06763950eac213fec40672af7aed85b025716a59/pytorch_model.bin"
D = 768
HEADS = 12
DIM = 64
G = 16


def checkpoint(file):
    if not file.is_file():
        from scripts.get_vision import download

        download(MODEL_URL, file, MODEL_SHA)
    with open(file, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != MODEL_SHA:
            raise ValueError("model checksum")
        f.seek(0)
        state = torch.load(f, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or len(state) != 194:
        raise ValueError("unexpected tensors")
    return state


class Residual(nn.Module):
    def __init__(self, width, rank, dim):
        super().__init__()
        self.a = nn.Parameter(torch.empty(rank, width))
        nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.b = nn.Parameter(torch.zeros(dim, rank))

    def forward(self, x):
        return F.linear(F.linear(x, self.a.to(x.dtype)), self.b.to(x.dtype))


class Acoustic(nn.Module):
    def __init__(
        self,
        state,
        device="cpu",
        rank=4,
        depth=8,
        dtype=torch.float32,
        style=False,
        local=False,
        dropout=0.0,
    ):
        super().__init__()
        self.device = torch.device(device)
        self.dtype = dtype
        self.drop = dropout
        self.layers = nn.ModuleDict()
        self.params = {}
        for name, x in state.items():
            if "lm_head" in name:
                continue
            self.params[name] = x.to(device=device, dtype=dtype, copy=False)
            if (
                not rank
                or ".h." not in name
                or not name.endswith(
                    ("attn.c_attn.weight", "attn.c_proj.weight", "mlp.fc_out.weight")
                )
            ):
                continue
            if name.startswith("local_"):
                if not local:
                    continue
            elif int(name.split(".")[2]) < 12 - depth:
                continue
            self.layers[self.key(name)] = Residual(x.shape[1], rank, x.shape[0]).to(
                device
            )
        self.register_buffer(
            "audio",
            torch.stack(
                [self.params.pop(f"audio_embeddings.{i}.weight") for i in range(16)]
            ),
        )
        self.register_buffer("idx", torch.arange(16, device=device))
        if style:
            self.styles = nn.Parameter(torch.zeros((3, D), device=device))
        else:
            self.styles = None
        self.register_buffer(
            "basis",
            10000.0
            ** (-torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64.0),
        )

    @staticmethod
    def key(name):
        return name.removesuffix(".weight").replace(".", "_")

    @property
    def text(self):
        return self.params["transformer.wte.weight"]

    def linear(self, x, name):
        y = F.linear(x, self.params[name + ".weight"], self.params[name + ".bias"])
        key = self.key(name)
        if key in self.layers:
            y = y + self.layers[key](F.dropout(x, self.drop, self.training))
        return y

    def norm(self, x, name):
        return F.layer_norm(
            x, (D,), self.params[name + ".weight"], self.params[name + ".bias"], 1e-5
        )

    def rotary(self, length):
        angles = (
            torch.arange(length, device=self.device, dtype=torch.float32)[:, None]
            * self.basis
        )
        return angles.cos().to(self.dtype), angles.sin().to(self.dtype)

    def hidden(self, x, local=False):
        prefix = "local_transformer" if local else "transformer"
        b, n, d = x.shape
        cs, sn = self.rotary(n)

        def rotate(z):
            e, o = z[..., 0::2], z[..., 1::2]
            return torch.stack((e * cs - o * sn, e * sn + o * cs), dim=-1).flatten(-2)

        for i in range(1 if local else 12):
            name = f"{prefix}.h.{i}."
            a = self.norm(x, name + "ln_1")
            proj = self.linear(a, name + "attn.c_attn")
            q, k, v = proj.view(b, n, 3, HEADS, DIM).permute(2, 0, 3, 1, 4).unbind(0)
            h = F.scaled_dot_product_attention(rotate(q), rotate(k), v, is_causal=True)
            x = x + self.linear(
                h.transpose(1, 2).reshape(b, n, d), name + "attn.c_proj"
            )
            ff = self.linear(self.norm(x, name + "ln_2"), name + "mlp.fc_in")
            x = x + self.linear(F.gelu(ff, approximate="tanh"), name + "mlp.fc_out")
        return self.norm(x, prefix + ".ln_f")

    def embed(self, x, style=None):
        h = F.embedding(x[..., 0], self.text)
        # Sum only rows that carry audio. For the tiny batches used here,
        # allocating the full B x T x 16 x D tensor is avoidable.
        for j in range(16):
            symbol = x[..., j + 1]
            valid = symbol < 1024
            h = h + F.embedding(
                symbol.masked_fill(~valid, 0), self.audio[j]
            ) * valid.unsqueeze(-1)
        if style is not None and self.styles is not None:
            z = self.styles[style].to(self.dtype)
            h = h + z[:, None] * (
                (x[..., 0] == 6) | (x[..., 0] == 8) | (x[..., 0] == 9)
            ).unsqueeze(-1)
        return h

    def scores(self, h, y, k=16):
        # Position zero chooses END/next frame. The chosen slot is fed
        # into position one, producing the coarsest content code.
        codes = self.audio[self.idx[: k - 1], y[:, : k - 1]]
        local = torch.cat(
            [h[:, None], self.text[9:10].expand(len(h), 1, -1), codes], dim=1
        )
        vec = self.hidden(local, True)
        end = F.linear(vec[:, 0], self.text[7:10:2])
        z = torch.bmm(vec[:, 1:].transpose(0, 1), self.audio[:k].transpose(1, 2))
        return end, z.transpose(0, 1)

    def forward(self, x, s, row, t, y, stop, k=16):
        h = self.hidden(self.embed(x, s))[row, t]
        end, z = self.scores(h, y, k)
        loss = F.cross_entropy(
            z.reshape(-1, 1024).float(), y[:, :k].reshape(-1), reduction="none"
        ).reshape(len(y), k)
        loss = (loss * stop[:, None]).sum(0) / stop.sum().clamp_min(1)
        term = F.cross_entropy(end.float(), stop, reduction="none")
        err = (end.argmax(-1) != stop).float().mean()
        stop_loss = term.mean()
        return loss, stop_loss, err

    def dump(self, path):
        # Only the learned differences, never base weights.
        data = {k: v.detach().float().cpu().numpy() for k, v in self.named_parameters()}
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as f:
            np.savez(f, **data)
        tmp.replace(path)

    def load_deltas(self, path, alpha=1.0):
        with np.load(path, allow_pickle=False) as f, torch.no_grad():
            for k, x in self.params.items():
                if not k.endswith(".weight"):
                    continue
                stem = "layers." + self.key(k)
                if stem + ".a" not in f:
                    continue
                down = torch.from_numpy(f[stem + ".a"]).to(x.device)
                up = torch.from_numpy(f[stem + ".b"]).to(x.device)
                self.params[k] = (x.float() + float(alpha) * (up @ down)).to(x.dtype)
            if "styles" in f:
                self.styles = nn.Parameter(
                    torch.tensor(f["styles"] * alpha, device=self.device),
                    requires_grad=False,
                )


class Examples:
    def __init__(self, path, reference="studio-1-10", seed=71):
        self.rng = random.Random(seed)
        with np.load(path, allow_pickle=False) as f:
            meta = json.loads(f["manifest"].tobytes())
            self.rows = meta["examples"]
            self.codes = [
                np.asarray(f["a" + str(i)], dtype=np.int32)
                for i in range(len(self.rows))
            ]
        self.before, self.after, self.suffix = (
            meta[k] for k in ("prefix", "after", "suffix")
        )
        self.train = [j for j, r in enumerate(self.rows) if r[2] == "train"]
        self.val = [j for j, r in enumerate(self.rows) if r[2] == "valid"]
        self.refs = [
            j
            for j in self.train
            if self.rows[j][0]
            in (reference, "studio-3-06", "studio-5-09", "studio-1-10", "studio-1-06")
        ]
        self.ref = next(j for j in self.refs if self.rows[j][0] == reference)
        if len(self.refs) < 2:
            raise ValueError("need at least two references")

    def sample(self, n):
        return self.rng.sample(self.train, min(n, len(self.train)))

    def batch(self, indices, device, *, jitter=0.0, stride=1):
        prompts = []
        styles = []
        b = []
        t = []
        y = []
        stop = []
        for j, idx in enumerate(indices):
            _, style, _, ids = self.rows[idx]
            ri = self.ref
            if ri == idx or (jitter and self.rng.random() < jitter):
                ri = self.rng.choice([k for k in self.refs if k != idx])
            p = prompt(self.before, self.codes[ri], self.after, ids, self.suffix)[0]
            seq = self.codes[idx]
            frame = np.column_stack([np.full(len(seq), 9, np.int32), seq])
            prompts.append(np.concatenate([p, frame]))
            styles.append(style)
            for f in range(0, len(seq), stride):
                b.append(j)
                t.append(len(p) - 1 + f)
                y.append(seq[f])
                stop.append(1)
            b.append(j)
            t.append(len(p) - 1 + len(seq))
            y.append(np.zeros(16, np.int32))
            stop.append(0)
        x = np.full((len(prompts), max(map(len, prompts)), 17), 1024, np.int32)
        x[:, :, 0] = 3
        for j, p in enumerate(prompts):
            x[j, : len(p)] = p
        return tuple(
            torch.as_tensor(item, dtype=torch.long, device=device)
            for item in (x, styles, b, t, np.array(y), stop)
        )
