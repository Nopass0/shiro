"""Independent F5/DiT + Vocos CPU research path, using pinned model tensors only.

No external Python, pickle objects or notebooks are executed. See docs/acoustic.md
for provenance. This prototype does not replace the compact shipping runtime.
"""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from scipy.signal import resample_poly

from shira.pronounce import Pronouncer

F5 = "Andreevai/f5-tts-russian-emotional/resolve/198178f5c02f107379945d60120c52c21595eab0/"
VOCODER = "charactr/vocos-mel-24khz/resolve/0feb3fdd929bcd6649e0e7c5a688cf7dd012ef21/"
WEIGHTS = {
    "vocos.pt": (
        VOCODER + "pytorch_model.bin",
        "97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a",
    ),
    "model.safetensors": (
        F5 + "model.safetensors",
        "222bcdf3884127e8af49e46c2758911080f3868b305715d9a643fc4e39db565a",
    ),
    "vocab.txt": (
        F5 + "vocab.txt",
        "2a05f992e00af9b0bd3800a8d23e78d520dbd705284ed2eedb5f4bd29398fa3c",
    ),
}


def verify(path, download=False):
    path.mkdir(exist_ok=True, parents=True)
    for k, (url, sha) in WEIGHTS.items():
        p = path / k
        if not p.is_file() and download:
            import shutil
            import urllib.request

            tmp = path / (k + ".part")
            with (
                urllib.request.urlopen(
                    "https://huggingface.co/" + url, timeout=180
                ) as r,
                tmp.open("wb") as f,
            ):
                shutil.copyfileobj(r, f, 1 << 20)
            with tmp.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                    raise ValueError("weight digest " + k)
            tmp.replace(p)
        with p.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                raise ValueError("weight digest " + k)


class Parameters:
    def __init__(self, params):
        self.t = params

    def linear(self, key, x):
        return F.linear(x, self.t[key + ".weight"], self.t[key + ".bias"])

    def conv(self, key, x):
        w = self.t[key + ".weight"]
        g = x.shape[-1] // w.shape[1]
        return F.conv1d(
            x.transpose(1, 2),
            w,
            self.t[key + ".bias"],
            padding=w.shape[-1] // 2,
            groups=g,
        ).transpose(1, 2)

    def norm(self, key, x):
        return F.layer_norm(
            x, (x.shape[-1],), self.t[key + ".weight"], self.t[key + ".bias"], eps=1e-6
        )


class Voc(Parameters):
    def __init__(self, root):
        super().__init__(
            torch.load(root / "vocos.pt", map_location="cpu", weights_only=True)
        )

    def condition(self, x):
        win = self.t["feature_extractor.mel_spec.spectrogram.window"]
        spec = torch.stft(
            x, 1024, hop_length=256, window=win, return_complex=True
        ).abs()
        fb = self.t["feature_extractor.mel_spec.mel_scale.fb"]
        return (spec.T @ fb).clamp(min=1e-5).log()

    def render_batch(self, mel):
        x = self.norm("backbone.norm", self.conv("backbone.embed", mel))
        for i in range(8):
            p = f"backbone.convnext.{i}."
            y = self.norm(p + "norm", self.conv(p + "dwconv", x))
            x = x + self.t[p + "gamma"] * self.linear(
                p + "pwconv2", F.gelu(self.linear(p + "pwconv1", y))
            )
        x = self.norm("backbone.final_layer_norm", x)
        amplitude, angle = self.linear("head.out", x).chunk(2, -1)
        spec = torch.polar(amplitude.exp().clamp(max=100), angle)
        return torch.istft(
            spec.mT, 1024, hop_length=256, window=self.t["head.istft.window"]
        )

    def render(self, mel):
        return self.render_batch(mel)[0]


class Russian(Parameters):
    def __init__(self, root, dtype=torch.float32, mask=True, device="cpu"):
        super().__init__(
            {
                k.removeprefix("transformer."): v.to(device=device, dtype=dtype)
                for k, v in load_file(str(root / "model.safetensors")).items()
                if k.startswith("transformer.")
            }
        )
        self.vocab = {
            s: i
            for i, s in enumerate((root / "vocab.txt").read_text("utf-8").splitlines())
        }
        self.device = torch.device(device)
        self.voc = Voc(root)
        self.voc.t = {k: v.to(device) for k, v in self.voc.t.items()}
        self.dtype = dtype
        self.mask = mask

    def words(self, texts, n, cfg):
        """Each row can have a different text length inside a duration bucket."""
        if isinstance(texts, str):
            texts = [texts]
        source = torch.zeros((len(texts), n), dtype=torch.long)
        for i, text in enumerate(texts):
            symbols = [self.vocab.get(c, 0) + 1 for c in text[:n]]
            source[i, : len(symbols)] = torch.tensor(symbols)
        source = source.to(self.device)
        lengths = torch.tensor(list(map(len, texts)), device=self.device)
        if cfg:
            source = torch.cat((source, torch.zeros_like(source)), 0)
            lengths = lengths.repeat(2)
        idx = torch.arange(n, device=self.device)
        valid = (idx[None] < lengths[:, None])[..., None]
        z = F.embedding(source, self.t["text_embed.text_embed.weight"])
        freq = 10000.0 ** (-torch.arange(256, device=self.device) / 256.0)
        phase = torch.outer(idx.float(), freq)
        z = z + torch.cat([phase.cos(), phase.sin()], 1).to(self.dtype)
        if self.mask:
            z = z * valid
        for i in range(4):
            p = f"text_embed.text_blocks.{i}."
            y = self.norm(p + "norm", self.conv(p + "dwconv", z))
            y = F.gelu(self.linear(p + "pwconv1", y))
            g = y.norm(dim=1, keepdim=True)
            y = (
                y
                * (
                    1
                    + self.t[p + "grn.gamma"] * (g / (g.mean(-1, keepdim=True) + 1e-6))
                )
                + self.t[p + "grn.beta"]
            )
            z = z + self.linear(p + "pwconv2", y)
            if self.mask:
                z = z * valid
        return z

    def time(self, t):
        phase = 1000.0 * torch.outer(
            t, 10000.0 ** (-torch.arange(128, device=self.device) / 127.0)
        )
        x = torch.cat([phase.sin(), phase.cos()], -1).to(self.dtype)
        return F.silu(
            self.linear(
                "time_embed.time_mlp.2", F.silu(self.linear("time_embed.time_mlp.0", x))
            )
        )

    def velocity(self, x, embed, condition, mod, rope, guide):
        a = torch.cat([torch.cat([x, x]) if guide else x, condition, embed], -1)
        z = self.linear("input_embed.proj", a)
        s = F.mish(self.conv("input_embed.conv_pos_embed.conv1d.0", z))
        z = z + F.mish(self.conv("input_embed.conv_pos_embed.conv1d.2", s))
        b, n, _ = z.shape
        cos, sin = rope

        def head(y):
            return y.reshape(b, n, 16, 64).transpose(1, 2)

        def rotate(y):
            u, v = head(y).reshape(b, 16, n, 32, 2).unbind(-1)
            return torch.stack([u * cos - v * sin, u * sin + v * cos], -1).flatten(-2)

        for i in range(22):
            p = f"transformer_blocks.{i}."
            bias, gain, mix, bias2, gain2, mix2 = mod[i].chunk(6, -1)
            y = F.layer_norm(z, (1024,), eps=1e-6) * (1 + gain) + bias
            q = rotate(self.linear(p + "attn.to_q", y))
            k = rotate(self.linear(p + "attn.to_k", y))
            v = head(self.linear(p + "attn.to_v", y))
            h = (
                F.scaled_dot_product_attention(q, k, v)
                .transpose(1, 2)
                .reshape(b, n, -1)
            )
            z = z + mix * self.linear(p + "attn.to_out.0", h)
            y = F.layer_norm(z, (1024,), eps=1e-6) * (1 + gain2) + bias2
            y = F.gelu(self.linear(p + "ff.ff.0.0", y), approximate="tanh")
            z = z + mix2 * self.linear(p + "ff.ff.2", y)
        scale, shift = mod[22].chunk(2, -1)
        flow = self.linear(
            "proj_out", F.layer_norm(z, (1024,), eps=1e-6) * (1 + scale) + shift
        )
        if guide == 0:
            return flow
        cond, uncond = flow.chunk(2, 0)
        return cond + guide * (cond - uncond)

    @torch.inference_mode()
    def reference(self, audio):
        x = torch.as_tensor(audio, dtype=torch.float32, device=self.device)
        if not 24000 <= len(x) < 24_000 * 14:
            raise ValueError("one short reference is required")
        x = x * (0.1 / x.square().mean().sqrt().clamp(min=0.004)).clamp(0.75, 5)
        return self.voc.condition(x)

    @torch.inference_mode()
    def batch(self, cond, ref, texts, frames, steps=12, guide=1.8, seeds=None):
        """Sample different phrases at a common acoustic length with one reference."""
        if not texts or not ref or not steps or frames < 34 or frames > 1800:
            raise ValueError("invalid sample settings")
        m = len(cond) - 1
        n = m + frames
        spoken = [ref.strip() + " " + text.strip() for text in texts]
        if n > 2500 or n < max(map(len, spoken)):
            raise ValueError("duration")
        emb = self.words(spoken, n, guide != 0)
        b = len(spoken)
        if seeds is None:
            seeds = range(b)
        if len(seeds) != b:
            raise ValueError("provide one random seed per row")
        z = torch.stack(
            [
                torch.randn(
                    (n, 100),
                    generator=torch.Generator(device=self.device).manual_seed(seed),
                    device=self.device,
                )
                for seed in seeds
            ]
        ).to(self.dtype)
        condition = torch.zeros(
            (emb.shape[0], n, 100), dtype=self.dtype, device=self.device
        )
        condition[:b, : len(cond)] = cond.to(self.dtype)
        phase = torch.outer(
            torch.arange(n, device=self.device).float(),
            self.t["rotary_embed.inv_freq"].float(),
        )
        rope = (phase.cos().to(self.dtype), phase.sin().to(self.dtype))
        schedule = (
            1 - torch.linspace(0, torch.pi / 2, steps + 1, device=self.device).cos()
        )
        t = self.time(schedule[:-1])
        h = [
            self.linear(f"transformer_blocks.{i}.attn_norm.linear", t)
            for i in range(22)
        ]
        h.append(self.linear("norm_out.linear", t))
        for i, scale in enumerate(schedule.diff().unbind()):
            z = z + scale * self.velocity(
                z, emb, condition, [y[i] for y in h], rope, guide
            )
        return z[:, m:].float()

    @torch.inference_mode()
    def synth(self, audio, ref, text, speed=1.0, steps=16, guide=1.8, seed=731):
        cond = self.reference(audio)
        frames = max(40, int((len(cond) - 1) * len(text) / len(ref) / speed))
        mel = self.batch(cond, ref, [text], frames, steps, guide, [seed])
        return self.voc.render(mel).cpu().numpy()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--out", type=Path, default=Path("runs/f5"))
    p.add_argument("--weights", type=Path, default=Path("data/raw/f5"))
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--steps", type=int, nargs="+", default=[8, 16])
    p.add_argument("--ref", default="pick04-3")
    p.add_argument(
        "--text",
        default="Ты пока рассказывай, я слушаю. Кажется, я нашла нужную строчку!",
    )
    p.add_argument("--rate", type=float, default=1.04)
    p.add_argument("--guide", type=float, default=1.8)
    p.add_argument("--device", default="cpu")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--stress", action="store_true")
    p.add_argument("--download", action="store_true")
    p.add_argument("--v0", action="store_true")
    args = p.parse_args()
    from scripts.acoustic_extend import clip

    torch.set_num_threads(args.threads)
    verify(args.weights, args.download)
    args.out.mkdir(exist_ok=True, parents=True)
    stem, num = args.ref.rsplit("-", 1)
    x, ref = clip(args.folder, stem, int(num))
    x = resample_poly(x.mean(axis=1), 1, 2)
    text = args.text
    if args.stress:
        prep = Pronouncer(Path(".local/models/accent.bin"))
        ref, text = prep.stress(ref), prep.stress(text)
    print(ref, text, flush=True)
    net = Russian(
        args.weights,
        torch.bfloat16 if args.bf16 else torch.float32,
        not args.v0,
        args.device,
    )
    print("ready", flush=True)
    with torch.inference_mode():
        y = net.voc.render(net.voc.condition(torch.from_numpy(x).to(net.device))[None])
        sf.write(args.out / "control.wav", y.cpu().numpy(), 24000)
    for n in args.steps:
        start = time.perf_counter()
        y = net.synth(x, ref, text, speed=args.rate, steps=n, guide=args.guide)
        elapsed = time.perf_counter() - start
        seconds = len(y) / 24000
        print(
            n,
            round(seconds, 3),
            round(elapsed, 3),
            round(elapsed / seconds, 3),
            flush=True,
        )
        sf.write(args.out / f"n{n}.wav", np.clip(y, -0.999, 0.999), 24000)
