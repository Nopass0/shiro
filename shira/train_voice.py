"""Adapt the voice of an open Russian VITS model on a small private corpus.

Frozen posterior and text encoders. Optimize likelihood along a fixed monotonic
alignment plus posterior reconstruction, and optionally synthesis similarity.
The packaged speaker checkpoint contains parameter deltas, no waveforms.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from .optim import optimizer, state_bytes
from .pronounce import Pronouncer
from .voice_measure import Speaker, filters


def base(path="data/raw/tts", device="cpu"):
    from transformers import VitsModel

    m = (
        VitsModel.from_pretrained(str(path), local_files_only=True)
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    for layer in m.modules():
        if torch.nn.utils.parametrize.is_parametrized(layer, "weight"):
            torch.nn.utils.parametrize.remove_parametrizations(layer, "weight")
    return m


def condition(m, style=None):
    g = m.embed_speaker.weight[:1, :, None]
    if style is not None and hasattr(m, "shira_prosody"):
        g = g + (style @ m.shira_prosody)[:, :, None]
    return g


def add_styles(m):
    if not hasattr(m, "shira_prosody"):
        m.register_parameter(
            "shira_prosody",
            torch.nn.Parameter(
                m.embed_speaker.weight.new_zeros((2, m.config.speaker_embedding_size)),
                requires_grad=False,
            ),
        )


def tone(m, codes):
    ids = torch.as_tensor(codes, device=m.device)
    return F.one_hot(ids, num_classes=3)[:, 1:].float()


def configure(m, mode):
    params = []
    for name, p in m.named_parameters():
        if name == "shira_prosody":
            scale = 9.0
        elif name == "embed_speaker.weight":
            scale = 12.0
        elif name == "decoder.cond.bias" or (
            name.startswith("flow.") and name.endswith("cond_layer.bias")
        ):
            scale = 8.0
        elif mode != "bias" and name.startswith("flow.") and ".conv_post." in name:
            scale = 1.0
        elif mode != "bias" and name.startswith("decoder.conv_pre."):
            scale = 0.45
        elif mode == "full" and name.startswith("decoder.upsampler.0."):
            scale = 0.08
        elif (
            mode == "full"
            and name.startswith("flow.")
            and ".wavenet.in_layers." in name
        ):
            scale = 0.1
        else:
            continue
        params.append((name, p.requires_grad_(True), scale, p.detach().clone()))
    return params


def save(params, file):
    save_file(
        {n: (p.detach() - init).contiguous().cpu() for n, p, _, init in params},
        str(file),
    )
    return hashlib.sha256(file.read_bytes()).hexdigest()


@torch.no_grad()
def restore(m, path):
    if path is None:
        return m
    weights = load_file(str(path))
    if "shira_prosody" in weights:
        add_styles(m)
    named = dict(m.named_parameters())
    for n, x in weights.items():
        if n not in named or named[n].shape != x.shape or not torch.isfinite(x).all():
            raise ValueError("invalid voice delta")
        named[n].add_(x.to(m.device))
    return m


def magnitude(x, n=1024, hop=256):
    pad = (n - hop) // 2
    x = F.pad(x.float(), (pad, pad), mode="reflect")
    return (
        torch.stft(
            x,
            n,
            hop,
            n,
            torch.hann_window(n, device=x.device),
            center=False,
            return_complex=True,
        )
        .abs()
        .clamp_min(1e-5)
    )


def align(cost):
    # Each frame stays on the same symbol or advances one. Every symbol is used.
    frames, chars = cost.shape
    if not frames >= chars > 0:
        raise ValueError("unreachable monotonic path")
    prev = np.full(chars, np.inf)
    prev[0] = 0
    step = np.zeros((frames, chars), bool)
    for i, row in enumerate(cost):
        if i:
            step[i, 1:] = prev[:-1] < prev[1:]
            prev[1:] = np.minimum(prev[:-1], prev[1:])
        prev += row
    if not np.isfinite(prev[-1]):
        raise ValueError("bad alignment")
    path = np.empty(frames, dtype=np.int64)
    j = chars - 1
    for i in reversed(range(frames)):
        path[i] = j
        if step[i, j]:
            j -= 1
    return path


def distance(z, mu, logs):
    return (0.5 * ((z - mu) * torch.exp(-logs)).square() + logs).mean()


def read_samples(file):
    with zipfile.ZipFile(file) as f:
        for rec in json.loads(f.read("manifest.json")):
            duration = rec["seconds"]
            if not 0 < duration < 20:
                raise ValueError("invalid duration")
            samples = round(duration * 16000)
            pcm, sr = sf.read(
                io.BytesIO(f.read(rec["id"] + ".flac")), frames=samples, dtype="float32"
            )
            if sr != 16000 or len(pcm) != samples or pcm.ndim != 1:
                raise ValueError(rec["id"])
            yield rec, pcm


@torch.no_grad()
def prepare(m, source, accent, speaker):
    pre = Pronouncer(accent)
    data = []
    for rec, pcm in read_samples(source):
        x = torch.as_tensor(pcm, device=m.device).unsqueeze(0)
        ids = torch.as_tensor(pre.encode(rec["text"]), device=m.device).unsqueeze(0)
        y = m.text_encoder(ids, torch.ones_like(ids[..., None], dtype=torch.float32))
        mu, logs = y.prior_means[0], y.prior_log_variances[0]
        spec = magnitude(x)
        frames = spec.size(-1)
        if frames < max(32, ids.size(-1)):
            print("short", rec["id"], frames, ids.size(-1))
            continue
        mask = torch.ones_like(spec[:, :1])
        _, mean, sd = m.posterior_encoder(spec, mask, condition(m))
        mapped = m.flow(mean, mask, condition(m))[0].T
        precision = torch.exp(-2 * logs)
        cost = (
            0.5 * mapped.square() @ precision.T
            - mapped @ (mu * precision).T
            + (0.5 * mu.square() * precision + logs).sum(-1)
        )
        path = torch.as_tensor(align(cost.cpu().numpy()), device=m.device)
        data.append(
            dict(
                id=rec["id"],
                split=rec["split"],
                seconds=rec["seconds"],
                style=rec.get("style", 0),
                x=x,
                z=mean,
                l=sd,
                mu=mu[path].T.unsqueeze(0),
                logs=logs[path].T.unsqueeze(0),
                ids=ids,
                w=speaker(x),
                frames=frames,
            )
        )
    return data


def mel(x, bank):
    return (bank @ magnitude(x)).clamp_min(1e-4).log()


def batch(data, rng, size, n):
    choices = rng.choices([t for t in data if t["frames"] >= n], k=size)
    starts = [rng.randrange(t["frames"] - n + 1) for t in choices]

    def crop(key, hop=1):
        return torch.cat(
            [t[key][..., i * hop : (i + n) * hop] for t, i in zip(choices, starts)]
        )

    return (
        crop("z"),
        crop("l"),
        crop("mu"),
        crop("logs"),
        crop("x", 256),
        [t["style"] for t in choices],
    )


def objective(m, pack, bank, spk, ref, style, noise, spectral=0.0):
    z, ls, mu, logs, x, moods = pack
    g = condition(m, tone(m, moods) if hasattr(m, "shira_prosody") else None)
    mask = torch.ones_like(z[:, :1])
    post = z + noise * torch.randn_like(z) * ls.exp()
    prior = m.flow(post, mask, g)
    kl = distance(prior, mu, logs) - ls.mean() - 0.5
    pred = m.decoder(post, g).squeeze(1)
    # Ignore boundaries when matching a crop to the original signal.
    loss = (mel(pred, bank) - mel(x, bank)).abs()[:, :, 3:-3].mean()
    ident = torch.zeros((), device=z.device)
    if style:
        latent = mu + 0.57 * torch.randn_like(mu) * logs.exp()
        sample = m.decoder(m.flow(latent, mask, g, reverse=True), g).squeeze(1)
        ident = 1.0 - (spk(sample) * ref).sum(-1).mean()
    total = kl + 0.95 * loss + style * ident
    if spectral:
        # Match pitch resolution at 128 ms and articulation at 32 ms.
        multires = 0
        for n in (512, 2048):
            ps = magnitude(pred, n, n // 4)[..., 2:-2]
            xs = magnitude(x, n, n // 4)[..., 2:-2]
            a = ps.clamp_min(1.0e-3).log()
            b = xs.clamp_min(1.0e-3).log()
            multires = multires + 0.5 * (a - b).abs().mean()
        total = total + spectral * multires
        if hasattr(m, "shira_prosody"):
            total = total + 0.015 * m.shira_prosody.square().mean()
    return total, (kl, loss, ident)


@torch.no_grad()
def evaluate(m, val, bank, spk, ref):
    measures = []
    m.noise_scale = 0.52
    m.noise_scale_duration = 0.25
    with torch.random.fork_rng(devices=[0] if m.device.type == "cuda" else []):
        torch.manual_seed(7145)
        for t in val:
            pack = tuple(t[k] for k in ["z", "l", "mu", "logs", "x"])
            pack = (*pack[:-1], pack[-1][..., : t["frames"] * 256], [t["style"]])
            _, (kl, loss, _) = objective(m, pack, bank, spk, ref, 0, 0.8)
            original = m.embed_speaker.weight[0].clone()
            if hasattr(m, "shira_prosody"):
                m.embed_speaker.weight[0].copy_(
                    condition(m, tone(m, [t["style"]]))[0, :, 0]
                )
            try:
                out = m(t["ids"], speaker_id=0).waveform
            finally:
                m.embed_speaker.weight[0].copy_(original)
            sim = (spk(out) @ ref.T).mean()
            real = (t["w"] @ ref.T).mean()
            measures.append([kl.item(), loss.item(), sim.item(), real.item()])
    kl, rec, sim, real = np.mean(measures, axis=0).tolist()
    return dict(
        kl=kl,
        logmel=rec,
        similarity=sim,
        target_similarity=real,
        score=kl + 0.95 * rec - 0.38 * sim,
    )


def run(a):
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    if a.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    a.out.mkdir(exist_ok=True, parents=True)
    m = base(a.base, a.device)
    spk = Speaker(a.speaker, a.device)
    bank = filters(1024).to(a.device)
    print("preparing", flush=True)
    data = prepare(m, a.source, a.accent, spk)
    train = [t for t in data if t["split"] == "train"]
    val = [t for t in data if t["split"] == "valid"]
    if len(train) < 5 or not val:
        raise ValueError("need separate validation data")
    ref = F.normalize(
        torch.stack([t["w"] for t in train if t["seconds"] > 2.5]).mean(0)
    )
    if a.prosody:
        add_styles(m)
    params = configure(m, a.mode)
    scales = sorted(set(f for _, _, f, _ in params))
    groups = [
        dict(
            params=[p for _, p, f, _ in params if f == scale],
            lr=a.lr * scale,
            scale=scale,
        )
        for scale in scales
    ]
    opt = optimizer(a.optimizer, groups, a.lr)
    log = dict(
        train=len(train),
        valid=len(val),
        train_seconds=sum(t["seconds"] for t in train),
        valid_seconds=sum(t["seconds"] for t in val),
        source=hashlib.sha256(a.source.read_bytes()).hexdigest(),
        seed=a.seed,
        mode=a.mode,
        optimizer=a.optimizer,
        lr=a.lr,
        style=a.style,
        batch=a.batch,
        spectral=a.spectral,
        prosody=a.prosody,
        styles=[sum(t["style"] == i for t in train) for i in range(3)],
        trainable=sum(p.numel() for _, p, _, _ in params),
        history=[],
    )
    print("summary", log, flush=True)
    best = float("inf")
    start = time.monotonic()
    for step in range(a.steps + 1):
        if step % a.every == 0 or step == a.steps:
            values = evaluate(m, val, bank, spk, ref)
            row = dict(
                step=step,
                seconds=round(time.monotonic() - start, 2),
                **{k: round(v, 7) for k, v in values.items()},
            )
            print("VALID", json.dumps(row), flush=True)
            if not math.isfinite(row["score"]):
                raise FloatingPointError("invalid voice")
            if row["score"] < best:
                best = row["score"]
                log["best_step"] = step
                log["sha256"] = save(params, a.out / "best.safetensors")
            log["history"].append(row)
            log["opt_bytes"] = state_bytes(opt)
            log["peak_memory"] = (
                torch.cuda.max_memory_allocated() if a.device == "cuda" else None
            )
            (a.out / "training.json").write_text(json.dumps(log, indent=2) + "\n")
            if step == a.steps:
                break
        lr = (
            a.lr
            * min(1.0, (step + 1) / max(1, min(30, a.steps / 8)))
            * (0.15 + 0.85 * math.cos(0.5 * math.pi * step / a.steps) ** 2)
        )
        for g in opt.param_groups:
            g["lr"] = lr * g["scale"]
        style = a.style if step % 4 == 3 else 0.0
        pack = batch(
            train,
            rng,
            a.batch if not style else max(1, a.batch // 2),
            48 if not style else 100,
        )
        opt.zero_grad(set_to_none=True)
        loss, terms = objective(m, pack, bank, spk, ref, style, 1.0, a.spectral)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for _, p, _, _ in params], 2.0, error_if_nonfinite=True
        )
        opt.step()
        if step < 4 or (step + 1) % 100 == 0:
            print(
                "loss",
                step + 1,
                [round(v.detach().item(), 4) for v in terms],
                flush=True,
            )


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path, default=Path("data/raw/tts"))
    p.add_argument("--speaker", type=Path, default=Path("data/raw/wespeaker.onnx"))
    p.add_argument("--source", type=Path, default=Path("data/raw/voice/voice.zip"))
    p.add_argument("--accent", type=Path, default=Path(".local/models/accent.bin"))
    p.add_argument("--out", type=Path, default=Path("runs/voice"))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--mode", choices=("bias", "medium", "full"), default="medium")
    p.add_argument("--steps", type=int, default=1200)
    p.add_argument("--seed", type=int, default=310)
    p.add_argument("--every", type=int, default=100)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--batch", type=int, default=6)
    p.add_argument("--lr", type=float, default=0.00034)
    p.add_argument("--style", type=float, default=0.19)
    p.add_argument("--optimizer", default="shira")
    p.add_argument("--prosody", action="store_true")
    p.add_argument("--spectral", type=float, default=0.0)
    return p.parse_args()


if __name__ == "__main__":
    run(args())
