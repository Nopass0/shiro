"""Fit Shiro's small nonverbal opening decoder on approved voice assets, offline.

The validation frames are missing points inside the same gestures, not new
speakers or independent takes. A separate speech benchmark tests transfer.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F

from bench.voice_clock import digest
from shira.mel_reactions import HIDDEN, KINDS, VERSION, Reactions, features
from shira.optim import ShiraStep

# Only the initial nonverbal portion of each approved performance, in 10 ms.
SOURCES = {
    "laugh": ("chuckle", 0, 68),
    "giggle": ("giggle", 0, 56),
    "thought": ("hmm", 0, 54),
    "query": ("wonder", 0, 51),
    "surprise": ("surprise", 0, 53),
    "sigh": ("sigh", 5, 82),
    "gasp": ("gasp", 0, 40),
    "ack": ("ack", 0, 130),
}


def melbank():
    edges = 700 * np.expm1(np.linspace(0, np.log1p(12000 / 700), 102))
    hz = np.arange(513)[:, None] * (24000 / 1024)
    left = (hz - edges[:-2]) / np.diff(edges)[:-1]
    right = (edges[2:] - hz) / np.diff(edges)[1:]
    return np.maximum(0, np.minimum(left, right)).astype("f")


def condition(x):
    x = np.pad(x, (512, 512), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(x, 1024)[::256]
    m = np.abs(np.fft.rfft(frames * np.hanning(1025)[:-1], axis=1)) @ melbank()
    return np.log(np.maximum(m, 1e-5)).astype("f")


def data(root):
    cues, hashes = [], {}
    for name in KINDS:
        file, left, right = SOURCES[name]
        path = root / (file + ".wav")
        hashes[name] = digest(path)
        x, sr = sf.read(path, dtype="float32")
        if (
            sr != 24000
            or x.ndim != 1
            or len(x) < right * 240
            or not np.isfinite(x).all()
        ):
            raise ValueError(f"unexpected voice source {name}")
        cues.append(condition(x[left * 240 : right * 240]))
    return cues, hashes


class Decoder(nn.Module):
    def __init__(self, n=HIDDEN):
        super().__init__()
        self.input = nn.Linear(len(KINDS) + 25, n)
        self.hidden = nn.Linear(n, n)
        self.head = nn.Linear(n, 100)

    def forward(self, x):
        h = torch.sin(3.7 * self.input(x))
        z = torch.sin(self.hidden(h) * 2.7)
        return self.head(z)


def train(takes, steps, lr, seed):
    torch.manual_seed(seed)
    xx = torch.from_numpy(
        np.concatenate(
            [features(i, np.linspace(0, 1, len(m))) for i, m in enumerate(takes)]
        )
    )
    y = torch.from_numpy(np.concatenate(takes))
    mask = torch.from_numpy(np.concatenate([np.arange(len(m)) % 7 != 3 for m in takes]))
    dev = ~mask
    means = y[mask].mean(0)
    std = y[mask].std(0).clamp_min(1.0)
    target = (y - means) / std
    # No velocity supervision through a held-out frame or between two takes.
    w1 = mask[1:] & mask[:-1]
    w1[np.cumsum([len(m) for m in takes[:-1]]) - 1] = False
    model = Decoder()
    opt = ShiraStep(model.parameters(), lr=lr, cap=1.5)
    best = np.inf
    history = []
    for step in range(steps + 1):
        pred = model(xx)
        loss1 = F.smooth_l1_loss(pred[mask], target[mask], beta=0.28)
        loss2 = F.smooth_l1_loss(
            pred.diff(dim=0)[w1], target.diff(dim=0)[w1], beta=0.30
        )
        a = pred * std + means
        e = F.smooth_l1_loss(
            torch.logsumexp(2 * a[mask], dim=-1),
            torch.logsumexp(2 * y[mask], dim=-1),
            beta=0.7,
        )
        loss = loss1 + 0.10 * loss2 + 0.008 * e
        if step % 30 == 0 or step == steps:
            with torch.no_grad():
                dv = float((a - y)[dev].abs().mean())
                tr = float((a - y)[mask].abs().mean())
                history.append(
                    {
                        "step": step,
                        "train_loss": round(float(loss), 6),
                        "train_mae": round(tr, 6),
                        "dev_mae": round(dv, 6),
                    }
                )
                if dv < best:
                    best = dv
                    epoch = step
                    params = {
                        k.replace(".", "_"): v.detach().numpy().copy()
                        for k, v in model.named_parameters()
                    }
                    params.update(
                        means=means.numpy(),
                        std=std.numpy(),
                        frames=np.asarray([len(m) for m in takes], dtype=np.int32),
                    )
        if step == steps:
            break
        for group in opt.param_groups:
            group["lr"] = lr * (0.18 + 0.82 * np.cos(step / steps * np.pi / 2) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return params, {
        "optimizer": "ShiraStep",
        "initial_lr": lr,
        "steps": steps,
        "seed": seed,
        "train_frames": int(mask.sum()),
        "dev_frames": int(dev.sum()),
        "dev_metric": "Interpolation MAE of log-mel values on every seventh frame of the same training gestures",
        "constant_dev_mae": round(float((means - y[dev]).abs().mean()), 6),
        "best_step": epoch,
        "best_dev_mae": round(best, 6),
        "history": history,
    }


def run(args):
    if args.steps <= 0 or not 0 < args.lr < 0.1:
        raise ValueError("invalid gesture training schedule")
    torch.set_num_threads(1)
    source = digest(args.checkpoint)
    with np.load(args.dialogue, allow_pickle=False) as f:
        if f["source"].item() != source:
            raise ValueError("voice dialogue and checkpoint do not match")
    takes, hashes = data(args.input)
    params, meta = train(takes, args.steps, args.lr, args.seed)
    model = Reactions(source, params)
    errors = {}
    for i, (name, expected) in enumerate(zip(KINDS, takes, strict=True)):
        actual = model.decode(i, len(expected))
        held = np.arange(len(expected)) % 7 == 3
        errors[name] = round(float(np.abs(actual[held] - expected[held]).mean()), 6)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, version=VERSION, source=source, kinds=KINDS, **params)
    report = {
        "source": source,
        "version": VERSION,
        "assets": hashes,
        "sample_rate": 24000,
        "parameters": sum(
            v.size for k, v in params.items() if k not in ("frames", "means", "std")
        ),
        "bytes": args.out.stat().st_size,
        "digest": digest(args.out),
        "per_gesture_interpolation_mae": errors,
        **meta,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(report["digest"], meta["best_step"], meta["best_dev_mae"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("models/shiro-cl15.safetensors")
    )
    parser.add_argument(
        "--dialogue", type=Path, default=Path("models/voice_dialogue.npz")
    )
    parser.add_argument("--input", type=Path, default=Path("assets/voice"))
    parser.add_argument("--out", type=Path, default=Path("models/voice_reactions.npz"))
    parser.add_argument(
        "--report", type=Path, default=Path("reports/voice_reactions_fit.json")
    )
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--lr", type=float, default=0.0018)
    parser.add_argument("--seed", type=int, default=419)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
