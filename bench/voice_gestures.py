"""Fit the standalone cl15 gesture network with approved local voice assets.

The fixed source windows are in hundredths of a second. A held-out point
checks interpolation within a performance. No separate speaker or new gesture
is implied. At inference a shared time-conditioned network replaces all
performance arrays. See bench.voice_gestures_eval for the PCM path.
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
from bench.voice_reactions import condition
from shira.mel_gestures import FIELDS, HIDDEN, KINDS, VERSION, Gestures, coordinates
from shira.optim import ShiraStep

# The archived "whistle_low" is a rounded voiced exclamation. Preserve this
# sound as woo. Both actual whistles derive from the whistle trajectory.
SOURCES = {
    "whistle": ("whistle", 2, 185),
    "woo": ("whistle_low", 0, 145),
    "swoop": ("swoop", 3, 101),
    "tut": ("tut", 0, 82),
    "clicks": ("clicks", 14, 92),
    "trill": ("trill", 0, 133),
    "sigh": ("sigh", 6, 85),
    "ahem": ("ahem", 0, 75),
    "sniff": ("sniff", 0, 64),
    "puff": ("puff", 0, 148),
    "effort": ("effort", 0, 189),
    "grunt": ("grunt", 4, 166),
    "groan": ("groan", 2, 129),
    "chuckle": ("chuckle", 0, 73),
    "burst": ("burst", 0, 203),
    "gasp": ("gasp", 0, 44),
    "ack": ("ack", 0, 132),
    "scream": ("scream", 0, 145),
}


def data(folder):
    values, hashes = [], {}
    for name in KINDS:
        stem, start, stop = SOURCES[name]
        path = folder / (stem + ".wav")
        hashes[name] = digest(path)
        x, sr = sf.read(path, dtype="f")
        if (
            sr != 24000
            or x.ndim != 1
            or len(x) < 240 * stop
            or not np.isfinite(x).all()
        ):
            raise ValueError(f"bad vocal source {name}")
        values.append(condition(x[start * 240 : stop * 240]))
    return values, hashes


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.i = nn.Linear(FIELDS["i_weight"][1], HIDDEN)
        self.h = nn.Linear(HIDDEN, HIDDEN)
        self.o = nn.Linear(HIDDEN, 100)

    def forward(self, x):
        hidden = torch.sin(3.25 * self.i(x))
        return self.o(torch.sin(2.1 * self.h(hidden)))


def held(i, n):
    return (np.arange(n) + 2 * i) % 9 == 4


def train(takes, steps, seed, lr):
    if not 0 < steps or not 0 < lr < 0.1:
        raise ValueError("invalid training schedule")
    torch.manual_seed(seed)
    frames = np.asarray([len(m) for m in takes], "i4")
    obs = torch.from_numpy(np.concatenate(takes))
    features = torch.from_numpy(
        np.concatenate(
            [
                coordinates(i, np.linspace(0.0, 1.0, n), int(n))
                for i, n in enumerate(frames)
            ]
        )
    )
    dev = torch.from_numpy(np.concatenate([held(i, n) for i, n in enumerate(frames)]))
    train = ~dev
    smooth = train[1:] & train[:-1]
    smooth[np.cumsum(frames[:-1]) - 1] = False
    mu = obs[train].mean(0)
    sigma = obs[train].std(0).clip(1.0, 4.0)
    target = (obs - mu) / sigma
    model = Decoder()
    optim = ShiraStep(model.parameters(), lr=lr, cap=1.5)
    best = float("inf")
    history = []
    for step in range(steps + 1):
        z = model(features)
        pred = z * sigma + mu
        value = F.smooth_l1_loss(z[train], target[train], beta=0.24)
        delta = F.smooth_l1_loss(
            z.diff(dim=0)[smooth], target.diff(dim=0)[smooth], beta=0.3
        )
        actual = torch.logsumexp(pred[train] * 2, dim=1)
        expected = torch.logsumexp(obs[train] * 2, dim=1)
        level = F.smooth_l1_loss(actual, expected, beta=0.70)
        loss = value + 0.10 * delta + 0.014 * level
        if step % 35 == 0 or step == steps:
            with torch.no_grad():
                err = (pred - obs).abs()
                score = float(err[dev].mean())
                result = {
                    "step": step,
                    "loss": round(float(loss), 6),
                    "train_mae": round(float(err[train].mean()), 6),
                    "dev_mae": round(score, 6),
                }
                history.append(result)
                if step % 175 == 0:
                    print(result, flush=True)
                if score < best:
                    best = score
                    winner = step
                    params = {
                        k.replace(".", "_"): v.detach().numpy().copy()
                        for k, v in model.named_parameters()
                    }
                    params.update(mu=mu.numpy(), sigma=sigma.numpy(), frames=frames)
        if step < steps:
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
    return params, {
        "steps": steps,
        "lr": lr,
        "seed": seed,
        "winner": winner,
        "train_frames": int(train.sum()),
        "dev_frames": int(dev.sum()),
        "loss": "Smooth L1 on normalized log mel + 0.10 adjacent-frame velocity + 0.014 log power",
        "validation": "Mean absolute log-mel error at every ninth frame, staggered by gesture. Interpolation only. All 18 performances are represented in training.",
        "constant_dev_mae": round(float((obs[dev] - mu).abs().mean()), 6),
        "best_dev_mae": round(best, 6),
        "history": history,
    }


def run(args):
    torch.set_num_threads(1)
    checkpoint = digest(args.checkpoint)
    with np.load(args.profile, allow_pickle=False) as z:
        if checkpoint != z["source"].item():
            raise ValueError("profile and checkpoint mismatch")
    takes, hashes = data(args.input)
    params, result = train(takes, args.steps, args.seed, args.lr)
    g = Gestures(checkpoint, params)
    scores = {}
    for i, (name, expected) in enumerate(zip(KINDS, takes, strict=True)):
        n = len(expected)
        y = g.decode(i, np.linspace(0.0, 1.0, n))
        mask = held(i, n)
        scores[name] = {
            "frames": n,
            "train_mae": round(float(np.abs(y[~mask] - expected[~mask]).mean()), 6),
            "dev_mae": round(float(np.abs(y[mask] - expected[mask]).mean()), 6),
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, version=VERSION, source=checkpoint, kinds=KINDS, **params)
    loaded = Gestures.load(args.out, checkpoint)
    if loaded is None:
        raise ValueError("gesture profile failed validation")
    report = {
        "source": checkpoint,
        "profile": digest(args.out),
        "version": VERSION,
        "parameters": sum(
            v.size for k, v in params.items() if k not in ("frames", "mu", "sigma")
        ),
        "bytes": args.out.stat().st_size,
        "sample_rate": 24000,
        "input_sha256": hashes,
        "per_gesture": scores,
        "runtime_metric": "Evaluated after the inference mel clamp, NumPy float32",
        **result,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    print(report["profile"], report["winner"], report["best_dev_mae"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("assets/voice"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("models/shiro-cl15.safetensors")
    )
    parser.add_argument(
        "--profile", type=Path, default=Path("models/voice_profile.npz")
    )
    parser.add_argument("--out", type=Path, default=Path("models/voice_gestures.npz"))
    parser.add_argument(
        "--report", type=Path, default=Path("reports/voice_gestures_fit.json")
    )
    parser.add_argument("--steps", type=int, default=1540)
    parser.add_argument("--seed", type=int, default=801)
    parser.add_argument("--lr", type=float, default=0.0015)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
