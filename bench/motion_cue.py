"""Calibrate next control boundaries from current and older motor outputs.

The visual encoder stays fixed. A 20 Hz runtime needs only the current logits,
four motion scalars, and two old rows. More distant labels are supervision only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bench.motion_early import stats
from bench.motion_eval import apply, load, output
from bench.train_motion import chunks, episodes, f1
from shira.motion import BINS, MOTOR, WIDTH, decode
from shira.optim import optimizer, state_bytes

BASE = Path("models/motion.npz")
LOOK = 9
N = 7
MARGIN = 0.75
LABELS = N + 2
INPUTS = MOTOR + 11 + 4
START = 0
Z = 2
HISTORY = 3


def identity():
    return hashlib.sha256(BASE.read_bytes()).hexdigest()


def cache(root, source, parts):
    root.mkdir(exist_ok=True, parents=True)
    model = load(BASE)
    uid = identity()
    for part in parts:
        total = count = 0
        for info, x, y in episodes(source, part):
            path = root / (info["episode"].replace("/", "-") + ".npz")
            if path.exists():
                with np.load(path, allow_pickle=False) as saved:
                    if (
                        str(saved["identity"]) != uid
                        or info != json.loads(saved["info"].tobytes())
                        or saved["v"].shape != (len(y), INPUTS)
                        or not np.array_equal(saved["y"], y)
                    ):
                        raise ValueError("cache changed")
            else:
                v = np.column_stack((output(model, x), x[:, WIDTH - 4 :])).astype("f")
                if v.shape != (len(y), INPUTS) or not np.isfinite(v).all():
                    raise ValueError("invalid visual predictions")
                stage = path.with_suffix(".tmp")
                with stage.open("wb") as f:
                    np.savez(
                        f,
                        v=v,
                        y=y,
                        identity=uid,
                        info=np.frombuffer(json.dumps(info).encode(), "B"),
                    )
                stage.replace(path)
            total += len(y)
            count += 1
            if count % 20 == 0:
                print("cached", part, count, total, flush=True)
        if not total:
            raise ValueError("missing episodes")
        print("ready", part, count, total, flush=True)


def target(y):
    return np.column_stack((y[:, :N], y[:, -1] <= -MARGIN, y[:, -1] >= MARGIN)).astype(
        "f"
    )


def stack(v):
    """A stream reset is zero innovation, not a simulated black frame."""
    out = []
    for offset in range(HISTORY):
        out.append(v[np.maximum(0, np.arange(len(v)) - offset)])
    return np.column_stack((out[0], out[0] - out[1], out[1] - out[2]))


def prepare(root, part):
    split = []
    uid = identity()
    for path in sorted(root.glob("c??-?????.npz")):
        with np.load(path, allow_pickle=False) as z:
            info = json.loads(z["info"].tobytes())
            if info["part"] != part:
                continue
            if str(z["identity"]) != uid or (part == "test") != (
                info["fold"] == "test"
            ):
                raise ValueError("invalid role")
            y, v = z["y"], z["v"]
            if len(y) < 4 or len(y) != len(v):
                raise ValueError("short episode")
            e = target(y)
            future = np.vstack((e[1:], e[-1:]))
            # Label targets only. Hidden state never consumes these columns.
            before = np.vstack((e[:1], e[:-1]))
            change = np.abs(e - before)
            valid = np.arange(len(e))
            split.append(
                (
                    info["episode"],
                    stack(v),
                    y,
                    e,
                    future,
                    change,
                    valid > 0,
                    valid + 1 < len(e),
                )
            )
    if not split:
        raise ValueError("empty split")
    episodes0 = [r[0] for r in split]
    if len(set(episodes0)) != len(split):
        raise ValueError("duplicate episode")
    begins = np.cumsum([0] + [len(r[1]) for r in split[:-1]]).tolist()
    x, y, c, a, b, mask, fmask = map(
        np.concatenate, zip(*(r[1:] for r in split), strict=True)
    )
    return (x, y, c, a, b, mask, fmask), episodes0, begins


def prior(z):
    look = z[:, 9 + BINS : MOTOR]
    # A signed direction vs all other yaw bins. Two marginal logits.
    left = torch.logsumexp(look[:, :5], dim=1) - torch.logsumexp(look[:, 5:], dim=1)
    right = torch.logsumexp(look[:, 10:], dim=1) - torch.logsumexp(look[:, :10], dim=1)
    return torch.cat((z[:, :7], left[:, None], right[:, None]), -1)


class Cue(nn.Module):
    """Predict a small correction of the current motor logits at fixed time cost."""

    def __init__(self, hidden, dim):
        super().__init__()
        self.proj = nn.Linear(dim, hidden)
        self.out = nn.Linear(hidden, LABELS * 3)
        with torch.no_grad():
            self.out.weight.zero_()
            self.out.bias.zero_()

    def forward(self, x):
        h = F.relu(self.proj(x))
        return self.out(h)


def passes(y, p):
    cutoff = []
    for col in range(LABELS):
        trials = [
            (f1(p[:, col] >= x, y[:, col] > 0.5)[0], float(x))
            for x in np.round(np.arange(0.12, 0.84, 0.02), 3)
        ]
        cutoff.append(max(trials)[1])
    return cutoff


def adapt(z, p, thresholds):
    k, original = decode(z[:, : MOTOR + 11])[:2]
    k[:, :N] = p[:, :N]
    decision = {"keys": thresholds[:N], "angles": [1.6, 0.9]}
    k, a = apply(k, original, decision)
    # Keep the original angular regression inside the category selected by the
    # calibrated marginal. Clamping bounds avoid huge turns on first contact.
    left, right = p[:, N], p[:, N + 1]
    ll, rr = left >= thresholds[N], right >= thresholds[N + 1]
    signed = np.select((ll & (~rr | (left >= right)), rr), (-1, 1), 0).astype("f")
    a[:, 1] = np.where(
        signed == 0,
        np.clip(a[:, 1], -0.74, 0.74),
        signed * np.maximum(0.75, signed * a[:, 1]),
    )
    return k, a


def predict(net, x, offset, mean, std):
    net.eval()
    with torch.inference_mode():
        xd = torch.from_numpy(x[:, : len(mean)])
        outputs = []
        for batch in torch.split(xd, 16000):
            vals = net((batch - mean) / std)
            logits = prior(batch) + vals[:, :LABELS]
            # Optional tiny onset head nudges a borderline current action
            # using only innovations already observed on screen.
            lift = vals[:, LABELS : 2 * LABELS]
            drop = vals[:, 2 * LABELS :]
            logits = logits + offset * (lift.sigmoid() - drop.sigmoid())
            outputs.append(logits.sigmoid().numpy())
    return np.concatenate(outputs)


def examine(net, data, begins, mean, std, offset, cut=None):
    x, y, c, *_ = data
    p = predict(net, x, offset, mean, std)
    if cut is None:
        cut = passes(c, p)
    k, a = adapt(x, p, cut)
    k[begins, :7] = 0
    a[begins] = 0
    return {"cut": cut, "offset": offset, **stats(y, k, a, begins)}


def logmetrics(name, row):
    print(
        name,
        row["epoch"],
        row["offset"],
        *[
            row[k]
            for k in (
                "movement",
                "w",
                "jump",
                "yaw",
                "double",
                "triple",
                "macro",
                "idle",
                "objective",
            )
        ],
        np.round(np.mean(row["rising"], axis=-1), 4),
        flush=True,
    )


def train(a):
    torch.manual_seed(a.seed)
    torch.set_num_threads(1)
    rng = np.random.default_rng(a.seed)
    (x, _, c, f, d, usable, mask), ids, _begins = prepare(a.cache, "train")
    dev, val, begins = prepare(a.cache, "dev")
    if set(ids).intersection(val):
        raise ValueError("overlap")
    dim = INPUTS * a.depth
    net = Cue(a.hidden, dim)
    tx = torch.from_numpy(x[:, :dim])
    std, mean = torch.std_mean(tx, dim=0)
    std.clamp_min_(0.06)
    opt = optimizer(a.optimizer, net.parameters(), a.lr)
    base = torch.cat([prior(chunk) for chunk in torch.split(tx, 32768)])
    features = (tx - mean) / std
    gold = torch.from_numpy(c)
    above = torch.from_numpy(f)
    changed = torch.from_numpy(d)
    valid = torch.from_numpy(mask).float()[:, None]
    transitions = torch.cat((gold * changed, (1 - gold) * changed), -1)
    importance = torch.tensor([1.2, 0.85, 0.85, 0.85, 1.25, 0.80, 0.80, 1.5, 1.5])
    weights = torch.tensor([11.0, 15.0, 12.0, 12.0, 12.0, 9.0, 9.0, 4.0, 4.0])
    rates = torch.cat((weights, weights))
    best = -np.inf
    out = a.out
    out.mkdir(exist_ok=True, parents=True)
    result = {
        "train": ids,
        "dev": val,
        "frames": len(x),
        "params": sum(v.numel() for v in net.parameters()),
        "base_sha256": identity(),
        "settings": {
            k: v
            for k, v in vars(a).items()
            if k not in ("cache", "out", "source", "parts", "weights", "test")
        },
        "history": [],
    }
    eligible = np.flatnonzero(usable)
    for epoch in range(a.epochs + 1):
        t = time.monotonic()
        values = []
        if epoch:
            net.train()
            lr = a.lr * (
                0.12
                + 0.88 * np.cos(0.5 * np.pi * (epoch - 1) / max(1, a.epochs - 1)) ** 2
            )
            for group in opt.param_groups:
                group["lr"] = lr
            for ii in chunks(rng.permutation(eligible), a.batch):
                index = torch.from_numpy(ii)
                z = net(features[index])
                v = base[index] + z[:, :LABELS]
                target = gold[index]
                soft = target + (above[index] - target) * (a.ahead * valid[index])
                bce = F.binary_cross_entropy_with_logits(v, soft, reduction="none")
                aux = F.binary_cross_entropy_with_logits(
                    z[:, LABELS:],
                    transitions[index],
                    pos_weight=rates,
                    reduction="none",
                )
                primary = bce * (1 + a.edge * changed[index] * weights) * importance
                loss = primary.mean() + a.aux * aux.mean()
                if a.couple:
                    p = v.sigmoid()
                    q = p[:, 0, None] * p[:, 4, None] * p[:, N:]
                    goal = target[:, 0, None] * target[:, 4, None] * target[:, N:]
                    loss = (
                        loss
                        + a.couple
                        * (
                            F.binary_cross_entropy(
                                q.clamp(1e-6, 1 - 1e-6), goal, reduction="none"
                            )
                            * (1 + goal * 2)
                        ).mean()
                    )
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
                opt.step()
                values.append(float(loss.detach()))
        for offset in [0.0, 1.5] if epoch and a.aux else [0.0]:
            m = examine(net, dev, begins, mean, std, offset)
            row = {
                "epoch": epoch,
                "elapsed": round(time.monotonic() - t, 4),
                "loss": round(float(np.mean(values)), 6) if values else None,
                **m,
            }
            result["history"].append(row)
            logmetrics(out.name, row)
            if row["objective"] > best:
                best = row["objective"]
                result["best"] = len(result["history"]) - 1
                np.savez(
                    out / "cue.npz",
                    cut=np.array(m["cut"], "f"),
                    offset=np.array(offset, "f"),
                    mean=mean.numpy(),
                    std=std.numpy(),
                    **{k: v.numpy() for k, v in net.state_dict().items()},
                )
        result["optimizer_bytes"] = state_bytes(opt)
        (out / "report.json").write_text(json.dumps(result, indent=2) + "\n")


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("data/cache/motion"))
    p.add_argument("--cache", type=Path, default=Path("data/cache/cues"))
    p.add_argument("--parts", nargs="+", choices=("train", "dev", "test"))
    p.add_argument("--out", type=Path)
    p.add_argument("--optimizer", choices=("shira", "adamw"), default="shira")
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--batch", type=int, default=2048)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--hidden", type=int, default=48)
    p.add_argument("--depth", type=int, choices=(1, 2, 3), default=3)
    p.add_argument("--ahead", type=float, default=0)
    p.add_argument("--couple", type=float, default=0)
    p.add_argument("--edge", type=float, default=0)
    p.add_argument("--aux", type=float, default=0)
    p.add_argument("--seed", type=int, default=72132)
    return p.parse_args()


if __name__ == "__main__":
    args = parse()
    if args.parts:
        cache(args.cache, args.source, args.parts)
    elif args.out:
        train(args)
    else:
        raise ValueError("request --parts to cache or --out to fit")
