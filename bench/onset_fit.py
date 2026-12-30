"""Learn a reversible early dip, using microphone and speaker frames in the Rust transport worker."""

from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn

from bench.anticipate import batch, infer, tune
from bench.onset_data import WIDTH, DEPTH, ROOT
from shira.optim import optimizer, state_bytes


def dataset(z, part, depth):
    b = batch(z, part)
    a = np.pad(b["x"], ((depth - 1, 0), (0, 0)))
    # Reset at the start of each group. No carry-over across recordings.
    x = np.stack(
        [
            np.where((b["tick"] >= i)[:, None], a[depth - 1 - i : len(a) - i], 0)
            for i in range(depth - 1, -1, -1)
        ],
        1,
    )
    b["x"] = x.reshape((len(x), -1))
    return b


def fit(b, dev, n, depth, seed, name, lr, steps=1700):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x = b["x"]
    y = b["target"]
    pos = np.flatnonzero(b["learn"] & y)
    neg = np.flatnonzero(b["learn"] & ~y)
    loud = neg[x[neg, -WIDTH + 1] > 5.3]
    noise = neg[b["kind"][b["ix"][neg]] == "ambient"]
    mu = x[b["learn"]].mean(0)
    sig = 1.0 / np.maximum(x[b["learn"]].std(0), 0.07)
    xt = torch.from_numpy((x - mu) * sig)
    yt = torch.from_numpy(y.astype("f"))
    net = nn.Sequential(nn.Linear(WIDTH * depth, n), nn.Tanh(), nn.Linear(n, 1))
    opt = optimizer(name, net.parameters(), lr)
    best = None
    for step in range(1, steps + 1):
        ids = np.r_[
            rng.choice(pos, 112),
            rng.choice(neg, 224),
            rng.choice(loud, 128),
            rng.choice(noise, 48),
        ]
        o = net(xt[ids]).view(-1)
        loss = nn.functional.binary_cross_entropy_with_logits(o, yt[ids])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step not in [250, 500, 900, 1300, steps]:
            continue
        w, bias, c, d = [v.detach().numpy().copy() for v in net.parameters()]
        a = (w * sig).T.copy()
        param = {"a": a, "b": bias - mu @ a, "c": c.flatten(), "d": d[0]}
        z = infer(param, dev["x"])
        # Remove only the confirmed frame. No VAD/echo flag is available to this network.
        scores = np.where(dev["tick"] != dev["first"][dev["ix"]], z, -np.inf)
        report = tune(scores, dev)
        if best is None or report["merit"] > best[0]["merit"]:
            report.update(
                hidden=n,
                depth=depth,
                seed=seed,
                optimizer=name,
                lr=lr,
                step=step,
                moments=state_bytes(opt),
                parameters=sum(p.numel() for p in net.parameters()),
                raw_examples=[len(pos), len(neg)],
            )
            best = report, param
    return best


def write(path, w, cut):
    params = np.concatenate([w["a"].ravel(), w["b"], w["c"], [w["d"], cut]]).astype(
        "<f4"
    )
    if not np.isfinite(params).all():
        raise ValueError("invalid gain model")
    path.write_bytes(params.tobytes())
    return hashlib.sha256(params.tobytes()).hexdigest()


def run(path, dest):
    torch.set_num_threads(1)
    begin = time.monotonic()
    z = dict(np.load(path, allow_pickle=False))
    depth = DEPTH
    b = dataset(z, 0, depth)
    dev = dataset(z, 1, depth)
    history = []
    best = None
    for i, (n, opt, lr) in enumerate(
        [
            (16, "shira", 0.005),
            (24, "adamw", 0.0035),
            (24, "shira", 0.0035),
            (48, "shira", 0.003),
            (48, "adamw", 0.003),
            (32, "shira", 0.007),
            (16, "adamw", 0.005),
        ]
    ):
        seed = 7653 + n
        q, p = fit(b, dev, n, depth, seed, opt, lr)
        q["seconds"] = round(time.monotonic() - begin, 3)
        print(
            i,
            n,
            opt,
            q["merit"],
            q["advanced"],
            q["nuisance"],
            q["early"],
            q["wasted"],
            q["seconds"],
            flush=True,
        )
        history.append(q)
        if best is None or q["merit"] > history[best]["merit"]:
            best = i
            sha = write(dest / "onset.bin", p, q["cut"])
            np.savez(dest / "model.npz", **p, cut=np.float32(q["cut"]))
        result = dict(
            history=history,
            best=best,
            sha256=sha,
            signals=z["digest"].item(),
            dev=history[best],
        )
        (dest / "train.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n"
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=ROOT / "input.npz")
    p.add_argument("--out", type=Path, default=ROOT)
    a = p.parse_args()
    run(a.input, a.out)
