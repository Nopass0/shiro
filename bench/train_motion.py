"""Fit causal behaviour cloning on real aligned VPT development recordings."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from shira.motion import (
    BINS,
    KEYS,
    MOTOR,
    ROLL,
    decode,
    mirror,
    quantize,
    targets,
    torch_model,
)
from shira.optim import optimizer, state_bytes


def episodes(source, part, max_per_group=0, *, native=False):
    seen = Counter()
    for p in sorted(source.glob("c??-?????.npz")):
        with np.load(p, allow_pickle=False) as v:
            info = json.loads(v["meta"].tobytes())
            g = info["group"]
            if info["part"] != part or max_per_group and seen[g] >= max_per_group:
                continue
            seen[g] += 1
            x = v["x"]
            if not native or x.dtype != np.float16:
                x = x.astype(np.float32, copy=False)
            yield info, x, v["y"].astype(np.float32, copy=False)


def batch_data(source, part, limit):
    xs, ys, starts, ids = [], [], [], []
    rows = 0
    # Keep the original cache precision. Only the active minibatch needs
    # promotion to FP32 for the CPU GRU, with no new rounding at any step.
    for info, x, y in episodes(source, part, limit, native=True):
        if len(x) < ROLL:
            continue
        starts.extend(range(rows, rows + len(x) - ROLL + 1, ROLL))
        xs.append(x)
        ys.append(y)
        ids.append(info["episode"])
        rows += len(x)
    if not starts:
        raise ValueError("missing episodes")
    cumulative = np.concatenate([targets(y) for y in ys])
    return np.concatenate(xs), np.concatenate(ys), cumulative, np.asarray(starts), ids


def chunks(lst, batch):
    for i in range(0, len(lst), batch):
        yield lst[i : i + batch]


def fit_step(net, opt, inputs, plan_weight, augment, coupled=0.0, transition=None):
    x, y, aux = inputs
    if augment:
        x, y = mirror(x, y)
        aux = aux.copy()
        aux[:, :, [2, 3]] = aux[:, :, [3, 2]]
        aux[:, :, -2] *= -1
    q = torch.from_numpy(quantize(y[:, :, -2:]))
    rows = torch.from_numpy(y[:, :, :9])
    aux = torch.from_numpy(aux)
    pred, _ = net(torch.from_numpy(x).float())
    logits = pred[:, :, 9:MOTOR].reshape(-1, BINS)
    keys = F.binary_cross_entropy_with_logits(pred[:, :, :9], rows, reduction="none")
    keys = (keys * (1 + rows * 1.2)).mean(-1)
    gaze = (
        F.cross_entropy(logits, q.reshape(-1), reduction="none")
        .reshape(len(x), -1, 2)
        .mean(-1)
    )
    future = F.binary_cross_entropy_with_logits(
        pred[:, :, MOTOR : MOTOR + 9], aux[:, :, :9], reduction="none"
    ).mean(-1)
    future = future + (torch.tanh(pred[:, :, -2:]) - aux[:, :, 9:11]).square().mean(-1)
    score = 2.0 * keys + gaze * 0.55 + plan_weight * future * aux[:, :, -1]
    if coupled:
        # Teach a simultaneous press and signed turn without a new runtime
        # classifier. The marginal heads alone can give a high combined
        # score on a frame where only one button should be held.
        p = torch.sigmoid(pred[:, :, :9])
        gaze_probs = F.softmax(pred[:, :, 9 + BINS : MOTOR], -1)
        side = torch.stack(
            (
                gaze_probs[:, :, : BINS // 2 - 2].sum(-1),
                gaze_probs[:, :, BINS // 2 + 3 :].sum(-1),
            ),
            -1,
        )
        signed = torch.stack(
            (q[:, :, 1] < BINS // 2 - 2, q[:, :, 1] >= BINS // 2 + 3), -1
        ).float()
        move = p[:, :, :1]
        gold = rows[:, :, :1]
        for index, balance in [(None, 2.0), (4, 4.0)]:
            if index is not None:
                move = move * p[:, :, index : index + 1]
                gold = gold * rows[:, :, index : index + 1]
            outcome = signed * gold
            comp = F.binary_cross_entropy(
                (side * move).clamp(1e-6, 1 - 1e-6), outcome, reduction="none"
            )
            score = score + coupled * (comp * (1 + outcome * balance)).sum(-1)
    loss = score[:, 6:].mean() + 0.08 * score[:, :6].mean()
    if transition is not None:
        loss = loss + transition(pred[:, 5:], torch.from_numpy(y[:, 5:]))
    if not torch.isfinite(loss):
        raise ValueError("unstable loss")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
    opt.step()
    return float(loss.detach())


def f1(pred, true):
    n = int(np.sum(true))
    m = int(np.sum(pred))
    tp = int(np.sum(pred & true))
    return [round(2 * tp / max(1, n + m), 5), tp, m, n]


def metric(y, key, mouse, threshold=0.45):
    pred = key > threshold
    actual = y[:, :9] > 0.5
    truth = y[:, 9:]
    cat = lambda x: (np.sign(x) * (np.abs(x) >= 0.75)).astype(np.int8)
    label = cat(truth)
    guess = cat(mouse)

    def joint(need=()):
        count = np.ones(len(y), bool)
        emit = np.ones(len(y), bool)
        for i in need:
            count &= actual[:, i]
            emit &= pred[:, i]
        return f1(
            np.concatenate([(guess[:, 1] == s) & emit for s in [-1, 1]]),
            np.concatenate([(label[:, 1] == s) & count for s in [-1, 1]]),
        )

    detail = {k: f1(pred[:, i], actual[:, i]) for i, k in enumerate(KEYS)}
    summary = {
        "frames": len(y),
        "keys": detail,
        "move": round(float(np.mean([d[0] for d in list(detail.values())[:7]])), 5),
        "yaw": joint(),
        "forward_turn": joint((0,)),
        "forward_jump_turn": joint((0, 4)),
        "look_mae": np.mean(abs(truth - mouse), axis=0, dtype=np.float64)
        .round(5)
        .tolist(),
        "large_sign": [
            round(
                float(
                    (np.sign(mouse[:, i]) == np.sign(truth[:, i]))[
                        np.abs(truth[:, i]) >= 3
                    ].mean()
                ),
                5,
            )
            if np.any(np.abs(truth[:, i]) >= 3)
            else None
            for i in range(2)
        ],
    }
    summary["score"] = round(
        0.42 * summary["move"]
        + 0.22 * summary["yaw"][0]
        + 0.23 * summary["forward_turn"][0]
        + 0.13 * summary["forward_jump_turn"][0],
        6,
    )
    return summary


def evaluate(net, dev):
    x, y, _aux, starts, _ids = dev
    results = []
    net.eval()
    with torch.inference_mode():
        for start in chunks(starts, 96):
            indices = start[:, None] + np.arange(ROLL)
            pred, _ = net(torch.from_numpy(x[indices]).float())
            results.append(pred.numpy())
    net.train()
    z = np.concatenate(results)[:, 6:].reshape(-1, MOTOR + 11)
    yy = y[(starts[:, None] + np.arange(6, ROLL)).reshape(-1)]
    key, mouse, _look, _plan, _d = decode(z)
    return metric(yy, key, mouse)


def main(a):
    out = a.out
    out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    fit = batch_data(a.source, "train", a.limit)
    dev = batch_data(a.source, "dev", a.dev)
    x, y, t, starts, training = fit
    if set(training).intersection(dev[-1]):
        raise ValueError("episode appears in training and validation")
    if a.still:
        if not a.single:
            raise ValueError("single-frame baseline needs --single")
        for mat in (x, dev[0]):
            for i in range(24):
                mat[:, 10 * i + 5 : 10 * i + 10] = 0
            mat[:, -4:] = 0

    model = torch_model(a.hidden, a.embed, not a.single, not a.no_plan)
    opt = optimizer(a.optimizer, model.parameters(), a.lr)
    best = -np.inf
    report = {
        "optimizer": a.optimizer,
        "params": sum(v.numel() for v in model.parameters()),
        "lr": a.lr,
        "seed": a.seed,
        "config": model.config,
        "batch": a.batch,
        "aug": not a.no_aug,
        "coupled": a.coupled,
        "jitter": a.jitter,
        "anneal": a.anneal,
        "horizon_weight": a.forecast,
        "still": a.still,
        "threads": a.threads,
        "train": training,
        "dev": dev[-1],
        "frames": len(x),
        "feature_bytes": x.nbytes,
        "feature_dtype": str(x.dtype),
        "scores": [],
    }
    print(
        "data",
        len(training),
        len(dev[-1]),
        len(x),
        len(dev[0]),
        report["params"],
        flush=True,
    )
    for epoch in range(a.epochs + 1):
        begin = time.perf_counter()
        loss = []
        if epoch:
            if a.anneal:
                phase = (epoch - 1) / max(1, a.epochs - 1)
                for group in opt.param_groups:
                    group["lr"] = a.lr * (
                        0.16 + 0.84 * np.cos(phase * np.pi * 0.5) ** 2
                    )
            ordered = starts
            if a.jitter:
                # The last complete block of each video has no guaranteed
                # right margin. Keep those blocks fixed, even for exact multiples.
                safe = np.r_[np.diff(starts) == ROLL, False]
                # A file ending exactly on a block boundary also needs protection.
                ordered = starts.copy()
                for ii in range(len(starts) - 1):
                    if safe[ii] and t[starts[ii] + ROLL - 1, -1] > 0:
                        ordered[ii] += rng.integers(0, min(ROLL, 11))
            for group in chunks(rng.permutation(ordered), a.batch):
                idx = group[:, None] + np.arange(ROLL)
                loss.append(
                    fit_step(
                        model,
                        opt,
                        (x[idx], y[idx], t[idx]),
                        0.0 if a.no_plan else a.forecast,
                        not a.no_aug and rng.random() < 0.5,
                        a.coupled,
                    )
                )
        metrics = evaluate(model, dev)
        entry = {
            "epoch": epoch,
            "sec": round(time.perf_counter() - begin, 3),
            "loss": round(float(np.mean(loss)), 6) if loss else None,
            **metrics,
        }
        report["scores"].append(entry)
        if metrics["score"] > best:
            best = metrics["score"]
            report["best"] = epoch
            report["training_state_bytes"] = state_bytes(opt)
            np.savez(
                out / "motion.npz",
                config=np.asarray(model.config, dtype=np.int32),
                **{k: v.detach().numpy() for k, v in model.state_dict().items()},
            )
        (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            epoch,
            entry["sec"],
            entry["loss"],
            metrics["score"],
            metrics["move"],
            metrics["yaw"][0],
            metrics["forward_turn"][0],
            metrics["forward_jump_turn"][0],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=Path("data/cache/motion"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--optimizer", choices=("shira", "adamw", "adafactor", "sgd"), default="shira"
    )
    p.add_argument("--lr", type=float, default=0.004)
    p.add_argument("--hidden", type=int, default=80)
    p.add_argument("--embed", type=int, default=72)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--dev", type=int, default=0)
    p.add_argument("--seed", type=int, default=2881)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--single", action="store_true")
    p.add_argument("--still", action="store_true")
    p.add_argument("--no-plan", action="store_true")
    p.add_argument("--no-aug", action="store_true")
    p.add_argument("--jitter", action="store_true")
    p.add_argument("--anneal", action="store_true")
    p.add_argument("--coupled", type=float, default=0.0)
    p.add_argument("--forecast", type=float, default=1.1)
    main(p.parse_args())
