"""Causal correction at refresh rates below 20 Hz, trained on VPT RGB replay.

Inputs summarize only the latest observed proposals and the recent refresh history.
Denser predictions may supervise these features during fitting only. Labels are
never used to decide whether a particular test-frame correction may execute.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from bench.motion_pulse_cache import DTYPE, TICKS, known, load, sha
from shira.optim import ShiraStep, state_bytes

HIDDEN = 32
IN = 131
OUT = 12
SEED = 213400
STEPS = 1350
TRAINING = [0.0, 0.15, 0.35, 0.70]
WEIGHTS = Path("models/motion/pulse.bin")
REPORT = Path("reports/motion-pulse-dev.json")
BASE = ("10", "5", "mixed")
HEADER = b"SHP1"


def sign(yaw):
    return np.sign(yaw) * (np.abs(yaw) >= 0.75)


def bits(m):
    return ((m[..., None] >> np.arange(7)) & 1).astype("f")


def implementation(z):
    """Return inputs and update domain without ever looking at a human label."""
    age = z["age"]
    k = bits(z["fresh"])
    side = sign(z["camera"][..., 1].astype("f"))
    src = np.concatenate([z["raw"].astype("f"), k, side[..., None]], -1)
    previous = np.zeros_like(src)
    smooth = np.zeros_like(src)
    gap = np.zeros_like(side)
    delay = np.ones_like(gap)
    fraction = np.ones_like(gap)
    for t in range(1, TICKS):
        valid = age[..., t - 1, None] == 0
        previous[..., t, :] = np.where(
            valid, src[..., t - 1, :], previous[..., t - 1, :]
        )
        smooth[..., t, :] = np.where(
            valid,
            0.25 * src[..., t - 1, :] + 0.75 * smooth[..., t - 1, :],
            smooth[..., t - 1, :],
        )
        gap[..., t] = delay[..., t - 1]
        delay[..., t] = np.where(age[..., t] == 0, 1, delay[..., t - 1] + 1)
        fraction[..., t] = (age[..., max(0, t - 7) : t + 1] == 0).mean(-1)
    features = np.concatenate(
        [src, previous, smooth, gap[..., None], fraction[..., None]], -1
    )
    # Use exactly the four event flags of the established benchmark. Only an
    # already moving proposal can be modified, never a stale or a neutral one.
    moving = (k[..., 0] + k[..., 4] + np.abs(side)) > 0
    mask = (age == 0) & (gap > 0) & (fraction < 0.875) & moving
    return features, mask, k, side


def target(keys, turn, side):
    w = keys[..., 0]
    j = keys[..., 4]
    correct = turn == side
    return np.concatenate(
        [
            np.broadcast_to(keys[..., :7], (*side.shape, 7)),
            np.stack(
                [
                    correct,
                    w * correct,
                    w * j * correct,
                    np.broadcast_to(w * j, side.shape),
                    np.broadcast_to((turn != 0) | (w != 0) | (j != 0), side.shape),
                ],
                -1,
            ),
        ],
        -1,
    ).astype("f")


def series(root, part):
    episodes = known(part)
    samples = [load(root, row) for row in episodes]
    data = np.concatenate([r[0] for r in samples], dtype=DTYPE)
    y = np.concatenate([r[1] for r in samples])
    ids = np.repeat([r["episode"] for r in episodes], [len(r[1]) for r in samples])
    return data, y, ids


def corpus(root):
    z, y, ids = series(root, "train")
    # The extra supervision from the same replay at full frequency is never
    # mixed into inputs. It is aligned at the same timestamp, with no look-ahead.
    x, select, _, side = implementation(z[:, 1:4])
    human = target(y[:, None], sign(y[:, None, :, -1]), side)
    dense = target(
        bits(z["fresh"][:, :1]), sign(z["camera"][:, :1, :, 1].astype("f")), side
    )
    train = x[select]
    gt = human[select]
    teacher = dense[select]
    stats = {
        "episodes": len(set(ids)),
        "windows": len(ids),
        "frames": len(ids) * TICKS,
        "samples": len(train),
        "joint_targets": int((gt[:, 9] * (side[select] != 0)).sum()),
        "digest": sha(train.tobytes() + gt.tobytes() + teacher.tobytes()),
    }
    return train, gt, teacher, stats


def learn(corpus, weight):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    x, y, teacher, meta = corpus
    if x.shape != (len(y), IN) or teacher.shape != y.shape or y.shape[1] != OUT:
        raise ValueError("training dimensions")
    mean = x.mean(0)
    inv = 1 / np.maximum(0.1, x.std(0))
    train = torch.from_numpy(np.clip((x - mean) * inv, -6, 6))
    goal = torch.from_numpy(y + (teacher - y) * weight)
    net = nn.Sequential(nn.Linear(IN, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, OUT))
    opt = ShiraStep(net.parameters(), lr=0.005, weight_decay=0.002)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=0.0005)
    start = []
    for step in range(STEPS):
        index = torch.randint(len(x), (768,))
        opt.zero_grad()
        loss = nn.functional.binary_cross_entropy_with_logits(
            net(train[index]), goal[index]
        )
        if step in (0, 80, 160, 320, STEPS - 1):
            start.append([step, round(float(loss.detach()), 7)])
        loss.backward()
        opt.step()
        lr.step()
    params = [p.detach().numpy().copy() for p in net.parameters()]
    values = [mean, inv, *params]
    if any(not np.isfinite(a).all() or np.max(np.abs(a)) > 256 for a in values):
        raise ValueError("unexpected weight range")
    record = {
        **meta,
        "teacher_mix": weight,
        "seed": SEED,
        "updates": STEPS,
        "weights": sum(a.size for a in params),
        "optimizer_state_bytes": state_bytes(opt),
        "loss_at_step": start,
    }
    return values, record


def encode(values, cutoffs):
    if len(cutoffs) != 8:
        raise ValueError("invalid policy")
    return HEADER + b"".join(
        np.asarray(a, dtype=">f4").tobytes() for a in [*values, cutoffs]
    )


def decode(raw):
    if raw[:4] != HEADER:
        raise ValueError("unknown weights")
    z = np.frombuffer(raw[4:], dtype=">f4").astype("f")
    values = []
    at = 0
    for s in [(IN,), (IN,), (HIDDEN, IN), (HIDDEN,), (OUT, HIDDEN), (OUT,), (8,)]:
        end = at + int(np.prod(s))
        values.append(z[at:end].reshape(s))
        at = end
    if not np.isfinite(z).all() or at != len(z):
        raise ValueError("invalid weights")
    return values[:-1], values[-1]


def predict(z, values):
    x, select, k, side = implementation(z)
    a, b, w1, b1, w2, b2 = values
    h = np.tanh(np.clip((x[select] - a) * b, -6, 6) @ w1.T + b1)
    prob = np.zeros((*select.shape, OUT), dtype="f")
    prob[select] = 1 / (1 + np.exp(-(h @ w2.T + b2)))
    return select, k, side, prob


def performance(keys, turn, y, truth):
    """Three metrics and idle false positives, on all ticks including repeats."""

    def f(pred, gold):
        return 2 * (pred * gold).sum(0) / np.maximum(1, (pred + gold).sum(0))

    a = f(keys, y[:, :7])
    values = [a.mean(), a[0], a[4]]
    for pred, actual in [
        (1, 1),
        (keys[:, 0], y[:, 0]),
        (keys[:, 0] * keys[:, 4], y[:, 0] * y[:, 4]),
    ]:
        p = pred * (turn != 0)
        q = actual * (truth != 0)
        values.append((p * q * (turn == truth)).sum() * 2 / max(1, p.sum() + q.sum()))
    extra = ((keys[:, 0] + keys[:, 4] + np.abs(turn)) > 0) & (
        y[:, 0] + y[:, 4] + np.abs(truth) == 0
    )
    idle = y[:, 0] + y[:, 4] + np.abs(truth) == 0
    return np.array(
        [*values, extra.sum(), (idle * keys[:, 0]).sum(), (idle * keys[:, 4]).sum()]
    )


def flatten(z, values):
    return tuple(
        v.reshape(-1, 3, *v.shape[3:])
        for v in (np.swapaxes(a, 1, 2) for a in predict(z[:, 1:4], values))
    )


def score(k, turn, p, index, costs):
    """Estimate expected gains for W or jump, relative to leaving that key up."""
    c, aligned, still, change = np.asarray(costs, dtype="f")
    # W and W+jump with the correct yaw. Changes are penalized symmetrically.
    return (
        p[..., index]
        - c
        + np.float32(0.65) * (p[..., 8 + int(index == 4)] - aligned) * (turn != 0)
        - still * (1 - p[..., 11])
        + change * (k[..., index] - 0.5)
    )


def decisions(data, cutoffs):
    valid, k, turn, p = data
    walk = k[..., 0] > 0
    jump = k[..., 4] > 0
    turning = turn != 0
    forward = score(k, turn, p, 0, cutoffs[:4]) >= 0
    leap = score(k, turn, p, 4, cutoffs[4:]) >= 0
    # A new key needs an existing turn. Never turn or leave rest independently.
    fw = (walk & (jump | forward)) | (~walk & turning & (k[..., 1] == 0) & forward)
    jp = leap & (jump | (turning & fw))
    result = k.copy()
    result[..., 0] = np.where(valid, fw, walk)
    result[..., 4] = np.where(valid, jp, jump)
    result[..., 5] *= result[..., 0]
    return result, turn


def validate(data, y):
    """Select cutoffs using integer sufficient statistics per frame rate."""
    from itertools import product

    valid, k, side, p = data
    frames, rate = np.nonzero(valid)
    gold = sign(y[:, -1])[:, None]
    w = y[:, 0, None] > 0
    j = y[:, 4, None] > 0
    idle = ~(w | j | (gold != 0))
    counts = []
    # W, jump, W+turn, W+jump+turn. Retain all stale ticks in denominators.
    for a, b in zip(
        (
            k[..., 0],
            k[..., 4],
            k[..., 0] * (side != 0),
            k[..., 0] * k[..., 4] * (side != 0),
        ),
        (w, j, w & (gold != 0), w & j & (gold != 0)),
        strict=True,
    ):
        hit = b & ((side == gold) if len(counts) >= 2 else True)
        counts.append((a.sum(0) + b.sum(), (a * hit).sum(0)))
    total, matched = np.transpose(counts, (1, 0, 2))
    base = 2 * matched / np.maximum(1, total)
    negatives = np.stack([(k[..., n] * idle).sum(0) for n in (0, 4)])
    k, side, p = k[frames, rate], side[frames, rate], p[frames, rate]
    walk, jump = k[:, 0] > 0, k[:, 4] > 0
    turns = side != 0
    can_walk = turns & (k[:, 1] == 0)
    labels = [a[frames, 0] for a in (w, j)]
    hits = turns & (side == gold[frames, 0]) & labels[0]
    labels.extend((hits, hits & labels[1]))
    rest = idle[frames, 0]

    def frequency(d):
        return np.bincount(rate, d, minlength=3)

    def difference(field, change):
        den = np.maximum(1, total[field] + frequency(change))
        num = matched[field] + frequency(change * labels[field])
        return 2 * num / den - base[field]

    def safe(key, change):
        d = frequency(change * rest)
        return (
            np.all(d <= -0.02 * negatives[key])
            and d.sum() <= -0.1 * negatives[key].sum()
        )

    def criterion(a):
        return float(a.mean() + 0.5 * a.min())

    def grid(key):
        vals = (
            (0.12, 0.18, 0.24, 0.3, 0.36, 0.42, 0.5)
            if key == 0
            else (0.02, 0.04, 0.06, 0.08, 0.1, 0.14, 0.18, 0.24)
        )
        return product(
            vals,
            (0.07, 0.12, 0.18, 0.25),
            (0.0, 0.2, 0.4, 0.8, 1.6, 3.2),
            (0, 0.05, 0.1, 0.2, 0.4),
        )

    # The walk gate is independent of the jump gate. Cache each candidate's
    # logits and seek a robust compromise for jump across the top walk gates.
    forwards = []
    for params in grid(0):
        enable = score(k, side, p, 0, params) >= 0
        fw = (walk & (jump | enable)) | (~walk & can_walk & enable)
        delta = fw.astype("b") - walk
        if not safe(0, delta):
            continue
        gain = 1.5 * difference(0, delta) + difference(2, delta * turns)
        forwards.append((criterion(gain), params, gain, fw))
    forwards.sort(key=lambda x: x[0], reverse=True)
    pairs = []
    for params in grid(4):
        enable = score(k, side, p, 4, params) >= 0
        for _, first, gain, fw in forwards[:8]:
            jp = enable & (jump | (turns & fw))
            delta = jp.astype("b") - jump
            if not safe(1, delta):
                continue
            joint = (jp & fw).astype("b") - (jump & walk)
            row = gain + 1.3 * difference(1, delta) + difference(3, joint * turns)
            pairs.append((criterion(row), first + params))
    if not pairs:
        raise ValueError("no setting reduced idle W and jump errors at every rate")
    best = max(pairs, key=lambda item: item[0])
    before = (data[1], data[2])
    after = decisions(data, best[1])

    def metrics(a, b):
        return [
            performance(a[:, i], b[:, i], y, gold[:, 0]).round(6).tolist()
            for i in range(3)
        ]

    return {
        "valid_settings": len(pairs),
        "cutoffs": list(best[1]),
        "criterion": best[0],
        "base": metrics(*before),
        "best": metrics(*after),
    }


def choose(z, y, models):
    attempts = []
    for values, training in models:
        data = flatten(z, values)
        result = validate(data, y.reshape(-1, 11))
        attempts.append({"train": training, **result})
        print(
            "mix",
            training["teacher_mix"],
            "criterion",
            result["criterion"],
            result["cutoffs"],
            flush=True,
        )
    # Among candidates that increased F1 separately on the seven-key mean,
    # walk-and-turn and walk-jump-turn at all three validation rates, prefer
    # the robust objective. Never adjust thresholds from held measurements.
    eligible = []
    for i, row in enumerate(attempts):
        gain = np.asarray(row["best"]) - np.asarray(row["base"])
        row["eligible"] = bool((gain[:, [0, 4, 5]] > 0).all())
        if row["eligible"]:
            eligible.append(i)
    if not eligible:
        raise ValueError("no model cleared all three development rates")
    winner = max(eligible, key=lambda i: attempts[i]["criterion"])
    return encode(models[winner][0], attempts[winner]["cutoffs"]), attempts, winner


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("weights", type=Path)
    ap.add_argument("report", type=Path)
    args = ap.parse_args()
    train = corpus(args.root)
    z, y, ids = series(args.root, "dev")
    models = []
    for weight in TRAINING:
        values, summary = learn(train, weight)
        print(summary, flush=True)
        models.append((values, summary))
    blob, attempts, selected = choose(z, y, models)
    if encode(*decode(blob)) != blob:
        raise AssertionError("weight serialization")
    record = {
        "dev_episodes": len(set(ids)),
        "dev_windows": len(z),
        "dev_frames": len(z) * TICKS,
        "rates": BASE,
        "columns": [
            "keys_f1",
            "forward",
            "jump",
            "yaw",
            "double",
            "triple",
            "idle_errors",
            "idle_forward",
            "idle_jump",
        ],
        "cutoffs": [
            f"{key}_{kind}"
            for key in ("forward", "jump")
            for kind in ("key", "joint", "idle", "change")
        ],
        "candidates": attempts,
        "selected": selected,
        "sha256": sha(blob),
        "bytes": len(blob),
    }
    with args.weights.open("xb") as out:
        out.write(blob)
    with args.report.open("x", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
