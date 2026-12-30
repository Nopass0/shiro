"""Infer relative camera motion from a spatial consensus rather than one patch."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from bench import motion_periphery as eye
from scripts.motion_fresh import sha

F = 52.0
R = eye.GRID[:, 0] / F - np.float32([64 / F, 36 / F])
RX, RY = R.T
MID = np.arange(len(R)) == 17
# Last row is reserved for a held item or hotbar. The centre crosshair is excluded.
KEEP = (RY < 0.44) & ~MID
GROUPS = (
    KEEP,
    KEEP & (RX < 0),
    KEEP & (RX > 0),
    KEEP & (RY < 0),
    KEEP & (RY >= 0),
    KEEP & (np.abs(RX) > 0.6),
    KEEP & (np.abs(RX) < 0.5),
)
READER = Path(__file__).resolve()
BINARY = eye.ROOT.parent / "models/motion/periphery.bin"
SEED = 304518
BATCH = 320
HIDDEN = 28
STEPS = 1250
CLASSES = (
    "moving",
    "motion_key",
    "simultaneous",
    "fwd",
    "back",
    "left",
    "right",
    "jump",
    "sprint",
    "sneak",
)
TAGS = ("any", "idle", "key", "hold", "multi")
RANGES = ("small", "normal", "still", "all")
MAGIC = b"SHRPER01"


def norm(a):
    return np.hypot(*a.T)


def median(q, mask):
    # Preserve true zeros. Missing points do not vote for a stationary camera.
    v = np.where(mask[..., None], q, np.float32(1e6))
    order = np.sort(v, axis=1)
    n = np.sum(mask, axis=1)
    hi = n // 2
    lo = np.maximum(0, (n - 1) // 2)
    idx = np.arange(len(n))
    z = (order[idx, lo] + order[idx, hi]) * 0.5
    z[n == 0] = 0
    return z


def inverse(d):
    # Sherman–Morrison for the rotational Jacobian H = I + r r^T.
    coeff = np.sum(R * d, axis=2) / (1 + np.sum(R * R, axis=1))
    return d - R * coeff[..., None]


def lag(x):
    return np.concatenate((np.zeros_like(x[:1]), x[:-1]))


def areas(rows):
    valid = (rows[:, :, 4] > 0.5) & (rows[:, :, 2] < 1) & (rows[:, :, 3] < 20)
    d = rows[:, :, :2]
    q = inverse(d)
    chunks = []
    for region in GROUPS:
        sub = valid & region
        n = np.sum(sub, axis=1)
        strength = (n / max(1, int(region.sum()))).astype("f")
        m = median(q, sub)
        spread = median(np.abs(q - m[:, None, :]), sub)
        chunks.extend((strength[:, None], np.arcsinh(m), np.arcsinh(spread)))
    use = valid & KEEP
    n = use.sum(1)
    # Four is the minimum to return a direction. No label-dependent selection.
    center = median(q, use)
    scalar = np.sqrt(np.sum(q * q, axis=2))
    length = np.maximum(0.05, scalar)
    direction = q / length[..., None]
    mean = (direction * use[..., None]).sum(1) / np.maximum(1, n[:, None])
    radial = np.sum(R * direction, axis=2)
    length2 = np.maximum(0.05, norm(center))[:, None]
    more = [
        np.arcsinh(median(d, use)),
        center / length2,
        mean,
        (np.sum(use * radial, axis=1) / np.maximum(1, n))[:, None],
        (np.sum(use * (scalar < 0.10), axis=1) / np.maximum(1, n))[:, None],
        np.arcsinh(median(rows[:, :, 2:4], use)),
    ]
    # One previous observation only, new recording always starts from scratch.
    now = np.concatenate(chunks + more, axis=1).astype("f")
    history = lag(now)
    features = np.concatenate((now, history, now - history), axis=1)
    raw = median(d, use)
    return features, center, raw, n >= 4


def annotation(y):
    k = y[:-1, :7].astype(bool)
    angle = -y[:-1, ::-1][:, :2]
    size = norm(angle)
    label = np.column_stack(
        (
            size >= 0.15,
            k.any(1),
            k.sum(1) >= 2,
            k[:, 0],
            k[:, 1],
            k[:, 2],
            k[:, 3],
            k[:, 4],
            k[:, 5],
            k[:, 6],
        )
    )
    ids = np.arange(len(angle))
    groups = eye.glance.stream.masks(y, ids, 1)
    slots = (ids >= 6) & (ids < len(angle) - 6)
    unit = angle / np.maximum(size[:, None], 0.15)
    unit[size < 0.15] = 0
    return dict(target=angle, unit=unit, label=label, slots=slots, **groups)


def load(folder, keys):
    features = []
    meta = []
    sig = eye.signature()
    for key in keys:
        with np.load(eye.store(key, folder)) as z:
            if str(z["source"]) != sig:
                raise ValueError("Readout changed")
            row = json.loads(str(z["meta"]))
            if (
                row["group"] != key[0]
                or row["shard"] != key[1]
                or row["offset"] != (key[2] if len(key) > 2 else 0)
            ):
                raise ValueError("Wrong source")
            y = z["y"]
            if len(y) != row["count"]:
                raise ValueError("Length mismatch")
            meta.append(row)
            x, point, raw, good = areas(z["features"].astype("f"))
            old = z["center"]
            prior = np.column_stack([old["x"], old["y"]])
            features.append(
                dict(
                    x=x,
                    point=point,
                    raw=raw,
                    good=good,
                    prior=prior,
                    seen=old["state"] == 1,
                    **annotation(y),
                )
            )
    return {
        field: np.concatenate([z[field] for z in features]) for field in features[0]
    }, meta


def score(data, turn, output):
    truth = data["target"]
    mag = norm(truth)
    agree = np.sum(truth * turn, axis=1) > 0
    buckets = (
        (mag >= 0.15) & (mag < 2),
        (mag >= 2) & (mag < 12),
        mag == 0,
        np.ones(len(mag), bool),
    )
    counts = {}
    unit = turn / np.maximum(norm(turn)[:, None], 1e-5)
    err = norm(0.18 * unit - truth) - mag
    for tag in TAGS:
        group = data["slots"] & data[tag]
        stats = {}
        for key, mask in zip(RANGES, buckets, strict=True):
            ids = group & mask
            sel = ids & output
            stats[key] = {
                "n": int(ids.sum()),
                "said": int(sel.sum()),
                "aligned": int((agree & sel).sum()),
                "improved": int((sel & (err < 0)).sum()),
                "gain_deg_sum": round(float(-err[sel].sum()), 6),
            }
        counts[tag] = stats
    return counts


def summaries(table):
    return {
        key: [
            *(f"{k['aligned']}/{k['said']}" for k in [z["small"], z["normal"]]),
            z["still"]["said"],
            round(z["all"]["gain_deg_sum"], 1),
        ]
        for key, z in table.items()
    }


def basic(data):
    a = data["prior"]
    return {
        "old": score(data, a, data["seen"] & (norm(a) >= 0.1)),
        "vote": score(data, data["raw"], data["good"] & (norm(data["raw"]) >= 0.1)),
        "project": score(
            data, data["point"], data["good"] & (norm(data["point"]) >= 0.1)
        ),
    }


def fit(data, steps=STEPS, hidden=HIDDEN):
    import torch
    from torch import nn

    from shira.optim import ShiraStep, state_bytes

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    train = data["good"] & data["slots"]
    x = data["x"][train]
    t = data["unit"][train]
    y = data["label"][train].astype(np.float32)
    mean = x.mean(0)
    inv = 1 / np.maximum(0.025, x.std(0))
    scale = torch.from_numpy(np.clip((x - mean) * inv, -5, 5))
    u = torch.from_numpy(t)
    labels = torch.from_numpy(y)
    n = nn.Sequential(
        nn.Linear(x.shape[1], hidden), nn.Tanh(), nn.Linear(hidden, 2 + len(CLASSES))
    )
    optimizer = ShiraStep(n.parameters(), lr=0.005, weight_decay=0.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=0.0004)
    trace = []
    for i in range(steps):
        ids = torch.randint(len(x), (BATCH,))
        optimizer.zero_grad(set_to_none=True)
        z = n(scale[ids])
        cost = ((u[ids] - z[:, :2]) ** 2).sum(1)
        weight = 0.3 + labels[ids, 0]
        aux = nn.functional.binary_cross_entropy_with_logits(z[:, 2:], labels[ids])
        loss = (cost * weight).mean() + 0.65 * aux
        loss.backward()
        optimizer.step()
        sched.step()
        if i in (0, 99, 499, steps - 1):
            trace.append([i + 1, round(float(loss.detach()), 6)])
    params = [mean, inv, *[p.detach().numpy() for p in n.parameters()]]
    buff = MAGIC + b"".join(v.astype(">f4").tobytes() for v in params)
    return buff, {
        "optimizer": "ShiraStep",
        "seed": SEED,
        "steps": steps,
        "batch": BATCH,
        "trace": trace,
        "rows": len(x),
        "valid_frames": int(data["slots"].sum()),
        "parameters": sum(p.numel() for p in n.parameters()),
        "features": x.shape[1],
        "state_bytes": state_bytes(optimizer),
        "bytes": len(buff),
        "sha256": sha(buff),
    }


def apply(weights, x, hidden=HIDDEN):
    if not weights.startswith(MAGIC):
        raise ValueError("Optical model")
    w = np.frombuffer(weights[len(MAGIC) :], dtype=">f4").astype("f")
    n = x.shape[1]
    labels = 2 + len(CLASSES)
    dims = [(n,), (n,), (hidden, n), (hidden,), (labels, hidden), (labels,)]
    params = []
    offset = 0
    for shape in dims:
        size = int(np.prod(shape))
        params.append(w[offset : offset + size].reshape(shape))
        offset += size
    if offset != len(w) or not np.isfinite(w).all():
        raise ValueError("Invalid model data")
    mean, inv, A, b, B, c = params
    z = np.tanh(np.clip((x - mean) * inv, -5, 5) @ A.T + b) @ B.T + c
    return z[:, :2], 1 / (1 + np.exp(-z[:, 2:]))
