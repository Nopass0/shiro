"""A causal gate on tiny, unaccompanied camera proposals.

The decision to remove a movement is constrained independently by its magnitude,
the signed running sum and the total amount already removed. Never emit a debt.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from bench import motion_drift as drift

HEADER = b"SHB1"
INPUT, HIDDEN, OUTPUT = 141, 20, 10
SHAPES = ((INPUT,), (INPUT,), (HIDDEN, INPUT), (HIDDEN,), (OUTPUT, HIDDEN), (OUTPUT,))
WEIGHTS = Path("models/motion/brush.bin")
DEV = Path("reports/motion-brush-dev.json")
PARITY = Path("reports/motion-brush-parity.json")
FREEZE = Path("reports/motion-brush-freeze.json")
HELD = Path("reports/motion-brush-held.json")
STEP, NET, TOTAL = 0.0125, 0.035, 0.125
CUT, REST = 0.045, 0.10
FIXED = 0.0015
METHODS = ("threshold", "fixed", "limit_only", "brush")


def encode(values):
    if tuple(a.shape for a in values) != SHAPES:
        raise ValueError("Brush shapes")
    raw = HEADER + b"".join(a.astype(">f4").tobytes() for a in values)
    decode(raw)
    return raw


def decode(raw):
    if raw[:4] != HEADER or len(raw) != 4 + 4 * sum(int(np.prod(s)) for s in SHAPES):
        raise ValueError("Brush weights or version")
    a = np.frombuffer(raw, ">f4", offset=4).astype("f")
    if not np.isfinite(a).all() or np.max(abs(a)) > 256:
        raise ValueError("Invalid parameter")
    values = []
    for shape in SHAPES:
        n = int(np.prod(shape))
        values.append(a[:n].reshape(shape))
        a = a[n:]
    if np.min(values[1]) <= 0 or np.max(values[1]) > 10.001:
        raise ValueError("Brush scale")
    return values


def opportunity(z, c):
    """Candidate universe for metrics and training. Runtime has a lower ceiling."""
    if c.shape != (*z.shape, 2) or not np.isfinite(c).all():
        raise ValueError("Unaligned camera")
    amount = abs(c).max(-1)
    return (
        (z["age"] == 0)
        & (drift.gap(z["age"]) > 0)
        & (z["fresh"] == 0)
        & (amount > 0)
        & (amount < 0.75)
    )


def features(z, c, where):
    f = drift.features(z)[0][where]
    extras = [
        np.log1p(512 * np.abs(c[where])),
        np.log1p(512 * np.abs(f[:, 36:38])),
        drift.fraction(z["age"])[where, None],
    ]
    extras.extend(np.log1p(np.abs(f[:, i : i + 6]) * 128) for i in (42, 58, 74))
    # Include both original and logarithmic amplitudes. The last 91 columns
    # are the unmodified camera recognizer inputs, available before any gate.
    return np.concatenate(
        [
            *extras,
            f[:, :7],
            f[:, 22:29],
            f[:, 36:40],
            f[:, 52:56],
            f[:, 68:72],
            f[:, 90:],
            f,
        ],
        axis=-1,
    ).astype("f")


def margin(x, values):
    mean, inv, w, b, u, g = values
    h = np.tanh(np.clip((x - mean) * inv, -6, 6) @ w.T + b)
    logits = h @ u.T + g
    p = 1 / (1 + np.exp(-np.clip(logits, -70, 70)))
    return p[:, 4] - REST * p[:, 2]


def bounded(c, allow):
    """No cancellation budget shared across trials, schedules or camera streams."""
    if (
        c.shape != (*allow.shape, 2)
        or allow.dtype != bool
        or allow.shape[-1] != drift.TICKS
        or not np.isfinite(c).all()
    ):
        raise ValueError("Expected eight-second aligned trials")
    v = c.astype("d")
    mag = abs(v).sum(-1)
    take = allow & (mag > 0) & (mag <= STEP)
    net = np.zeros((*allow.shape[:-1], 2), "d")
    travel = np.zeros(allow.shape[:-1], "d")
    for i in range(allow.shape[-1]):
        candidate = net + v[..., i, :]
        next_total = travel + mag[..., i]
        ok = take[..., i] & (abs(candidate).sum(-1) <= NET) & (next_total <= TOTAL)
        take[..., i] = ok
        net = np.where(ok[..., None], candidate, net)
        travel = np.where(ok, next_total, travel)
    return take


def decisions(z, c, values):
    mask = opportunity(z, c)
    mag = np.abs(c.astype("d")).sum(-1)
    cheap = mask & (mag <= STEP)
    allow = np.zeros_like(cheap)
    allow[cheap] = margin(features(z, c, cheap), values) < CUT
    return {
        "threshold": mask & (mag <= 0.12),
        "fixed": bounded(c, mask & (mag <= FIXED)),
        "limit_only": bounded(c, cheap),
        "brush": bounded(c, allow),
    }


def validate(z, c, take):
    if take.shape != z.shape or take.dtype != bool or (take & ~opportunity(z, c)).any():
        raise ValueError("Unauthorized action change")
    v = np.where(take[..., None], c, 0.0).astype("d")
    mag = np.abs(v).sum(-1)
    net = np.abs(v.cumsum(-2)).sum(-1)
    if (mag > STEP).any() or (net > NET).any() or (mag.cumsum(-1) > TOTAL).any():
        raise ValueError("Removal budget exceeded")
    return np.max(net, axis=-1), np.sum(mag, axis=-1)


def labels(y, c):
    """A movement is useful if it beats a zero command in angular L1 error."""
    target = y[..., -2:].astype("d")
    v = abs(target).max(-1)
    quiet = v == 0
    locomotion = (y[..., :7] != 0).any(-1)
    contact = (y[..., 7:9] != 0).any(-1)
    fine = (v > 0) & (v < 0.75)
    gain = abs(target).sum(-1) - abs(c - target).sum(-1)
    better = gain > 0
    right = ((np.sign(target) == np.sign(c)) & (c != 0)).any(-1)
    return np.stack(
        [
            quiet,
            quiet & ~locomotion,
            quiet & ~locomotion & ~contact,
            fine,
            better,
            fine & better,
            ~locomotion & better,
            fine & right,
            right,
            contact,
        ],
        -1,
    )


def stats(z, y, c, methods):
    """Return additive per-episode metrics, never raw annotations or images."""
    eligible = opportunity(z, c)
    states = labels(y, c)
    rest, full, fine, help_small = [states[..., i] for i in (1, 2, 3, 5)]
    raw = y[..., -2:].astype("d")
    g = abs(raw).sum(-1) - abs(c - raw).sum(-1)
    amount = abs(c.astype("d")).sum(-1)
    useful = eligible & help_small
    positive = np.where(useful, g, 0.0)
    small = eligible & fine
    base = {
        "ticks": z.size,
        "published": int((z["age"] == 0).sum()),
        "stopped": int((z["age"] < 0).any(-1).sum()),
        "rest": int(rest.sum()),
        "full_rest": int(full.sum()),
        "rest_tiny": int((eligible & rest).sum()),
        "full_rest_tiny": int((eligible & full).sum()),
        "rest_tiny_deg": float(amount[eligible & rest].sum()),
        "full_rest_tiny_deg": float(amount[eligible & full].sum()),
        "fine": int(fine.sum()),
        "eligible_fine": int(small.sum()),
        "helpful_fine": int(useful.sum()),
        "helpful_gain_deg": float(positive.sum()),
        "fine_l1": float(abs(c - raw)[fine].sum()),
        "l1": float(abs(c - raw).sum()),
        "eligible": int(eligible.sum()),
    }
    results = {}
    for name, m in methods.items():
        if (m & ~eligible).any():
            raise ValueError("Changed control outside tiny proposals")
        if name != "threshold":
            net, travel = validate(z, c, m)
        else:
            v = np.where(m[..., None], c, 0.0).astype("d")
            net, travel = abs(v.cumsum(-2)).sum(-1).max(-1), abs(v).sum((-2, -1))
        results[name] = {
            "suppressed": int(m.sum()),
            "rest": int((m & rest).sum()),
            "full_rest": int((m & full).sum()),
            "rest_deg": float(amount[m & rest].sum()),
            "full_rest_deg": float(amount[m & full].sum()),
            "fine": int((m & fine).sum()),
            "helpful_fine": int((m & useful).sum()),
            "helpful_gain_deg": float(positive[m].sum()),
            "fine_l1_change": float(g[m & fine].sum()),
            "l1_change": float(g[m].sum()),
            "max_omission": float(amount[m].max(initial=0)),
            "max_prefix": float(net.max()),
            "max_travel": float(travel.max()),
        }
    return {"base": base, "effects": results}
