"""Post-hoc loss accounting for sparse image updates on six rehearsal VPT videos.

This is deliberately not an inference API. Offset diagnostics may compare an
output at t with annotations at t+d, within the same eight-second replay only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from bench import motion_drift as model
from bench import motion_pulse_cache as cache
from bench.motion_impulse_fit import guard
from bench.personal_timing_report import dump

NAMES = ("forward", "back", "left", "right", "jump", "sprint", "sneak", "pitch", "yaw")
OFFSETS = tuple(range(-4, 5))


def read(root, part="dev"):
    windows = [cache.load(root, row) for row in cache.known(part)]
    # np.concatenate may silently replace the network byte order with native.
    z, y = (np.concatenate(items, dtype=items[0].dtype) for items in zip(*windows))
    return z, y, np.repeat(np.arange(len(windows)), [len(a) for a, _ in windows])


def predict(z):
    """Trial guard with support, as in the original Drift evaluation."""
    raw = z["fresh"]
    k = (raw & 111) | (guard(raw & 16, True).astype("u1") << 4)
    weights = model.decode(model.WEIGHTS.read_bytes())
    c = np.empty((*k.shape, 2), dtype="f")
    for start in range(0, len(z), 32):
        chunk = slice(start, start + 32)
        c[chunk] = model.correct(z[chunk], weights)
    model.validate(z["camera"], c)
    if (k[z["age"] != 0] != 0).any() or c[z["age"] != 0].any():
        raise ValueError("Output on stale, cancelled or stopped observations")
    return k, c


def packed(y, k, c):
    answer = np.concatenate([y[..., :7], model.sign(y[..., -2:])], -1)
    pred = np.concatenate([model.bits(k), model.sign(c)], -1)
    if answer.shape != pred.shape or answer.ndim != 3 or pred.shape[-1] != len(NAMES):
        raise ValueError("Expected aligned groups of cues")
    return answer.astype("i1"), pred.astype("i1")


def account(answer, full, sparse, fresh):
    """Exact decomposition of full-rate minus sparse active matches.

    Let A, F, C be the events 'active', 'fresh', and 'correct'. With neutral
    output outside F, A and C imply F. Subtract the counts within and outside F.
    Only equality of active labels and non-action on stale frames are required.
    """
    if (
        answer.shape != full.shape
        or answer.shape != sparse.shape
        or answer.shape[:-1] != fresh.shape
        or fresh.dtype != bool
        or sparse[~fresh].any()
    ):
        raise ValueError("Misalignment or motion on a stale tick")
    active = answer.any(-1)
    good = (answer == full).all(-1) & active
    correct = (answer == sparse).all(-1) & active
    unavailable = good & ~fresh
    lost = good & fresh & ~correct
    gained = correct & ~good
    drop = int(good.sum() - correct.sum())
    if drop != unavailable.sum() + lost.sum() - gained.sum():
        raise AssertionError("Opportunity accounting error")
    return {
        "full_active_exact": int(good.sum()),
        "sparse_active_exact": int(correct.sum()),
        "lost_opportunities": int(unavailable.sum()),
        "full_at_sparse_times": int((good & fresh).sum()),
        "lost_on_fresh": int(lost.sum()),
        "gained_on_fresh": int(gained.sum()),
        "difference": drop,
        "active_on_fresh": int((active & fresh).sum()),
        "ceiling": round(float((active & fresh).sum() / max(1, active.sum())), 7),
        "rest_false_on_stale": int((~active & ~fresh & sparse.any(-1)).sum()),
    }


def lag(answer, pred, fresh):
    """Trim an equal number of ticks on both ends of every independent replay."""
    n = answer.shape[1]
    margin = max(map(abs, OFFSETS))
    if n <= 2 * margin or fresh.shape != answer.shape[:2] or pred.shape != answer.shape:
        raise ValueError("Short or misaligned lag probe")
    pos = np.arange(margin, n - margin)
    seen = fresh[:, pos]
    candidate = pred[:, pos][seen]
    table = []
    for d in OFFSETS:
        truth = answer[:, pos + d][seen]
        eq = candidate == truth
        act = truth.any(-1)
        row = {
            "label_offset_ticks": d,
            "active": int(act.sum()),
            "active_exact": int(eq[act].all(-1).sum()),
        }
        for key, col in (("forward", 0), ("jump", 4), ("pitch", 7), ("yaw", 8)):
            a = candidate[:, col] != 0
            b = truth[:, col] != 0
            v = 2 * (eq[:, col] & a).sum() / max(1, a.sum() + b.sum())
            row[key + "_f1"] = round(float(v), 7)
        table.append(row)
    return {"fresh": len(candidate), "offsets": table}


def isolated_misses(answer, pred, fresh):
    active = fresh & answer.any(-1)
    errors = answer != pred
    lone = (errors.sum(-1) == 1) & active
    report = {}
    for i, key in enumerate(NAMES):
        m = lone & errors[..., i]
        add = m & (pred[..., i] == 0)
        remove = m & (answer[..., i] == 0)
        report[key] = {
            "total": int(m.sum()),
            "missing": int(add.sum()),
            "unwanted": int(remove.sum()),
            "opposite": int((m & ~add & ~remove).sum()),
        }
    return report


def sample(z, y, ids, k, c):
    labels, full = packed(y, k[:, 0], c[:, 0])
    result = {}
    for i, key in enumerate(cache.RATES):
        f = z[:, i]
        seen = f["age"] == 0
        _, pred = packed(y, k[:, i], c[:, i])
        info = account(labels, full, pred, seen)
        probe = (f["age"] == 0) & (model.gap(f["age"]) > 0)
        actionable = probe & labels.any(-1)
        info["eligible_active"] = int(actionable.sum())
        info["ceiling_after_warmup"] = round(
            float(actionable.sum() / max(labels.any(-1).sum(), 1)), 7
        )
        if (pred[~probe] != 0).any():
            raise AssertionError("Unexpected motion before warmup")
        if not probe.any() and key != "4":
            raise ValueError("No observed transitions")
        visual = f["raw"][probe, 31:].astype("f")
        keys = k[:, i]
        pitch_yaw = c[:, i]
        keys_at = [f["fresh"] & 16 > 0, keys & 16 > 0]
        summary = model.summary(model.counts(y, keys, pitch_yaw))
        current = model.summary(model.counts(y, keys, pitch_yaw, seen))
        if summary["counts"]["active_exact"] != info["sparse_active_exact"]:
            raise AssertionError("Disagreement with Drift validation")
        result[key] = {
            "all": summary,
            "fresh_only": current,
            "cancelled_windows": int((f["age"] < 0).any(-1).sum()),
            "difference": info,
            "per_episode": [
                account(labels[a], full[a], pred[a], seen[a])
                for a in (ids == j for j in range(len(cache.DEV)))
            ],
            "lag": lag(labels, pred, seen) if probe.any() else None,
            "isolated_active_fresh_errors": isolated_misses(labels, pred, seen),
            "jump": {
                step: {
                    "proposed": int(v.sum()),
                    "also_in_trace": int((v & (y[..., 4] != 0)).sum()),
                }
                for step, v in zip(("raw", "guarded"), keys_at, strict=True)
            },
            "visual": {
                "observations": len(visual),
                "medians_abs_dx_abs_dy_confidence_change": np.round(
                    np.median(np.abs(visual.astype("d")), axis=0), 6
                ).tolist()
                if probe.any()
                else None,
            },
        }
    return result


def run(root):
    z, y, ids = read(root)
    k, c = predict(z)
    return {
        "split": "Previously seen VPT development recordings, no lesson, no new tests",
        "episodes": cache.DEV,
        "timing": cache.TIMING,
        "drift": cache.sha(model.WEIGHTS.read_bytes()),
        "windows": len(y),
        "tick_ms": 50,
        "horizontal_and_vertical_deg": 0.75,
        "label_offset": "prediction at t, annotation at t + offset, discard first and last four ticks per trial",
        "rates": sample(z, y, ids, k, c),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    dump(args.report, run(args.cache))
