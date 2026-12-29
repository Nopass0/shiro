"""Train a bounded local adapter from a player's demonstrations.

At 20 Hz: 160 teacher ticks, one unused second, 160 closed-book test
ticks. Model state starts afresh on both sides. No test input or label may
select the adapter or be presented during the preceding demonstration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

MODEL = Path("models/motion/quiet.npz")
CONFIG = MODEL.with_suffix(".json")
SHOW = 160
SCORE = 160
BREAK = 20
UNIT = SHOW + BREAK + SCORE


def read(p):
    return json.loads(p.read_bytes())


def windows(source, part):
    from bench.motion_study import index
    from bench.train_motion import episodes

    groups = {
        k: Path("data", "vpt_" + k + ".json")
        for k in ("manifest", "expanded", "expanded_test", "followup")
    }
    catalog = index(groups)
    expected = {
        k
        for k, (g, r) in catalog.items()
        if r["part"] == part and (part == "dev" or g == "followup")
    }
    ids, start, inputs, truth = [], [], [], []
    found = set()
    for meta, x, y in episodes(source, part):
        k = meta["episode"]
        if k not in expected or k in found or catalog[k][1] != meta:
            raise ValueError("cache / publisher split mismatch")
        found.add(k)
        if (
            not (len(x) == len(y) == meta["count"])
            or x.shape[1:] != (244,)
            or y.shape[1:] != (11,)
        ):
            raise ValueError("wrong number of ticks")
        for t in range(0, len(y) - UNIT + 1, UNIT):
            at = t + SHOW + BREAK
            inputs.append(np.stack([x[t : t + SHOW], x[at : at + SCORE]]))
            truth.append(np.stack([y[t : t + SHOW], y[at : at + SCORE]]))
            ids.append(k)
            start.append(t)
    if expected != found:
        raise ValueError("incomplete cohort")
    return np.stack(inputs), np.stack(truth), np.array(ids), np.array(start)


def prepare(source, part, out):
    import torch

    from bench.motion_eval import load
    from bench.motion_study import locked, sha

    torch.set_num_threads(1)
    policy = load(MODEL)
    locked(CONFIG, MODEL)
    x, y, ids, t = windows(source, part)
    n = len(x)
    # A newly opened stream sees only the current picture. The first five
    # values in each 10-tuple are static. Identical pictures have zero flow.
    first = x[:, :, 0, :]
    first[:, :, :240].reshape(n, 2, 24, 10)[..., 5:] = 0.0
    first[:, :, 240:] = 0.0
    # Same initialization at every segment. Batching affects neither recurrent
    # state nor per-segment training. First decision is discarded in both.
    z = []
    with torch.inference_mode():
        for segment in torch.from_numpy(x.reshape(n * 2, SHOW, -1)).split(64):
            pred, _ = policy(segment)
            z.append(pred.numpy())
    z = np.concatenate(z).reshape(n, 2, SHOW, -1)
    assert z.shape == (n, 2, SHOW, 50)
    np.savez(out, z=z, y=y, ids=ids, t=t, part=part, weights=sha(MODEL))
    print(part, len(np.unique(ids)), len(ids), len(ids) * SCORE, flush=True)


def sample(path, part):
    from bench.motion_study import locked, sha
    from shira.motion import decode

    with np.load(path, allow_pickle=False) as data:
        if str(data["weights"]) != sha(MODEL) or str(data["part"]) != part:
            raise ValueError("cache provenance")
        z, y, ids, starts = [data[k] for k in ("z", "y", "ids", "t")]
    n = len(ids)
    if (
        z.shape != (n, 2, SHOW, 50)
        or y.shape != (n, 2, SHOW, 11)
        or len(set(zip(ids, starts.tolist(), strict=True))) != n
        or not np.isfinite(z).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("invalid replay")
    cut = locked(CONFIG, MODEL)
    k, mouse = decode(z)[:2]
    return k, mouse, y, ids, cut


def summarize(k, mouse, y, ids):
    from bench.motion_early import edge_counts, events, ratios
    from bench.train_motion import metric

    n = k.shape[0]
    keys = k.reshape(-1, k.shape[-1])
    move = mouse.reshape(-1, 2)
    truth = y.reshape(-1, 11)
    r = metric(truth, keys, move, 0.5)
    g = events(truth, truth[:, -2:])
    pred = events(keys, move)
    rest = ~g.any(1)
    extra = rest & pred.any(1)
    onset = ratios(edge_counts(pred, g, list(range(0, len(pred), SCORE))))
    rate = extra.sum() / max(1, rest.sum())
    # Same fixed frame score for each setup, plus starts, minus idle events.
    utility = r["score"] + 0.10 * onset[1].mean() - 0.22 * rate
    return {
        "windows": n,
        "ticks": n * SCORE,
        "episodes": len(set(ids)),
        "forward": r["keys"]["forward"],
        "jump": r["keys"]["jump"],
        "yaw": r["yaw"],
        "turn": r["forward_turn"],
        "triple": r["forward_jump_turn"],
        "keys_f1": r["move"],
        "angle_mae": r["look_mae"],
        "score": r["score"],
        "idle": [int(extra.sum()), int(rest.sum())],
        "idle_rate": round(float(rate), 6),
        "onset_f1": onset.mean(1).round(6).tolist(),
        "utility": round(float(utility), 6),
    }


def adjust(prob, truth, mode, prior, gain, cap):
    """Fit from demonstrations only, never from prediction-window labels."""
    prob = prob[:, 1:, :7]
    truth = truth[:, 1:, :7]
    if mode == "none":
        return np.zeros((len(prob), 1, 7), "f")
    weight = np.ones_like(prob)
    if mode == "boundary":
        weight = 4 * prob * (1 - prob)
    elif mode == "slow":
        weight = np.exp2(
            -np.arange(prob.shape[1] - 1, -1, -1, dtype="f")[None, :, None] / 45
        )
    elif mode == "middle":
        weight = (np.maximum(0.25, 4 * prob * (1 - prob))) ** 0.5
    elif mode != "flat":
        raise ValueError("unknown demo weighting")
    # A diagonal Fisher step around the stored policy, shrunk towards zero.
    num = (weight * (truth - prob)).sum(1, keepdims=True)
    den = (weight * prob * (1 - prob)).sum(1, keepdims=True)
    return np.clip(gain * num / (den + prior), -cap, cap)


def decision(k, mouse, cut, offset):
    from bench.motion_eval import apply

    result = k.copy()
    e = np.exp(-offset)
    p = k[:, :, :7]
    result[:, :, :7] = p / (p + (1 - p) * e)
    final, angle = apply(result.reshape(-1, 9), mouse.reshape(-1, 2), cut)
    final[::SCORE, :7] = 0
    angle[::SCORE] = 0
    return final.reshape(-1, SCORE, 9), angle.reshape(-1, SCORE, 2)


def evaluate(data, config, *, teacher=None, return_arrays=False):
    k, mouse, y, ids, cut = data
    guide = np.arange(len(y)) if teacher is None else teacher
    offset = adjust(k[guide, 0], y[guide, 0], **config)
    k, a = decision(k[:, 1], mouse[:, 1], cut, offset)
    if return_arrays:
        return k, a, y[:, 1], offset
    return summarize(k, a, y[:, 1], ids)


ZERO = {"mode": "none", "gain": 0.0, "cap": 0.0, "prior": 1.0}


def develop(path, out):
    import itertools

    from bench.motion_study import sha

    data = sample(path, "dev")
    ref = evaluate(data, ZERO)
    runs = []
    for mode, prior, gain in itertools.product(
        ("flat", "middle", "boundary", "slow"), (1.0, 8.0, 32.0), (0.25, 0.65, 1.0)
    ):
        c = {"mode": mode, "prior": prior, "gain": gain, "cap": 1.25}
        row = evaluate(data, c)
        runs.append({"parameters": c, **row})
        print(
            mode,
            prior,
            gain,
            row["utility"],
            row["keys_f1"],
            row["triple"][0],
            row["idle_rate"],
            flush=True,
        )
    best = max(runs, key=lambda row: row["utility"])
    report = {
        "weights": sha(MODEL),
        "cut": sha(CONFIG),
        "part": "dev",
        "show": SHOW,
        "skip": BREAK,
        "score": SCORE,
        "selection": "maximize utility on dev",
        "unaltered": ref,
        "chosen": best,
        "trials": runs,
    }
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(ref)
    print(best)


def paired(data, config):
    from bench.motion_early import events

    labels = data[3]
    groups = np.unique(labels)
    comparison = []
    for params in (ZERO, config):
        k, angle, y, _ = evaluate(data, params, return_arrays=True)
        pred = events(k.reshape(-1, 9), angle.reshape(-1, 2)).reshape(-1, SCORE, 4)
        true = events(y.reshape(-1, 11), y[:, :, -2:].reshape(-1, 2)).reshape(
            -1, SCORE, 4
        )
        part = []
        for name in groups:
            pick = labels == name
            rows = []
            p, g = pred[pick], true[pick]
            for dim in (0, 1, 2):
                u, v = p[..., 2:].copy(), g[..., 2:].copy()
                for j in range(dim):
                    u &= p[..., j, None]
                    v &= g[..., j, None]
                rows.append([(u & v).sum(), u.sum(), v.sum()])
            idle = ~g.any(-1)
            rows.append([(idle & p.any(-1)).sum(), idle.sum(), 0])
            kb = k[pick, :, :7] > 0.5
            truth = y[pick, :, :7] > 0.5
            for j in range(7):
                a, b = kb[..., j], truth[..., j]
                rows.append([(a & b).sum(), a.sum(), b.sum()])
            part.append(rows)
        comparison.append(part)
    counts = np.array(comparison).transpose(1, 0, 2, 3)
    rng = np.random.default_rng(17334)
    ids = rng.integers(len(groups), size=(4096, len(groups)))
    values = counts[ids].sum(1)
    f1 = 2 * values[..., 0] / np.maximum(1, values[..., 1] + values[..., 2])
    f1[:, :, 3] /= 2
    differences = f1[:, 1] - f1[:, 0]
    rows = {
        "yaw": differences[:, 0],
        "double": differences[:, 1],
        "triple": differences[:, 2],
        "idle": differences[:, 3],
        "keys": differences[:, 4:].mean(-1),
    }
    return {
        k: np.percentile(z, [2.5, 50, 97.5]).round(6).tolist() for k, z in rows.items()
    }


def test(path, locked, out):
    from bench.motion_study import sha

    r = read(locked)
    if (
        r["part"] != "dev"
        or r["weights"] != sha(MODEL)
        or r["cut"] != sha(CONFIG)
        or [r["show"], r["skip"], r["score"]] != [SHOW, BREAK, SCORE]
    ):
        raise ValueError("need matching development lock")
    c = r["chosen"]["parameters"]
    data = sample(path, "test")
    # A negative control uses a demo from another episode. The result is
    # reported, never used to pick settings.
    teacher = np.roll(np.arange(len(data[3])), len(data[3]) // 2)
    if (data[3][teacher] == data[3]).any():
        raise ValueError("shuffle did not separate players")
    report = {
        "weights": sha(MODEL),
        "lock": sha(locked),
        "part": "test",
        "parameters": c,
        "unaltered": evaluate(data, ZERO),
        "demonstrated": evaluate(data, c),
        "unrelated": evaluate(data, c, teacher=teacher),
        "paired_episodes_95": paired(data, c),
    }
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(report["paired_episodes_95"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["cache", "dev", "test"])
    ap.add_argument("path", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--part", choices=("dev", "test"), default="dev")
    ap.add_argument("--locked", type=Path)
    a = ap.parse_args()
    if a.action == "cache":
        prepare(a.path, a.part, a.out)
    elif a.action == "dev":
        develop(a.path, a.out)
    elif a.action == "test":
        test(a.path, a.locked, a.out)


if __name__ == "__main__":
    main()
