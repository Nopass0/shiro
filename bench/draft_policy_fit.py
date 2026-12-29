"""Train an inexpensive value estimator and test a speculative CPU policy."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from shira.draft import Draft
from shira.draft_gate import Gate, compose


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def generate(x, train, out, settings, seed=1142, epochs=16):
    import torch
    from torch import nn

    from shira.optim import ShiraStep

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    d = Draft("models/draft.npz")
    features = compose(x["short"], x["scores"], d.map[x["anchor"]], d.w["w.weight"])
    z = features[train]
    mu = z.mean(0, dtype=np.float64).astype("f")
    inv = (1 / np.maximum(z.std(0, dtype=np.float64), 0.03)).astype("f")
    inputs = torch.from_numpy(np.clip((z - mu) * inv, -6, 6))
    c = x["confidence"][train, 0]
    matches = x["match"][train, 0]
    y = (matches[:, None] > np.arange(3)[None, :]) & (c >= np.array([0.64, 0.50, 0.38]))
    # Learn a useful proposal, not just the student's confidence.
    target = torch.from_numpy(y.astype("f"))
    net = nn.Sequential(nn.Linear(z.shape[1], 24), nn.Tanh(), nn.Linear(24, 3))
    opt = ShiraStep(net.parameters(), lr=0.004)
    for _ in range(epochs):
        for idx in torch.randperm(len(z)).split(128):
            logits = net(inputs[idx])
            loss = nn.functional.binary_cross_entropy_with_logits(logits, target[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.5)
            opt.step()
    np.savez(
        out,
        mean=mu,
        inv=inv,
        weight=net[0].weight.detach().numpy(),
        bias=net[0].bias.detach().numpy(),
        head=net[2].weight.detach().numpy(),
        base=net[2].bias.detach().numpy(),
        settings=np.asarray(settings, "f"),
    )
    with torch.no_grad():
        compare = torch.sigmoid(net(inputs)).numpy()
    assert np.allclose(Gate(out).predict(z), compare, atol=1e-5)
    return {
        "seed": seed,
        "epochs": epochs,
        "parameters": sum(v.numel() for v in net.parameters()),
        "examples": len(z),
        "positive_counts": y.sum(0).tolist(),
    }


def probabilities(x, gate):
    d = Draft("models/draft.npz")
    anchors = d.map[x["anchor"]]
    a = compose(x["short"], x["scores"], anchors, d.w["w.weight"])
    score = gate.predict(a)[:, 0]
    score[anchors <= 2] = -1.0
    return score


def contiguous(x, mode, threshold, guard):
    which = (
        x["valid"][:, mode]
        & (x["confidence"][:, mode] >= np.asarray(threshold, np.float32))
        & guard[:, None]
    )
    return np.cumprod(which, axis=1).sum(1)


def estimate(x, guard, offered, mode, seen, costs, probe, gate_cost):
    summary = []
    trial = x["trial"]
    counts = [0, 0, 0, 0]
    for j, _, _, size in seen:
        start = trial.searchsorted(j)
        stop = trial.searchsorted(j + 1)
        pos = 0
        calls, accept, total, asked = 0, 0, 0, 0
        ms = 0.0
        while pos < size:
            i = start + pos
            if i < stop:
                # Only the configured budget is known before verifying END.
                offer = min(int(offered[i]), 44 - pos - 1)
                extra = min(offer, int(x["match"][i, mode]))
                asked += int(guard[i])
                ms += probe * guard[i] + gate_cost
            else:
                offer = 0
                extra = 0
            ms += costs[offer]
            counts[offer] += 1
            pos += 1 + extra
            calls += 1
            accept += extra
            total += offer
        assert calls + accept == size
        summary.append([size, calls, accept, total, asked, ms, size * costs[0]])
    n, c, a, t, requests, elapsed, baseline = np.sum(summary, 0)
    return {
        "tokens": int(n),
        "calls": int(c),
        "accepted": int(a),
        "proposed": int(t),
        "passed_gate": int(requests),
        "by_proposed_length": counts,
        "precision": round(a / max(t, 1), 4),
        "estimated_ms": round(elapsed, 2),
        "difference_pct": round(100 * (elapsed / baseline - 1), 3),
        "estimated_against": round(baseline, 2),
    }


def subset(x, a, b):
    seen = json.loads(str(x["seen"]))
    group = [i for i in seen if a <= i[0] < b]
    if not group:
        raise ValueError("empty group")
    return group


def data(args):
    with np.load(args.data, allow_pickle=False) as z:
        if z["draft_sha256"].item() != sha("models/draft.npz"):
            raise ValueError("different weights")
        return {k: z[k] for k in z.files}


def simulate(a):
    x = data(a)
    train = x["trial"] < a.train
    dev = subset(x, a.train, a.dev)
    settings = [0.20, 0.75, 0.60, 0.48]
    train_info = generate(x, train, a.weights, settings)
    gate = Gate(a.weights)
    score = probabilities(x, gate)
    chosen = None
    runs = []
    all_ok = np.ones(len(train), bool)
    none = ~all_ok
    measured = json.loads(a.cost.read_text())
    costs = [
        measured["median_ms_and_cpu"]["4/" + str(i)][1] / measured["threads"]
        for i in range(1, 5)
    ]
    for cutoff in (
        0.0,
        0.035,
        0.07,
        0.12,
        0.15,
        0.20,
        0.25,
        0.33,
        0.40,
        0.48,
        0.58,
        0.74,
    ):
        guard = score >= cutoff
        for first in (0.55, 0.625, 0.675, 0.725, 0.775, 0.825, 0.875, 0.925):
            for head in (
                (first, first, first),
                (first, max(0.44, first - 0.10), max(0.33, first - 0.16)),
                (first, 1.0, 1.0),
            ):
                offered = contiguous(x, 0, head, guard)
                result = estimate(
                    x, guard, offered, 0, dev, costs, a.probe, a.gate_cost
                )
                item = dict(settings=[cutoff, *head], **result)
                runs.append(item)
    chosen = min(runs, key=lambda k: k["estimated_ms"])
    sets = chosen["settings"]
    with np.load(a.weights, allow_pickle=False) as z:
        fields = {k: z[k] for k in z.files}
    fields["settings"] = np.array(sets, np.float32)
    np.savez(a.weights, **fields)
    result = {
        "protocol": "First queries train, next queries calibrate. Anchors are decided by the verifier. Cost is median CPU ms / threads per block with 4 rollback slots. Draft costs are assumed. Estimated savings exclude prefill, end tokens, model load, real I/O and fallback.",
        "draft_sha256": sha("models/draft.npz"),
        "gate_sha256": sha(a.weights),
        "train_before": a.train,
        "dev_before": a.dev,
        "training": train_info,
        "identifiers": [v[2] for v in subset(x, 0, a.dev)],
        "costs": costs,
        "probe": a.probe,
        "gate_cost": a.gate_cost,
        "cases": len(dev),
        "selection": chosen,
        "runs": len(runs),
    }
    for name, idx, threshold in (
        ("two", 1, 0.52),
        ("one", 0, 0.52),
        ("one_cautious", 0, 0.80),
    ):
        result[name] = estimate(
            x,
            all_ok,
            contiguous(x, idx, threshold, all_ok),
            idx,
            dev,
            costs,
            (idx + 1) * a.probe,
            0.0,
        )
    result["skip"] = estimate(x, none, none.astype(int), 0, dev, costs, 0.0, 0.0)
    print("train", train_info, flush=True)
    for name in ("selection", "two", "one", "one_cautious", "skip"):
        print(name, result[name], flush=True)
    a.report.write_text(json.dumps(result, indent=1) + "\n")


def test(a):
    d = json.loads(a.report.read_text())
    if (
        sha(a.weights) != d["gate_sha256"]
        or sha("models/draft.npz") != d["draft_sha256"]
    ):
        raise ValueError("different model")
    x = data(a)
    gate = Gate(a.weights)
    score = probabilities(x, gate)
    guard = score >= gate.settings[0]
    all_ok = np.ones(len(guard), bool)
    seen = subset(x, d["dev_before"], 240)
    if set(d["identifiers"]).intersection(v[2] for v in seen):
        raise ValueError("overlap")
    costs = d["costs"]
    out = {"lock": sha(a.report), "weights": sha(a.weights), "cases": len(seen)}
    out["selected"] = estimate(
        x,
        guard,
        contiguous(x, 0, gate.settings[1:], guard),
        0,
        seen,
        costs,
        d["probe"],
        d["gate_cost"],
    )
    for name, idx, threshold in (
        ("two", 1, 0.52),
        ("one", 0, 0.52),
        ("one_cautious", 0, 0.80),
    ):
        out[name] = estimate(
            x,
            all_ok,
            contiguous(x, idx, threshold, all_ok),
            idx,
            seen,
            costs,
            (idx + 1) * d["probe"],
            0.0,
        )
    print(out)
    a.output.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["dev", "test"])
    p.add_argument("data", type=Path)
    p.add_argument("weights", type=Path)
    p.add_argument("report", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--cost", type=Path, default=Path("runs/first_word/cost.json"))
    p.add_argument("--train", type=int, default=124)
    p.add_argument("--dev", type=int, default=160)
    p.add_argument("--probe", type=float, default=1.6)
    p.add_argument("--gate-cost", type=float, default=0.28)
    args = p.parse_args()
    if args.mode == "dev":
        simulate(args)
    else:
        test(args)
