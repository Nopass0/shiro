"""Train a tiny accept/reject model for T-One near-misses in the slalom."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from shira.race_ear import RaceEar, evidence, intent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def samples(path):
    with np.load(path / "tape.npz", allow_pickle=False) as data:
        rows, lp = data["rows"], data["logits"]
    at = 0
    for f, kind, expected, raw, stopped, segments, n in rows.tolist():
        end = at + int(n)
        yield (
            f,
            kind,
            intent(expected) if kind in ("ask", "order") else -1,
            raw,
            (lp[at:end] if segments == "1" and stopped == "0" else None),
        )
        at = end
    if at != len(lp):
        raise ValueError("tape mismatch")


def stats(rows):
    counts = {}
    for kind in sorted({r[0] for r in rows}):
        part = np.asarray([r[1:] for r in rows if r[0] == kind], int)
        true, base, after, proposed = part.T
        counts[kind] = {
            "n": len(part),
            "matched_before": int(((true == base) & (base >= 0)).sum()),
            "matched_after": int(((true == after) & (after >= 0)).sum()),
            "proposals": int((proposed >= 0).sum()),
            "false_before": int(((true != base) & (base >= 0)).sum()),
            "false_after": int(((true != after) & (after >= 0)).sum()),
            "wrong_move_after": int(((true != after) & (after >= 4)).sum()),
        }
    return counts


def measure(model, folder):
    rows = []
    cost = []
    wrong = []
    for f, kind, true, raw, lp in samples(folder):
        base = intent(raw) if lp is not None else -1
        t = time.perf_counter_ns()
        hint = model.suggest(raw, lp) if lp is not None else None
        if base < 0 and lp is not None:
            cost.append(time.perf_counter_ns() - t)
        picked = hint["class"] if hint else base
        if picked >= 0 and picked != true:
            wrong.append([f, kind, picked, "hint" if hint else "raw"])
        rows.append((kind, true, base, picked, hint["class"] if hint else -1))
    print(folder.name, stats(rows), wrong[:4], flush=True)
    return {
        "source": folder.name,
        "n": len(rows),
        "tape": sha(folder / "tape.npz"),
        "counts": stats(rows),
        "incorrect": wrong,
        "ms_p50_p95_max": (np.percentile(cost, [50, 95, 100]) / 1e6).round(3).tolist(),
    }


def fit(folder, weights, epochs=210, seed=744):
    import torch

    from shira.optim import optimizer

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    features = []
    valid = []
    for f, _, target, text, lp in samples(folder):
        if lp is None:
            continue
        e = evidence(text, lp)
        if e is None:
            continue
        category, _, z = e
        features.append(z)
        valid.append(int(category == target))
    x = np.stack(features)
    y = np.array(valid, np.float32)
    mu = x.mean(axis=0)
    sd = x.std(axis=0).clip(min=0.05)
    arr = torch.tensor(((x - mu) / sd).clip(-5, 5))
    labels = torch.tensor(y)
    net = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], 12), torch.nn.Tanh(), torch.nn.Linear(12, 1)
    )
    opt = optimizer("shira", net.parameters(), lr=0.016)
    losses = []
    for step in range(epochs + 1):
        logits = net(arr).squeeze(1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, labels, weight=3 - 2 * labels
        )
        if step % 10 == 0:
            losses.append(round(float(loss.detach()), 7))
        if step == epochs:
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    w, b, read, bias = [a.detach().numpy() for a in net.parameters()]
    np.savez(
        weights,
        center=mu,
        scale=sd,
        w=w,
        b=b,
        read=read[0],
        bias=bias,
        threshold=np.array([0.7, 1.7], np.float32),
    )
    return {
        "train": folder.name,
        "examples": len(y),
        "positives": sum(valid),
        "parameters": sum(a.numel() for a in net.parameters()),
        "optimizer": "shira",
        "seed": seed,
        "epochs": epochs,
        "loss_every_10": losses,
        "thresholds": [0.7, 1.7],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--weights", type=Path, default=Path("models/race_ear.npz"))
    p.add_argument("--fit", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--names", nargs="+", default=["denis", "dmitri"])
    args = p.parse_args()
    report = {}
    if args.fit:
        report["fit"] = fit(args.root / "denis", args.weights)
    net = RaceEar(args.weights)
    report["sha256"] = sha(args.weights)
    report["evidence_code"] = sha(Path("shira/race_ear.py"))
    report["sets"] = [measure(net, args.root / name) for name in args.names]
    args.out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
