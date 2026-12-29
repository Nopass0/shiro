"""Train an acoustic head only for scoreboard questions. No moving labels."""

import argparse
import json
from pathlib import Path

import numpy as np

from bench.race_calibrate import samples, sha
from bench.race_gate_report import test
from shira.race_ear import RaceEar, evidence, intent
from shira.race_query import QueryHead, signature

TRAIN = ("denis", "qd", "qb")
HOLD = ("qn", "natasha", "dmitri", "vits0", "vits1", "fleurs", "qv0", "qv1")


def collect(root):
    xs, labels, raw, files = [], [], [], []
    for name in TRAIN:
        folder = root / name
        for file, _, true, s, lp in samples(folder):
            if lp is None or len(lp) > 120:
                continue
            e = evidence(s, lp)
            if e is None or e[0] >= 4:
                continue
            key, word, z = e
            x = signature(word, z, lp)
            if x is None:
                continue
            xs.append(x)
            labels.append(true == key)
            raw.append(intent(s) >= 0)
            files.append((name, file))
    return np.stack(xs), np.asarray(labels), np.asarray(raw), files


def fit(root, out, seed=16019):
    import torch

    from shira.optim import optimizer

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    x, ok, easy, _ = collect(root)
    y = torch.tensor(ok, dtype=torch.float32)
    mu = x.mean(0)
    std = x.std(0).clip(min=0.2)
    data = torch.tensor(((x - mu) / std).clip(-4, 4))
    model = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], 12), torch.nn.Tanh(), torch.nn.Linear(12, 1)
    )
    opt = optimizer("shira", model.parameters(), lr=0.011)
    loss_curve = []
    for epoch in range(161):
        logits = model(data).flatten()
        weights = (3 - 2 * y) * torch.tensor(
            np.where(easy, 0.25, 1.0), dtype=torch.float32
        )
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, y, weight=weights
        )
        if epoch % 10 == 0:
            loss_curve.append(round(float(loss.detach()), 7))
        if epoch == 160:
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    w, b, read, bias = [p.detach().numpy() for p in model.parameters()]
    # A plausible classifier logit cannot override vanishing sequence mass.
    gap_limit = min(24.0, float(np.quantile(x[ok, 0], 0.99)) + 2.0)
    np.savez(
        out,
        center=mu,
        scale=std,
        w=w,
        b=b,
        read=read[0],
        bias=bias,
        threshold=np.asarray([1.55], np.float32),
        gap_limit=np.asarray([gap_limit], np.float32),
    )
    return {
        "examples": len(y),
        "positives": int(ok.sum()),
        "nonliteral": int((~easy).sum()),
        "parameters": sum(p.numel() for p in model.parameters()),
        "optimizer": "shira",
        "seed": seed,
        "loss_every_10": loss_curve,
        "inputs": x.shape[1],
        "gap_limit": gap_limit,
        "epochs": 160,
        "threshold": 1.55,
        "training": list(TRAIN),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("models/race_query.npz"))
    parser.add_argument("--report", type=Path, default=Path("reports/race_query.json"))
    parser.add_argument("--evaluate", action="store_true")
    a = parser.parse_args()
    result = {"fit": fit(a.root, a.out)}
    model = RaceEar("models/race_ear.npz", queries=QueryHead(a.out))
    result["sha256"] = sha(a.out)
    result["base"] = sha(Path("models/race_ear.npz"))
    result["sets"] = []
    for name in TRAIN + (HOLD if a.evaluate else ()):
        folder = a.root / name
        new = test(model, folder)
        base = test(RaceEar("models/race_ear.npz"), folder)
        new["previous"] = base["counts"]
        if (folder / "manifest.json").exists() and name in {
            "qd",
            "qb",
            "qn",
            "qv0",
            "qv1",
        }:
            new["audio"] = json.loads(
                (folder / "manifest.json").read_text(encoding="utf-8")
            )
        result["sets"].append(new)
    a.report.write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
