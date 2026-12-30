"""Cross-fitted confidence on dev-only paragraphs. No official validation inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from bench.span_data import overlap, parts
from bench.span_eval import crossed
from shira.span_confidence import GATE, indicators
from shira.span_reader import MODEL, Reader


def capture(reader, rows, out, digest):
    feats = []
    meta = []
    for t, domain in enumerate((rows, crossed(rows))):
        for row in domain:
            start = time.perf_counter()
            pred = reader.predict(row.question, row.context)
            ms = round((time.perf_counter() - start) * 1000, 3)
            found = bool(pred)
            span = pred.quote(row.context) if found else ""
            exact, f1 = overlap(span, row.expected()) if t == 0 else (0, 0.0)
            v = (
                indicators(row.question, row.context, pred)
                if found
                else np.zeros(41, np.float32)
            )
            meta.append([int(row.document[8:16], 16) % 5, t, found, exact, f1, ms])
            feats.append(v)
        print("pass", t, len(domain), flush=True)
    np.savez_compressed(
        out, digest=digest, features=np.asarray(feats), meta=np.asarray(meta)
    )


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -32.0, 32.0)))


def fit(x, y, ridge=8.0):
    """Fit a penalized logistic regression using damped Newton steps."""
    m = x.mean(0)
    s = x.std(0).clip(0.15)
    h = np.column_stack(((x - m) / s, np.ones(len(x))))
    w = np.zeros(h.shape[1])
    penalty = np.ones_like(w) * ridge
    penalty[-1] = 1.0e-4
    for i in range(32):
        prob = sigmoid(h @ w)
        d = prob * (1 - prob)
        delta = np.linalg.solve(
            h.T @ (h * d[:, None]) + np.diag(penalty), h.T @ (prob - y) + penalty * w
        )
        w -= delta / min(1.0 + np.linalg.norm(delta) * 0.15, 4.0)
        if max(abs(delta)) < 1.0e-7:
            break
    return np.r_[w[:-1] / s, w[-1] - m @ (w[:-1] / s)].astype(np.float32)


def stats(a, pred):
    have = a[:, 1] == 0
    exact = int(a[pred, 3].sum())
    f1 = float(a[pred, 4].sum())
    return {
        "answered": int(pred.sum()),
        "exact": exact,
        "on_unrelated": int((pred & ~have).sum()),
        "precision": round(exact / max(1, int(pred.sum())), 4),
        "f1_per_return": round(f1 / max(1, int(pred.sum())), 4),
        "recall": round(exact / max(1, int(have.sum())), 4),
    }


def train(x, a):
    keep = a[:, 2] > 0
    y = a[:, 3]
    ol = np.zeros(len(x))
    folds = a[:, 0]
    for i in range(5):
        tr = (folds != i) & keep
        val = (folds == i) & keep
        w = fit(x[tr], y[tr])
        ol[val] = sigmoid(x[val] @ w[:-1] + w[-1])
    gate = fit(x[keep], y[keep])
    report = {
        "answered_possible": int(keep.sum()),
        "all": len(x),
        "p50_p95_ms": np.percentile(a[:, 5], [50, 95]).tolist(),
        "at_zero": stats(a, (x[:, 0] >= 0) & keep),
        "raw": stats(a, keep),
        "folds": 5,
        "scores": {},
    }
    options = []
    for cut in np.arange(0.45, 0.96, 0.025):
        cut = float(np.round(cut, 3))
        logit = float(np.log(cut / (1 - cut)))
        metrics = stats(a, (ol >= cut) & keep)
        report["scores"][str(cut)] = metrics
        if (
            metrics["answered"] >= 24
            and metrics["precision"] >= 0.8
            and metrics["on_unrelated"] <= int(0.02 * (a[:, 1] == 1).sum())
        ):
            options.append((metrics["exact"], metrics["precision"], logit))
    logit = max(options)[-1] if options else float(np.log(0.85 / 0.15))
    report["found_cut"] = bool(options)
    report["cut"] = round(logit, 6)
    report["chosen"] = stats(a, (ol >= sigmoid(logit)) & keep)
    report["apparent"] = stats(a, (x @ gate[:-1] + gate[-1] >= logit) & keep)
    return report, gate, logit


def study(args):
    out = args.reader / "confidence.npz"
    digest = hashlib.sha256((args.reader / MODEL).read_bytes()).hexdigest()
    if not args.reuse:
        capture(Reader(args.base, args.reader), parts(args.raw)[1], out, digest)
    with np.load(out, allow_pickle=False) as z:
        if z["digest"].item() != digest:
            raise ValueError("changed weights")
        r, w, b = train(z["features"], z["meta"])
    r["model_sha256"] = digest
    np.savez_compressed(args.reader / GATE, beta=w, cut=b)
    r["weights_sha256"] = hashlib.sha256((args.reader / GATE).read_bytes()).hexdigest()
    (args.reader / "confidence.json").write_text(json.dumps(r, indent=2) + "\n", "utf8")
    print(r["raw"], r["chosen"], r["found_cut"], r["cut"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reader", type=Path)
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--raw", type=Path, default=Path("data/raw/tydi"))
    p.add_argument("--reuse", action="store_true")
    study(p.parse_args())
