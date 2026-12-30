"""Evaluate a frozen one-example model on grouped, independent trials."""

from __future__ import annotations

import argparse
import ctypes as c
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from .exemplar_fit import OUT, decide, join, measure, ranks
from .exemplar_metric import infer, manual_weights


def verify(b, z, policy):
    api = c.CDLL(str((OUT / "libcase.so").resolve())).replay
    api.restype = c.c_int
    api.argtypes = [c.c_size_t] + [c.c_void_p] * 5
    rust_z = np.empty_like(z)
    r = ranks(b, z)
    a, h, _ = decide(b, r, policy)
    start = 0
    total = 0
    choices = np.zeros((len(b["status"]), 4), np.uint32)
    categories = np.zeros(len(b["status"]), np.int32)
    for i, n in enumerate(b["status"]):
        if n < 0:
            continue
        total += 1
        sl = slice(start, start + n)
        code = api(
            n,
            b["single"][i].ctypes.data,
            b["box"][sl].ctypes.data,
            b["features"][sl].ctypes.data,
            rust_z[sl].ctypes.data,
            choices[i].ctypes.data,
        )
        categories[i] = code
        if (code == 1) != a[i] or (code == 2) != h[i]:
            raise ValueError(f"Rust/Python decision disagreement at {i}")
        if code == 1:
            np.testing.assert_array_equal(choices[i], b["single"][i])
        if code == 2:
            np.testing.assert_array_equal(choices[i], r["pos"][i])
        start += int(n)
    assert start == len(z) and np.isfinite(rust_z).all()
    error = float(np.max(np.abs(rust_z - z)))
    assert error < 1e-5
    return {
        "passed": total,
        "candidates": len(z),
        "max_logit_difference": error,
        "ambiguous": int((categories == 3).sum()),
        "limits": int((categories == 4).sum()),
        "rust_sha256": sha256(choices.tobytes() + categories.tobytes()).hexdigest(),
    }


def paired(b, model, reference, source):
    # Cluster the confidence interval by icon family (or by the real instruction).
    sub = np.char.startswith(b["mode"], source + ".") & b["valid"]
    _, j = np.unique(b["group"][sub], return_inverse=True)
    if not len(j):
        return None
    left = ranks(b, model)["good"][sub]
    right = ranks(b, reference)["good"][sub]
    numer = np.bincount(j, weights=left.astype(float) - right.astype(float))
    denom = np.bincount(j)
    n = len(denom)
    sample = np.random.default_rng(39001).integers(n, size=(5000, n))
    delta = numer[sample].sum(1) / denom[sample].sum(1)
    return {
        "groups": n,
        "trials": len(j),
        "improved": int((left & ~right).sum()),
        "regressed": int((right & ~left).sum()),
        "delta": float(numer.sum() / denom.sum()),
        "percentile_95": np.percentile(delta, [2.5, 97.5]).tolist(),
    }


def run(part):
    path = Path("models/exemplar.bin")
    raw = path.read_bytes()
    stats = json.loads(Path("reports/exemplar-fit.json").read_bytes())
    assert sha256(raw).hexdigest() == stats["sha256"] and len(raw) == 148
    w = np.frombuffer(raw, dtype="<f")
    rule = stats["best"]["rule"]
    np.testing.assert_array_equal(
        w[32:], [rule[k] for k in ("direct", "floor", "gap", "suggest", "slide")]
    )
    b = join(part)
    z = infer(w[:32], b)
    reference = b["features"][:, 1] - 1
    byhand = infer(manual_weights(), b)
    report = {
        "part": part,
        "sha256": stats["sha256"],
        "rust": verify(b, z, rule),
        "census": measure(b, z, rule),
        "correlation": measure(b, reference, stats["correlation"]["rule"]),
        "manual": measure(b, byhand, stats["manual"]["rule"]),
        "bootstrap_vs_correlation": {
            source: paired(b, z, reference, source)
            for source in ("grid", "desktop", "pair")
        },
        "bootstrap_vs_manual": {
            source: paired(b, z, byhand, source)
            for source in ("grid", "desktop", "pair")
        },
    }
    (OUT / f"test-{part}.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(report["rust"])
    for name in ("census", "correlation", "manual"):
        print(name, report[name]["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("part", choices=("dev", "test"))
    run(p.parse_args().part)
