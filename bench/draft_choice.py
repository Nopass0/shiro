"""Counterfactual prefix choices for a CPU verifier.

The verifier is frozen and greedy. Every candidate is compared only with
its consecutive prefix of actually generated tokens. The cost with rollbacks
uses separately measured forward times and is an estimate, not throughput.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from shira.draft import Draft
from shira.draft_data import END, PAD


def extract(root, start, end, where, pass_limit=2):
    """Use the exact same masked-prediction routine as the application."""
    net = Draft(Path("models/draft.npz"))
    values = []
    protocol = json.loads((root / "protocol.json").read_text())
    if protocol["limit"] != 44:
        raise ValueError("expected a 44-token budget")
    seen = []
    for j in range(start, end):
        source, key = protocol["identifiers"][j]
        zfile = root / f"trial{j:05d}.npz"
        if not zfile.is_file():
            raise FileNotFoundError(zfile)
        with np.load(zfile, allow_pickle=False) as z:
            if z["key"] != key or z["source"] != source:
                raise ValueError("source mismatch")
            tokens = z["tokens"]
            count = len(tokens) - int(tokens[-1] == END) if len(tokens) else 0
            if not count:
                continue
            history, top, scores = z["ids"], z["top"], z["scores"]
        seen.append((j, source, key, count))
        for pos, (ids, idx, p) in enumerate(zip(history, top, scores, strict=True)):
            anchor = int(tokens[pos])
            short = net.map[np.concatenate([ids, idx])]
            available = np.full(3, -1, dtype=np.int32)
            after = tokens[pos + 1 : pos + 4]
            available[: len(after)] = after
            out = []
            for loops in range(1, pass_limit + 1):
                initial = np.array([net.map[anchor], 0, 0, 0])
                predicted, confidence, _ = net.predict(short, p, initial, loops)
                guess = net.tokens[predicted[1:]].astype(np.int32)
                valid = (predicted[1:] > 2) & (guess >= 0) & (guess < PAD)
                exact = (guess == available) & valid
                length = int(np.cumprod(exact.astype(int)).sum())
                out.append((guess, confidence, valid, length))
            values.append(
                (
                    j,
                    pos,
                    anchor,
                    short,
                    p,
                    available,
                    np.stack([o[0] for o in out]),
                    np.stack([o[1] for o in out]),
                    np.stack([o[2] for o in out]),
                    np.array([o[3] for o in out]),
                )
            )
        if j % 16 == 0:
            print("capture", j, len(values), flush=True)
    if not values:
        raise ValueError("empty selection")
    cols = (
        "trial",
        "pos",
        "anchor",
        "short",
        "scores",
        "target",
        "guess",
        "confidence",
        "valid",
        "match",
    )
    arrays = {
        k: np.asarray(v) for k, v in zip(cols, zip(*values, strict=True), strict=True)
    }
    np.savez(
        where,
        **arrays,
        seen=json.dumps(seen),
        draft_sha256=hashlib.sha256(Path("models/draft.npz").read_bytes()).hexdigest(),
    )
    return arrays, seen


def grid(x):
    measured = {}
    n = len(x["match"])
    for pass_index in range(x["match"].shape[1]):
        for cutoff in (0.15, 0.35, 0.52, 0.65, 0.8, 0.87, 0.94, 0.98):
            q = x["valid"][:, pass_index] & (x["confidence"][:, pass_index] >= cutoff)
            offered = np.cumprod(q, axis=1).sum(1)
            accept = np.minimum(x["match"][:, pass_index], offered)
            good = (accept == offered) & (accept > 0)
            measured[f"{pass_index + 1}_{cutoff}"] = {
                "steps": n,
                "offered": int(offered.sum()),
                "accept": int(accept.sum()),
                "multi": int(np.sum(offered > 1)),
                "calls": int(np.sum(offered > 0)),
                "good": int(good.sum()),
                "precision": round(float(accept.sum() / max(1, offered.sum())), 4),
            }
    return measured


def policy_savings(proposed, matched, baseline, costs, probe=0.0):
    n = np.minimum(matched, proposed)
    return (1 + n) * baseline - np.take(costs, proposed) - probe


def measure(candidates):
    print("unique positions", len(candidates["trial"]), flush=True)
    summary = grid(candidates)
    for k, r in summary.items():
        print(k, r["offered"], r["accept"], r["precision"], r["multi"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--end", type=int, default=64)
    a = p.parse_args()
    tic = time.perf_counter()
    data, seen = extract(a.root, a.start, a.end, a.out)
    measure(data)
    print("time", round(time.perf_counter() - tic, 2), flush=True)
