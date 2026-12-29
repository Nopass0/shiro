"""Compare fixed CTC gates, including repeated requests, before client replay."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from bench.race_calibrate import samples, sha, stats
from shira.race_ear import RaceEar, intent
from shira.race_gate import verify


def test(model, folder):
    counts = []
    cost = []
    rejected = []
    wrong = []
    for file, kind, true, raw, lp in samples(folder):
        base = intent(raw) if lp is not None else -1
        hint = None
        if lp is not None:
            t = time.perf_counter_ns()
            hint = verify(model, raw, lp if len(lp) <= 120 else None)
            cost.append(time.perf_counter_ns() - t)
        if hint == 9:
            rejected.append([file, kind, true, raw])
        choice = (-1 if hint == 9 else hint) if hint is not None else base
        if choice >= 0 and choice != true:
            wrong.append([file, kind, choice, "raw" if hint is None else "rescored"])
        counts.append(
            (kind, true, base, choice, hint if hint is not None and hint != 9 else -1)
        )
    print(
        folder.name,
        stats(counts),
        "rejected",
        len(rejected),
        "wrong",
        len(wrong),
        flush=True,
    )
    return {
        "source": folder.name,
        "n": len(counts),
        "tape": sha(folder / "tape.npz"),
        "counts": stats(counts),
        "incorrect": wrong,
        "repeat": rejected,
        "ms_p50_p95_max": (np.percentile(cost, [50, 95, 100]) / 1.0e6)
        .round(3)
        .tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--weights", type=Path, default=Path("models/race_ear.npz"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--names", nargs="+", default=["denis", "dmitri", "natasha", "fleurs"]
    )
    a = ap.parse_args()
    net = RaceEar(a.weights)
    report = {
        "sha256": sha(a.weights),
        "code": {p: sha(Path("shira", p)) for p in ("race_gate.py", "race_ear.py")},
        "sets": [test(net, a.root / k) for k in a.names],
    }
    a.out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
