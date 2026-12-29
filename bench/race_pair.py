"""Paired latency check of the old padded CTC and the shared prefix tree."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from bench.race_calibrate import samples, sha
from shira.race_ear import RaceEar, evidence, intent


def decision(net, text, e):
    k = intent(text)
    if k >= 0:
        if k >= 4 and (e is None or e[0] != k or e[2][14] < 2.2 or e[2][1] < 2.2):
            return 9
        return k
    if e is None:
        return -1
    code, _, z = e
    if z[1] < 2 or z[3] > 0.40 or z[14] < 0.5 or z[0] > 24 or z[2] > 5:
        return -1
    if net.score(z) < net.arrays[-1][int(code >= 4)]:
        return -1
    return code


def ms(times):
    return (np.percentile(times, [50, 95, 99, 100]) / 1.0e6).round(4).tolist()


def match(net, folder):
    counts = 0
    timings = [[], []]
    mismatch = []
    choices = []
    drift = 0
    rank = 0
    for name, _, _, text, lp in samples(folder):
        if lp is None or len(lp) > 120 or 0 <= intent(text) < 4:
            choices.append((-1, -1))
            continue
        counts += 1
        out = [None, None]
        for fast in [True, False] if counts % 2 else [False, True]:
            start = time.perf_counter_ns()
            res = evidence(text, lp, shared=fast)
            end = time.perf_counter_ns()
            if res is not None:
                timings[int(fast)].append(end - start)
            out[int(fast)] = res
        votes = [decision(net, text, z) for z in out]
        choices.append(votes)
        if votes[0] != votes[1]:
            mismatch.append([name, *votes])
        if any(item is not None for item in out):
            assert all(z is not None for z in out)
            if out[0][:2] != out[1][:2]:
                rank += 1
            else:
                drift = max(drift, float(np.max(np.abs(out[0][2] - out[1][2]))))
    print(
        folder.name,
        counts,
        len(timings[1]),
        ms(timings[0]),
        ms(timings[1]),
        rank,
        len(mismatch),
        flush=True,
    )
    return {
        "source": folder.name,
        "tape": sha(folder / "tape.npz"),
        "total": len(choices),
        "eligible": counts,
        "scored": len(timings[1]),
        "baseline_ms": ms(timings[0]),
        "trie_ms": ms(timings[1]),
        "median_speedup": round(
            float(np.median(timings[0]) / np.median(timings[1])), 3
        ),
        "different_top": rank,
        "feature_linf": round(drift, 8),
        "different_votes": mismatch,
        "votes": [
            hashlib.sha256(x.tobytes()).hexdigest()
            for x in np.array(choices, np.int8).T
        ],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--weights", type=Path, default=Path("models/race_ear.npz"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--names", nargs="+", default=["denis", "dmitri", "natasha", "fleurs"]
    )
    a = ap.parse_args()
    net = RaceEar(a.weights)
    report = {
        "weights": sha(a.weights),
        "timing_percentiles": [50, 95, 99, 100],
        "sets": [match(net, a.root / n) for n in a.names],
    }
    a.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
