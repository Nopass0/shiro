"""Audit word and parameter recovery, including archived NumPy runtime weights."""

import argparse
import json
import time
from pathlib import Path
from collections import Counter
import numpy as np

from bench.phrase_pairs import frames, parallel, split
from shira.phrasing import ACTS, SUBJECTS, Writer, surface


def check(folder, report):
    plans = list(frames())
    trace = json.loads((folder / "log.json").read_text())
    bins = split(plans, trace["config"].get("blocked", False))
    plain = trace["config"]["plain"]
    with np.load(folder / "phrasing.npz", allow_pickle=False) as z:
        net = Writer(z)
    res = dict(
        config=trace["config"],
        weights=trace["weights"],
        vocab=len(net.words),
        optimizer_bytes=trace["optimizer_bytes"],
        best=trace["best"],
        dev=[
            dict(step=row["step"], exact=[m["exact"] for m in row["dev"]])
            for row in trace["epochs"]
        ],
    )
    test = {}
    for steps in [1, 2, 3]:
        stats = Counter()
        causes = Counter()
        bad = []
        ticks = []
        for i, m in enumerate(plans):
            if bins[i] != 2:
                continue
            gold = parallel(m, not plain, net.shared)
            expected = surface(m, gold)
            start = time.perf_counter_ns()
            words, score = net.decode(m, steps)
            text = surface(m, words)
            ticks.append((time.perf_counter_ns() - start) / 1000)
            stats["n"] += 1
            stats["exact_slots"] += int(words == gold)
            stats["exact"] += int(text == expected)
            stats["n_diff"] += sum(a != b for a, b in zip(gold, words))
            stats["rejected"] += int(text is None or score < 0.9)
            stats["wrong_pass"] += int(
                text != expected and text is not None and score >= 0.9
            )
            if text != expected:
                causes[f"{ACTS[m.act]}.{SUBJECTS[m.topic]}"] += 1
                if len(bad) < 2:
                    bad.append([text, expected, round(score, 5)])
        test[steps] = dict(
            **stats,
            errors=dict(causes),
            examples=bad,
            latency_us=np.round(np.percentile(ticks, [50, 95]), 2).tolist(),
        )
        print(
            folder,
            steps,
            stats["exact"],
            stats["wrong_pass"],
            stats["rejected"],
            test[steps]["latency_us"],
            flush=True,
        )
    res["held"] = test
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("report", type=Path)
    p.add_argument("folders", type=Path, nargs="+")
    args = p.parse_args()
    out = dict(
        dataset="phrase_pairs_v1",
        protocol="Grouped cases held from training. One CPU thread. p50 and p95 in microseconds.",
        runs={},
    )
    for folder in args.folders:
        out["runs"][folder.name] = check(folder, args.report)
        args.report.write_text(
            json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
