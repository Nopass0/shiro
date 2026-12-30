"""Same CPU thread and candidate bank, alternate first method per utterance."""

import argparse
import json
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench.one_rank import GRAPH, ROOT
from shira import one_value as bank
from shira.race_ear import edits as classic


def run(folder, out):
    net = bank.OneValue(Path("models/one_value.npz"), Path("models/slot_words.tsv"))
    frozen = json.loads(Path("reports/one_value.json").read_text())
    spans = [[], []]
    worker = [[], []]
    actual = 0
    typ = {}

    def process(raw, key, x):
        return net.suggest(raw, [key], x)

    revisions = [(classic, bank.stable_ctc), (bank.edits, bank.score_ctc)]
    same = 0
    for part in ("dev", "test", "fresh"):
        typ[part] = 0
        for i, mode, emitted, ok in frozen["sets"][part]["predictions"]:
            with np.load(folder / part / f"{i:05d}.npz", allow_pickle=False) as f:
                assert str(f["graph"]) == GRAPH
                _, marker, key, _, label, _ = json.loads(str(f["stamp"]))
                assert mode == marker
                x = list(f["scores"].astype("f").reshape(-1, 10, 35))
                raw = str(f["raw"])
            values = [None, None]
            for kind in (i % 2, 1 - i % 2):
                ed, ctc = revisions[kind]
                with (
                    patch.object(bank, "edits", ed),
                    patch.object(bank, "score_ctc", ctc),
                ):
                    start = time.perf_counter_ns()
                    cpu = time.thread_time_ns()
                    v = process(raw, key, x)
                    cpu = time.thread_time_ns() - cpu
                    duration = time.perf_counter_ns() - start
                values[kind] = v
                if raw:
                    worker[kind].append(cpu / 1e6)
                    spans[kind].append(duration / 1e6)
            assert values[0] == values[1], (part, i)
            same += 1
            v = values[1]
            assert (
                emitted == int(bool(v))
                and int(bool(v) and bank.fold(v["values"][0].lower()) == label) == ok
            )
            actual += int(bool(v))
            typ[part] += int(bool(v))
    stats = {
        "identical": same,
        "accepted": actual,
        "by_part": typ,
        "nonempty": len(spans[0]),
    }
    for key, times in (("thread_ms", worker), ("wall_ms", spans)):
        stats[key] = {
            k: np.percentile(x, [50, 95, 99, 100]).round(4).tolist()
            for k, x in zip(("original", "fast"), times, strict=True)
        }
        stats[key]["work_ratio"] = round(sum(times[1]) / sum(times[0]), 4)
        stats[key]["median_pair_ratio"] = round(
            statistics.median(v / u for v, u in zip(times[1], times[0], strict=True)), 4
        )
    print(stats)
    out.write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=ROOT)
    p.add_argument("--out", type=Path, default=Path("reports/one_speed.json"))
    a = p.parse_args()
    run(a.folder, a.out)
