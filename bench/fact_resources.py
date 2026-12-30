"""Process-isolated measurement of loading two memory networks after the router."""

from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path


def one(mode):
    import psutil

    from shira.recollect import Reader
    from shira.semantic import Meaning
    from shira.span_reader import Reader as Span

    base = Path(".local/models")
    models = Path("models")
    proc = psutil.Process()
    router = Meaning(base)
    example = "Встреча с Анной в пять."
    question = "Во сколько встреча с Анной?"
    router.encode([example])
    init = proc.memory_info().rss
    shared = mode != "separate"
    t = time.perf_counter_ns()
    a = Reader(base, models, shared=router if shared else None)
    u = time.perf_counter_ns()
    b = Span(
        base,
        models,
        filename="recollect_pair.onnx",
        short_context=a if shared else None,
    )
    net = a.read(example)
    hit = b.predict(question, example)
    end = time.perf_counter_ns()
    assert hit.quote(example) == "в пять" and net.value == "в пять"
    peak = proc.memory_info().rss
    delays = []
    for _ in range(40):
        start = time.perf_counter_ns()
        assert a.read(example) == net and b.predict(question, example) == hit
        delays.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "mode": mode,
        "extra_bytes": peak - init,
        "init_first": (u - t) / 1e6,
        "cold_dual_ms": (end - t) / 1e6,
        "warm_p50_ms": round(statistics.median(delays), 4),
        "warm_p95_ms": round(sorted(delays)[37], 4),
        "result": [net.value, hit.begin, hit.end, hit.score],
    }


def run(a):
    tasks = ["separate", "shared"] * a.reps
    random.Random(951).shuffle(tasks)
    log = []
    for mode in tasks:
        stamp = subprocess.check_output(
            [sys.executable, "-m", "bench.fact_resources", "--one", mode],
            env={
                **os.environ,
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            },
        )
        r = json.loads(stamp.decode("utf8"))
        assert not log or r["result"] == log[0]["result"]
        log.append(r)
        print(mode, round(r["cold_dual_ms"], 1), r["extra_bytes"], flush=True)
    out = {
        "definition": "Before is after the ordinary semantic router. After includes a forward pass of both extractors. RSS growth is sampled, not peak.",
        "runs": log,
    }
    for mode in ("separate", "shared"):
        out[mode] = {
            k: round(statistics.median(r[k] for r in log if r["mode"] == mode), 4)
            for k in (
                "extra_bytes",
                "init_first",
                "cold_dual_ms",
                "warm_p50_ms",
                "warm_p95_ms",
            )
        }
        print(out[mode])
    a.out.write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--one", choices=["shared", "separate"])
    p.add_argument("--reps", type=int, default=6)
    p.add_argument("--out", type=Path, default=Path("runs/recollect/resources.json"))
    a = p.parse_args()
    if a.one:
        print(json.dumps(one(a.one), ensure_ascii=True))
    else:
        run(a)
