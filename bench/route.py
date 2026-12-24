"""Independent queries written before the semantic routing experiment."""

import json
import time
from pathlib import Path

import numpy as np

from bench.seed_d3 import challenge
from shira.goals import order_of
from shira.plan_tokens import Goal, Scene, State
from shira.router import Router
from shira.semantic import Meaning


def main():
    r = Router(Path("models"), Meaning(Path(".local/models")))
    rows = []
    ms = []
    for expected, q in challenge():
        s = State(scene=Scene.WINDOW, order=order_of(q), target=True, payload=True)
        ids, fast, sem, comb, faq, v = r.scores(q, s, [])
        t = time.perf_counter()
        intent = r.interpret(q, s, ())
        ms.append(1000 * (time.perf_counter() - t))
        row = {
            "query": q,
            "expected": expected,
            "planner": Goal(fast.argmax()).name,
            "semantic": Goal(sem.argmax()).name,
            "vote": Goal(comb.argmax()).name,
            "guarded": intent.goal.name,
        }
        rows.append(row)
        if row["guarded"] != expected:
            print(row)
    log = dict(
        n=len(rows),
        p50_ms=np.median(ms),
        p95_ms=np.percentile(ms, 95),
        correct={
            k: sum(row[k] == row["expected"] for row in rows)
            for k in ("planner", "semantic", "vote", "guarded")
        },
    )
    print(log)
    Path("reports/router_challenge.json").write_text(
        json.dumps(dict(**log, examples=rows), indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    main()
