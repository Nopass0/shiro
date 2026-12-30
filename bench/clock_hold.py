"""Check direct token plans on split-disjoint queries. Does not send any input."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from shira.goals import order_of, query_ids
from shira.plan_data import states
from shira.plan_tokens import Goal, Order, State, encode_steps, events
from shira.planner import Planner
from shira.router import Router
from shira.semantic import Meaning
from shira.workflows import oracle

SOURCE = Path("bench/plan_hold.tsv")
PIN = "b16525381821ea83158685075732f9aa406e64f367dc855fb4978e415ecd6172"


def holdout():
    raw = SOURCE.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == PIN
    rows = [
        (Goal[g], text)
        for line in raw.decode().splitlines()
        for g, labels in [line.split("\t")]
        for text in labels.split("|")
    ]
    keys = {np.asarray(query_ids(q), "<i8").tobytes() for _, q in rows}
    assert len(keys) == len(rows) and Counter(g for g, _ in rows) == {
        k: 5 for k in Goal
    }
    return rows, keys


def overlap(keys):
    seen = {}
    report = {}
    for part in ("train", "validation", "test"):
        with np.load(f"data/cache/plans_{part}.npz", allow_pickle=False) as f:
            tokens = f["arr_0"].astype("<i8", copy=False)
        items = [q.tobytes() for q in tokens]
        ids = set(items)
        info = {
            "rows": len(tokens),
            "unique": len(ids),
            "held_overlap": len(keys & ids),
        }
        assert not info["held_overlap"]
        for previous, values in seen.items():
            info[previous + "_unique_overlap"] = len(ids & values)
            info[previous + "_rows_overlap"] = sum(q in values for q in items)
        report[part] = info
        seen[part] = ids
    return report


def build(rows):
    # Never expose a correct goal when testing the request classifier.
    # States are a separate synthetic stress test, not five independent
    # additional samples. All comparisons use the exact same six states.
    rng = random.Random(901718)
    data = []
    for goal, q in rows:
        for _ in range(6):
            state, hist = states(rng, goal)
            order = order_of(q) if goal != Goal.NEXT else rng.choice(list(Order))
            s = replace(state, order=order)
            data.append(
                (
                    query_ids(q),
                    s.encode(),
                    events(hist),
                    int(goal),
                    encode_steps(oracle(goal, s, hist)),
                )
            )
    return tuple(np.asarray(a, dtype=np.int64) for a in zip(*data, strict=True))


def direct(net, tasks):
    q, s, h, g, t = tasks
    p = net.infer(q, s, h)
    ok = p.goals.argmax(-1) == g
    match = (p.pairs == t).all(-1)
    live = np.pad((t[:, :-1, 0] != 0), ((0, 0), (1, 0)), constant_values=True)
    exact = (match | ~live).all(-1)
    good = (ok & exact).reshape(-1, 6)
    return {
        "joint": int(good.sum()),
        "complete_queries": int(good.all(-1).sum()),
        "plans": int(exact.sum()),
        "goals": int(ok.sum()),
        "correct_of_six": good.sum(-1).tolist(),
    }


def real_goal(r, rows):
    state = State()
    results = []
    for target, q in rows:
        _, p, s, v, _, _ = r.scores(q, state, ())
        results.append(
            [
                int(target),
                int(p.argmax()),
                int(s.argmax()),
                int(v.argmax()),
                int(r.interpret(q, state, ()).goal),
            ]
        )
    a = np.asarray(results)
    return {
        "count": len(rows),
        "correct": dict(
            zip(
                ("direct", "semantic", "vote", "with_rules"),
                (a[:, 1:] == a[:, :1]).sum(0).tolist(),
                strict=True,
            )
        ),
        "predictions": results,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path("runs/relay"))
    ap.add_argument("--out", type=Path, default=Path("runs/relay/holdout.json"))
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--base", type=Path, default=Path(".local/models"))
    ap.add_argument("variants", nargs="*")
    a = ap.parse_args()
    rows, keys = holdout()
    summary = {
        "query_sha256": PIN,
        "overlap": overlap(keys),
        "cases": len(rows) * 6,
        "results": {},
    }
    sets = build(rows)
    sem = Meaning(a.base)
    host = Router(a.models, sem, request=False)
    for name in ["shipped", *a.variants]:
        root = a.models if name == "shipped" else a.runs / name
        p = root / "planner.npz"
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if name != "shipped":
            assert digest == json.loads((root / "planner.json").read_text())["sha256"]
        if name == "adam-313" and digest == summary["results"]["shipped"]["sha256"]:
            summary["results"][name] = summary["results"]["shipped"]
            continue
        host.model = Planner(p)
        result = {
            "sha256": digest,
            "idle": real_goal(host, rows),
            "contexts": direct(host.model, sets),
        }
        summary["results"][name] = result
        print(
            name,
            result["idle"]["correct"],
            "context",
            result["contexts"]["joint"],
            flush=True,
        )
    a.out.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
