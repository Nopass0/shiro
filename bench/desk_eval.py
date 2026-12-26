"""Score next-step accuracy and actual saved files separately on novel workspaces."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

from bench.deskwork import trajectory
from shira.deskwork import Deskwork
from shira.work_policy import WorkPolicy


def elapsed(start):
    return (time.perf_counter() - start) * 1000


def quantile(times):
    if not times:
        return []
    return np.round(np.quantile(times, [0.5, 0.95, 0.99]), 4).tolist()


def evaluate(model, n, wordings):
    policy = WorkPolicy(model)
    report = {}
    for wording in wordings:
        ok = exact = low = missing = bad = total = 0
        categories = Counter()
        waits = []
        for j in range(n):
            scene = 4 * (j % 6) + 3
            path = trajectory(
                scene,
                731200 + j + wording * 10000,
                24 + (117 * j) % 1977,
                wording=wording,
            )
            whole = True
            policy.reset()
            for state, key in path:
                start = time.perf_counter()
                suggestion = policy.suggest(state)
                waits.append(elapsed(start))
                total += 1
                if not suggestion:
                    missing += 1
                    whole = False
                    categories[key.split(".")[1]] += 1
                else:
                    match = suggestion["candidate"] == key
                    if not match:
                        categories[key.split(".")[1]] += 1
                    high = suggestion["confidence"] >= 0.65
                    low += not high
                    ok += int(match)
                    bad += int(not match and high)
                    whole = whole and match and high
            exact += int(whole)
        report[str(wording)] = {
            "steps": total,
            "correct": ok,
            "sessions": n,
            "exact_and_accepted": exact,
            "below_gate": low,
            "missing": missing,
            "accepted_wrong": bad,
            "wrong_or_missing": dict(categories),
            "recommendation_ms_p50_p95_p99": quantile(waits),
        }
        print(wording, report[str(wording)], flush=True)
    return report


def one(model, root, scene, seed, rows, wording, reopen=False, keep=False):
    agent = WorkPolicy(model)
    start = time.perf_counter()
    session = Deskwork.create(root, scene, seed, rows, wording=wording)
    init = elapsed(start)
    start = time.perf_counter()
    steps = []
    waits = []
    for _ in range(60):
        view = session.observe()
        if not view["ok"] or view["status"] != "active":
            break
        t = time.perf_counter()
        next_item = agent.suggest(view)
        waits.append(elapsed(t))
        if not next_item or next_item["confidence"] < 0.65:
            break
        k = next_item["candidate"]
        result = session.step(k, revision=view["revision"])
        steps.append([k, next_item["confidence"]])
        if not result["ok"]:
            break
        if reopen and len(steps) == 13:
            path = session.path
            session.pause()
            session = Deskwork.open(path)
            agent.reset()
            session.resume()
    end = elapsed(start)
    view = session.observe()
    checked = Deskwork.open(session.path).check()
    success = bool(checked["ok"] and view["status"] == "done")
    record = {
        "scenario": view["scenario"],
        "seed": seed,
        "rows": rows,
        "wording": wording,
        "steps": len(steps),
        "status": view["status"],
        "reopen_at_13": reopen,
        "success": success,
        "grade_ok": sum(bool(c["ok"]) for c in checked["checks"]),
        "grade_n": len(checked["checks"]),
        "generation_ms": round(init, 2),
        "elapsed_ms": round(end, 2),
        "failed_checks": [c["id"] for c in checked["checks"] if not c["ok"]],
        "recommend_ms_p50_p95_p99": quantile(waits),
    }
    if keep:
        record.update({"path": str(session.path), "trace": steps})
    return record


def actual(model, n, wordings):
    records = []
    for wording in wordings:
        for j in range(n):
            scene = 4 * (j % 6) + 3
            seed = 952300 + j + wording * 10000
            rows = (24, 240, 520, 2000, 96, 340)[(j + j // 6) % 6]
            with tempfile.TemporaryDirectory() as d:
                r = one(model, Path(d), scene, seed, rows, wording, j % 2 == 0)
            records.append(r)
            if not r["success"] or j % 6 == 5:
                print(
                    "disk",
                    wording,
                    j + 1,
                    r["steps"],
                    r["elapsed_ms"],
                    r["grade_ok"],
                    r["success"],
                    flush=True,
                )
    return {
        "success": sum(r["success"] for r in records),
        "sessions": len(records),
        "records": records,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("models/desk.npz"))
    p.add_argument("--out", type=Path, default=Path("reports/desk_eval.json"))
    p.add_argument("--wording", type=int, nargs="+", default=[0, 1, 2, 3])
    p.add_argument("--traces", type=int, default=144)
    p.add_argument("--disk", type=int, default=12)
    a = p.parse_args()
    report = {"model": hashlib.sha256(a.model.read_bytes()).hexdigest()}
    if a.traces:
        report["trace"] = evaluate(a.model, a.traces, a.wording)
        a.out.write_text(json.dumps(report, indent=2) + "\n")
    if a.disk:
        report["disk"] = actual(a.model, a.disk, a.wording)
    a.out.write_text(json.dumps(report, indent=2) + "\n")
