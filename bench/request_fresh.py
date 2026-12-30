"""Read an independently authored, hash-pinned command set after freezing v2."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from bench.command_sets import cases, token_key
from bench.request_audit import differences
from bench.request_review import action_controls, evaluate, measured
from shira.actions import Actions
from shira.memory import Memory
from shira.plan_tokens import Goal
from shira.router import Router

PIN = "e7d23e9c9fa51134030a02a077d79dcf0fa13a384b13f27f716905e83a576720"


def load():
    raw = Path("bench/desk_fresh.tsv").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(raw).hexdigest() == PIN
    rows = [
        (Goal[k], q)
        for k, q in (line.split("\t") for line in raw.decode().splitlines())
    ]
    assert Counter(g for g, _ in rows) == {g: 3 if g else 80 for g in Goal}
    return rows


def audit(rows, seen):
    old = {
        token_key(t)
        for key in ("hold", "transfer", "controls")
        for _, t in cases()[key]
    }
    used = set()
    with np.load(seen, allow_pickle=False) as f:
        all_trained = {k.tobytes() for k in f["ids"].astype("<i8")}
    keep = []
    for i, (_, q) in enumerate(rows):
        token = token_key(q)
        if token not in used and token not in old and token not in all_trained:
            keep.append(i)
        used.add(token)
    return keep


def run(args):
    rows = load()
    hold = cases()
    mem = Memory()
    actions = Actions(args.models, args.base, mem)
    current = actions.router
    assert current.requests is not None
    baseline = Router(args.models, current.semantic, request=False)
    if args.disjoint:
        kept = audit(rows, args.disjoint)
    else:
        kept = list(range(len(rows)))
    selected = [rows[i] for i in kept]
    groups = {
        "new_all": rows,
        "new_unseen": selected,
        "development": hold["hold"],
        "previous_transfer": hold["transfer"],
        "previous_controls": hold["controls"],
    }
    report = {
        "sha256": PIN,
        "checked_overlap": bool(args.disjoint),
        "retained": kept,
        "models": {
            k: hashlib.sha256(
                (args.models / f"request_{k}.npz").read_bytes()
            ).hexdigest()
            for k in ("long", "short")
        },
        "groups": {},
    }
    results = {}
    for tag, items in groups.items():
        if tag == "new_unseen" and len(kept) == len(rows):
            report["groups"][tag] = report["groups"]["new_all"]
            continue
        versions = {}
        for k, model in [("base", baseline), ("live", current)]:
            base = evaluate(model, items)
            versions[k] = base
            print(tag, k, base["metrics"], "joint", base["joint"], flush=True)
        cmp = differences(
            items, versions["base"]["predicted"], versions["live"]["predicted"]
        )
        report["groups"][tag] = {
            "comparison": cmp,
            **{
                k: {
                    j: v[j]
                    for j in (
                        "metrics",
                        "joint",
                        "failed_steps_given_goal",
                        "idle_resume",
                    )
                }
                for k, v in versions.items()
            },
        }
        if tag == "new_all":
            results = versions
    if args.timing:
        report["latency"] = measured(baseline, current, rows)
        print("timings", report["latency"], flush=True)
    report["predictions"] = [
        [
            int(g),
            int(results["base"]["predicted"][i]),
            int(results["live"]["predicted"][i]),
        ]
        for i, (g, _) in enumerate(rows)
    ]
    checks = action_controls(
        actions,
        {
            "fresh": [s for g, s in rows if g == Goal.CHAT],
            "previous": [s for _, s in hold["controls"]],
        },
    )
    print("actions", checks, flush=True)
    report["action_controls"] = checks
    mem.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--base", type=Path, default=Path(".local/models"))
    ap.add_argument("--disjoint", type=Path)
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("runs/relay/independent.json"))
    run(ap.parse_args())
