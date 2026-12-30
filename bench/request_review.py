"""Exercise the shipped goal, step and action paths on controlled inputs.

All windows are in-memory descriptions. No system input is ever generated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import time
from collections import Counter
from pathlib import Path

import numpy as np

from bench.clock_hold import build
from bench.command_sets import FILES, cases, initial
from bench.request_negatives import controls, info
from shira.actions import Actions
from shira.goals import order_of
from shira.memory import Memory
from shira.plan_tokens import Goal as G
from shira.plan_tokens import Scene, State
from shira.router import Router, normalized


def pct(ns):
    a = np.array(ns, dtype=np.float64)
    return {
        "n": len(ns),
        "median_us": round(statistics.median(ns) / 1e3, 3),
        "p95_us": round(float(np.quantile(a, 0.95, method="higher")) / 1e3, 3),
        "max_us": round(float(a.max()) / 1e3, 3),
    }


def evaluate(model, rows, legacy=False):
    right = []
    predictions = []
    confidence = []
    parameters = []
    for goal, command in rows:
        st = (
            State(
                scene=Scene.WINDOW, order=order_of(command), target=True, payload=True
            )
            if legacy
            else initial(goal)
        )
        x = model.interpret(command, st)
        y = x.goal
        right.append(y == goal)
        predictions.append(int(y))
        confidence.append(round(x.score, 5))
        p = x.slots
        parameters.append(
            [bool(p.target), bool(p.content), bool(p.shortcut), int(p.order)]
        )
    g = np.array([int(z[0]) for z in rows])
    pred = np.array(predictions)
    good = g == pred
    metrics = {
        "correct": sum(right),
        "n": len(rows),
        "miss": int(((~good) & (pred == 0)).sum()),
        "wrong_goal": int((~good & (pred != 0) & (g != 0)).sum()),
        "chat_to_other": int((~good & (g == 0)).sum()),
    }
    report = {
        "metrics": metrics,
        "predicted": predictions,
        "confidence": confidence,
        "slot_flags": parameters,
    }
    if not legacy:
        _, s, h, goals, target = build(rows)
        given = np.repeat(pred, 6)
        ids, _ = model.stepper.predict(given, s, h)
        active = np.pad(target[:, :-1, 0] != 0, ((0, 0), (1, 0)), constant_values=True)
        ok = ((ids == target).all(-1) | ~active).all(-1)
        report["joint"] = int(((given == goals) & ok).sum())
        report["expected_contexts"] = len(goals)
        report["failed_steps_given_goal"] = int((~ok & (given == goals)).sum())
        report["idle_resume"] = [
            int(model.interpret(cmd, State()).goal) for k, cmd in rows if k == G.NEXT
        ]
    return report


def action_controls(service, groups):
    from shira.language import Element

    mock = {
        "win": {
            "pid": 471,
            "app": "form.exe",
            "handle": 42,
            "title": "Локальный тест",
            "rect": [10, 20, 910, 700],
            "class": "Example",
        },
        "protected": False,
        "focus": "none",
        "via": "UI Automation",
        "nodes": [
            Element(t, "button", (0.07 + 0.18 * j, 0.13, 0.22 + 0.18 * j, 0.2)).json()
            for j, t in enumerate(("Раздел", "Далее", "Вверх", "Имя"))
        ],
    }
    service.cancel()
    sanity = service.begin("Нажми кнопку «Раздел»", mock)
    if sanity.get("action", {}).get("label") != "Раздел":
        raise AssertionError(sanity)
    records = {}
    for group, texts in groups.items():
        routes = Counter()
        proposals = 0
        mutations = 0
        nonchat = Counter()
        for text in texts:
            service.cancel()
            result = service.begin(text, mock)
            action = result.get("action")
            proposals += int(bool(action))
            mutations += int(bool(result.get("note")))
            if service.last_intent and service.last_intent.goal != G.CHAT:
                nonchat[service.last_intent.goal.name] += 1
            routes[result.get("route", "?")] += 1
        records[group] = {
            "n": len(texts),
            "proposal": proposals,
            "notes": mutations,
            "other_goals": dict(nonchat),
            "routes": dict(routes),
        }
    service.cancel()
    return records


def measured(legacy, current, rows):
    times = {k: [] for k in ("encode", "heads", "legacy", "current", "numeric_plan")}
    rng = np.random.default_rng(8866)
    for i, j in enumerate(rng.permutation(len(rows)).tolist() * 2):
        g, q = rows[j]
        st = initial(g)
        queries = [("current", current), ("legacy", legacy)]
        if i % 2:
            queries.reverse()
        for k, router in queries:
            t = time.perf_counter_ns()
            item = router.interpret(q, st)
            elapsed = time.perf_counter_ns() - t
            if i >= 5:
                times[k].append(elapsed)
            if k == "current":
                start = time.perf_counter_ns()
                current.plan(item, st, ())
                step = time.perf_counter_ns() - start
                text = normalized(q)
                start = time.perf_counter_ns()
                v = current.semantic.encode([text])[0]
                duration = time.perf_counter_ns() - start
                start = time.perf_counter_ns()
                for net in current.requests:
                    net.forward(item.query, v)
                extra = time.perf_counter_ns() - start
                if i >= 5:
                    times["encode"].append(duration)
                    times["heads"].append(extra)
                    times["numeric_plan"].append(step)
    return {k: pct(v) for k, v in times.items()}


def main(args):
    memory = Memory()
    service = Actions(args.models, args.base, memory)
    current = service.router
    legacy = Router(args.models, current.semantic, request=False)
    if not current.requests:
        raise ValueError("install the complete local models first")
    held = cases()
    rows = held["hold"]
    original = []
    for s in Path("bench/commands.tsv").read_text(encoding="utf-8").splitlines():
        goal, names = s.split("\t")
        original.extend((G[goal], q) for q in names.split("|"))
    report = {
        "source_sha256": {key: v[1] for key, v in FILES.items()},
        "weights_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                args.models / "request_short.npz",
                args.models / "request_long.npz",
            )
        },
        "legacy90": evaluate(current, original, legacy=True),
        "platform": platform.platform(),
        "meaning_files": {
            name: (args.base / name).stat().st_size
            for name in (
                "ru_tokens.json",
                "ru_table.npy",
                "ru_scale.npy",
                "semantic.onnx",
            )
        },
        "limits": "Numeric contexts repeat each request six times. These are generated with the goal known to the simulator. Offline proposals never go to system APIs.",
        "comparisons": {},
    }
    if args.timing:
        report["time"] = measured(legacy, current, rows)
        print("timings", report["time"], flush=True)
    for sample in ["hold", "transfer", "controls"] if args.transfer else ["hold"]:
        output = {}
        data = held[sample]
        for name, model in (("base", legacy), ("gated", current)):
            outcome = evaluate(model, data, legacy=sample == "controls")
            print(
                sample,
                name,
                outcome["metrics"],
                "joint",
                outcome.get("joint"),
                flush=True,
            )
            output[name] = outcome
        report["comparisons"][sample] = output
    if args.actions:
        groups = controls()
        report["development_controls"] = info(groups)
        groups.pop("massive_unrelated")
        if args.transfer:
            groups["transfer"] = [q for _, q in held["controls"]]
        for key in ("games_hold", "games_transfer"):
            if key == "games_hold" or args.transfer:
                groups[key] = [q for _, q in held[key]]
        trials = action_controls(service, groups)
        report["controls_in_memory"] = trials
        for k, v in trials.items():
            print(k, v, flush=True)
    memory.close()
    args.out.write_text(json.dumps(report, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--base", type=Path, default=Path(".local/models"))
    ap.add_argument("--transfer", action="store_true")
    ap.add_argument("--actions", action="store_true")
    ap.add_argument("--timing", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("runs/relay/review.json"))
    main(ap.parse_args())
