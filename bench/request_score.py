"""Test the direct numeric request-to-goal-to-steps path. No actions are sent."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from bench.clock_hold import build
from bench.command_sets import cases, initial
from shira.goals import query_ids
from shira.plan_tokens import Goal, State
from shira.request_net import Request
from shira.router import Router, normalized
from shira.semantic import Meaning
from shira.stepper import Stepper


def metrics(rows, pred, stepper, task):
    ids = np.array([int(g) for g, _ in rows])
    ok = ids == pred
    good = pred != 0
    wanted = ids != 0
    info = {
        "right": int(ok.sum()),
        "correct_requests": int((ok & wanted).sum()),
        "wrong_action": int((~ok & wanted & good).sum()),
        "miss": int((~ok & ~good).sum()),
        "false_action": int((~wanted & good).sum()),
        "predicted": pred.tolist(),
    }
    if task is not None:
        _, states, events, goals, steps = task
        g = np.repeat(pred, 6)
        assert np.array_equal(goals, np.repeat(ids, 6))
        pairs = stepper.predict(g, states, events)[0]
        # Stepper never sees the text or the expected goal. Stop counting at
        # the first END, but require END and its reference too.
        active = np.pad(steps[:, :-1, 0] != 0, ((0, 0), (1, 0)), constant_values=True)
        exact = ((pairs == steps).all(-1) | ~active).all(-1)
        info.update(
            planner_exact=int(exact.sum()),
            joint=int(((g == goals) & exact).sum()),
            wrong_steps_given_right_goal=int(((g == goals) & ~exact).sum()),
        )
    return info


def run(a):
    groups = cases()
    which = (
        ("hold",)
        if not a.transfer
        else ("hold", "transfer", "controls", "games_hold", "games_transfer")
    )
    m = Meaning(a.base)
    router = Router(a.models, m, request=False)
    decoder = Stepper(a.models / "stepper.npz")
    pool = {}
    reports = {}
    for name in a.tags:
        path = a.root / name
        file = path / "request.npz"
        info = json.loads((path / "request.json").read_text())
        assert hashlib.sha256(file.read_bytes()).hexdigest() == info["sha256"]
        reports[name] = {
            k: info[k]
            for k in (
                "sha256",
                "weights",
                "selected_step",
                "validation",
                "optimizer_bytes",
            )
        }
        pool[name] = Request(file)
    report = {"models": reports, "sets": {}}
    for key in which:
        rows = groups[key]
        tags = [text for _, text in rows]
        tokens = np.array([query_ids(q) for q in tags], dtype=np.int64)
        embeddings = np.stack([m.encode([normalized(t)])[0] for t in tags])
        task = build(rows) if key in ("hold", "transfer") else None
        refs = []
        for goal, t in rows:
            state = initial(goal)
            _, p, s, v, _, _ = router.scores(t, state, ())
            refs.append(
                (
                    int(p.argmax()),
                    int(s.argmax()),
                    int(v.argmax()),
                    int(router.interpret(t, state).goal),
                )
            )
        refs = np.array(refs)
        result = {
            "count": len(rows),
            "requests": sum(g != Goal.CHAT for g, _ in rows),
            "shipped_resume_idle": [
                int(router.interpret(t, State()).goal)
                for g, t in rows
                if g == Goal.NEXT
            ],
        }
        maps = {}
        for i, k in enumerate(("planner", "semantic", "vote", "shipped")):
            maps[k] = metrics(rows, refs[:, i], decoder, task)
        for name, net in pool.items():
            p = net.forward(tokens, embeddings)
            rec = metrics(rows, p.argmax(-1), decoder, task)
            rec.update(conf=np.round(p.max(-1).astype(float), 4).tolist())
            maps[name] = rec
        result["scores"] = maps
        report["sets"][key] = result
        print(
            key,
            {
                k: (v["right"], v["false_action"], v["wrong_action"])
                for k, v in maps.items()
            },
            flush=True,
        )
    a.out.write_text(json.dumps(report, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path("runs/relay/request"))
    ap.add_argument("--base", type=Path, default=Path(".local/models"))
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--out", type=Path, default=Path("runs/relay/request_hold.json"))
    ap.add_argument("--transfer", action="store_true")
    ap.add_argument("tags", nargs="+")
    run(ap.parse_args())
