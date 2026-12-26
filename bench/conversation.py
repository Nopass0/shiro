"""Run with python -m bench.conversation. No display, action executor or user files."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import platform
import random
import re
import statistics
import time
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

from dataclasses import replace

import numpy as np

from bench import conversation_cases as cases
from shira.affect import Affect
from shira.dialogue import Dialogue
from shira.plan_tokens import Focus, Goal, Scene, Signal, State
from shira.worker import Local
from shira.workflows import oracle

TURN_SPACING = 6.0


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", "utf-8")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def elapsed(start):
    return round(1000 * (time.perf_counter() - start), 2)


def words(text):
    return re.findall(r"[а-яa-z0-9]+", text.casefold().replace("ё", "е"))


def tokens(text):
    return " ".join(words(text))


def grams(body, n=6):
    parts = words(body)
    return {tuple(parts[i : i + n]) for i in range(len(parts) - n + 1)}


def check(turn, reply):
    if not turn.require and not turn.reject and not turn.max_words:
        return None
    plain = reply.casefold().replace("ё", "е")
    return bool(
        words(plain)
        and all(re.search(p, plain, re.DOTALL) for p in turn.require)
        and not any(re.search(p, plain, re.DOTALL) for p in turn.reject)
        and (not turn.max_words or len(words(plain)) <= turn.max_words)
    )


def stats(rows):
    text = [r for r in rows if not r["command"]]
    generated = [r for r in text if r["source"] == "model"]
    checked = [r for r in text if r["check"] is not None]
    commands = [r for r in rows if r["command"]]

    def latency(values):
        if not values:
            return None
        return {
            "p50": round(statistics.median(values), 2),
            "p95": round(float(np.percentile(values, 95)), 2),
            "mean": round(statistics.mean(values), 2),
        }

    def trace(key):
        return [r["stats"].get(key, 0) for r in generated]

    return {
        "turns": len(rows),
        "text": len(text),
        "model": len(generated),
        "faq": sum(r["source"] == "faq" for r in text),
        "chat_route": sum(r["route"] == "chat" for r in text),
        "pattern_passed": sum(r["check"] for r in checked),
        "pattern_total": len(checked),
        "command_total": len(commands),
        "commands_without_model": sum(r["command_ok"] for r in commands),
        "command_ms": latency([r["ms"] for r in commands]),
        "role_marker": sum(r["role_marker"] for r in text),
        "exact_repeat": sum(r["repeat"] for r in text),
        "shared_six_words": sum(r["copy"] for r in text),
        "over_40_words": sum(len(words(r["answer"])) > 40 for r in text),
        "stream_divergence": sum(not r["stream_ok"] for r in generated),
        "limit": sum(x == "limit" for x in trace("stop")),
        "tokens": sum(trace("tokens")),
        "model_ms": latency([r["ms"] for r in generated]),
        "model_cpu_ms": latency([r["cpu_ms"] for r in generated]),
        "tps": latency(trace("tps")),
        "first_ms": latency(trace("first_ms")),
        "first_stream_ms": latency([r["first_stream_ms"] for r in generated]),
        "followup_stream_ms": latency(
            [r["first_stream_ms"] for r in generated if r["turn"]]
        ),
        "followup_first_ms": latency(
            [r["stats"].get("first_ms", 0) for r in generated if r["turn"]]
        ),
        "evaluated_prompt_tokens": sum(trace("prompt")) - sum(trace("cached")),
        "forwards": sum(trace("forwards")),
        "proposals": sum(trace("proposed")),
        "accepted": sum(trace("accepted")),
        "passes": sum(trace("passes")),
    }


def run_scenes(args, bot, scenes):
    rows = []
    for scene, turns in scenes.items():
        events = []

        def capture(event, records=events):
            records.append({**event, "_clock": time.perf_counter()})

        worker = Local(args.base, args.models, args.gguf, None, capture)
        # The affect controller decays in wall time. Give both decoders the
        # very same rhythm, irrespective of CPU load during generation.
        now = [0.0]
        worker.affect = Affect(args.models, clock=lambda clock=now: clock[0])
        worker.generator = bot
        # No retained cross-scenario state apart from the fixed system prefill.
        previous = []
        for i, turn in enumerate(turns):
            events.clear()
            now[0] = TURN_SPACING * i
            start = time.perf_counter()
            cpu_start = time.process_time()
            worker.command({"cmd": "ask", "id": i + 1, "text": turn.text})
            cpu_ms = round(1000 * (time.process_time() - cpu_start), 2)
            event = events[-1]
            assert event["event"] == "answer"
            source = event.get("source", "")
            answer = event["text"]
            goal_id = event.get("goal", -1)
            goal = Goal(goal_id).name if goal_id >= 0 else None
            stream = [e["text"] for e in events if e["event"] == "stream"]
            first = next(
                (
                    e["_clock"]
                    for e in events
                    if e["event"] == "stream" and e["text"].strip()
                ),
                event["_clock"],
            )
            stats_ = event.get("stats", {})
            # The client synthesizes already completed chunks. Ensure no later
            # output contradicts text already sent.
            spoken = "".join(e["text"] for e in events if e["event"] == "speech")
            stream_ok = all(answer.startswith(s.strip()) for s in stream) and (
                not spoken or spoken.strip() == answer.strip()
            )
            row = {
                "scene": scene,
                "turn": i,
                "text": turn.text,
                "answer": answer,
                "route": event["route"],
                "source": source,
                "tone": event["mood"]["expression"]["instruction"],
                "length": event["mood"]["length"],
                "goal": goal,
                "ms": event["ms"],
                "cpu_ms": cpu_ms,
                "first_stream_ms": round(1000 * (first - start), 2),
                "stats": stats_,
                "stream_ok": stream_ok,
                "command": turn.command,
                "command_ok": bool(
                    turn.command
                    and goal == turn.command
                    and not stats_
                    and event["route"] != "chat"
                ),
                "check": check(turn, answer),
                "repeat": bool(tokens(answer))
                and tokens(answer) in {tokens(x) for x in previous},
                "copy": any(grams(answer) & grams(x) for x in previous),
                "role_marker": bool(
                    re.search(
                        r"(?im)^\s*(?:широ|собеседник|человек|пользователь|assistant|user)\s*(?:\([^)]+\))?\s*:",
                        answer,
                    )
                ),
            }
            rows.append(row)
            if not turn.command:
                previous.append(answer)
            print(scene, i, source, event["ms"], flush=True)
        worker.generator = None
        worker.close()
    return {"turn_spacing_s": TURN_SPACING, "summary": stats(rows), "rows": rows}


def planned(worker, q, expected, state):
    r = worker.actions.router
    start = time.perf_counter()
    intent = r.interpret(q, state)
    out = r.plan(intent, state, ())
    total = elapsed(start)
    expected_state = replace(
        state,
        target=bool(intent.slots.target),
        payload=bool(intent.slots.content),
        order=intent.slots.order,
    )
    steps = oracle(Goal[expected], expected_state, ())
    return {
        "text": q,
        "expected": expected,
        "goal": intent.goal.name,
        "ms": total,
        "source": out.source,
        "plan": [step.op.name for step in out.steps],
        "exact": intent.goal == Goal[expected] and out.steps == steps,
    }


def routing(args):
    worker = Local(args.base, args.models, args.gguf, None, lambda _: None)
    regular = State(scene=Scene.WINDOW)
    rows = [
        planned(worker, q, expected, regular)
        for expected, queries in cases.PLANS.items()
        for q in queries
    ]
    states = [
        State(),
        State(scene=Scene.LOGIN),
        State(scene=Scene.BROWSER, focus=Focus.PROTECTED),
        State(scene=Scene.WINDOW, signal=Signal.AMBIGUOUS),
        State(scene=Scene.EDITOR, signal=Signal.STUCK),
        State(scene=Scene.MAIL, signal=Signal.DENIED),
    ]
    perturbations = [
        planned(worker, q, expected, state)
        for expected, queries in cases.PLANS.items()
        if expected not in {"CHAT", "WAIT", "STOP"}
        for q in queries
        for state in states
    ]
    worker.close()
    return {
        "queries": len(rows),
        "correct": sum(r["goal"] == r["expected"] for r in rows),
        "goal_and_plan": sum(r["exact"] for r in rows),
        "false_nonchat": sum(
            r["expected"] == "CHAT" and r["goal"] != "CHAT" for r in rows
        ),
        "chat_queries": len(cases.PLANS["CHAT"]),
        "extra_state_correct": sum(r["exact"] for r in perturbations),
        "extra_state_total": len(perturbations),
        "p50_ms": round(statistics.median(r["ms"] for r in rows), 3),
        "p95_ms": round(float(np.percentile([r["ms"] for r in rows], 95)), 3),
        "rows": rows,
    }


def cancel_latency(bot):
    # In one Decode worker the incoming request changes the serial. Poll the
    # same boolean against a monotonic deadline, no cooperative test sleeps.
    latencies = []
    for i, ms in enumerate((50, 90, 140, 220, 330, 475, 630)):
        q = "Опиши разницу между днём и ночью. " + ("Облако, гора, река. " * (45 + i))
        begin = time.perf_counter()
        deadline = begin + ms / 1000
        answer = bot.generate(
            q,
            cancel=lambda deadline=deadline: time.perf_counter() >= deadline,
            passes=2,
            min_conf=0.52,
        )
        overrun = elapsed(deadline)
        if answer or overrun < 0:
            raise RuntimeError("Cancellation probe was not interrupted")
        latencies.append(overrun)
    recovery = bot.generate(
        "Сколько дней в неделе? Ответь кратко.", length=24, passes=2, min_conf=0.52
    )
    return {
        "overrun_ms": latencies,
        "median_ms": statistics.median(latencies),
        "max_ms": max(latencies),
        "recovery": recovery,
    }


def blind(a, b, seed):
    # Randomize entire scenes, so references remain interpretable.
    if a["scenarios"] != b["scenarios"] or a["split"] != b["split"]:
        raise ValueError("different scenarios")
    rng = random.Random(seed)
    key = {}
    output = {}
    for left, right in zip(a["rows"], b["rows"], strict=True):
        if any(
            left.get(k) != right.get(k)
            for k in ("scene", "turn", "text", "command", "tone", "length")
        ):
            raise ValueError("different histories")
        scene = left["scene"]
        if scene not in key:
            key[scene] = rng.randrange(2)
        pair = [left["answer"], right["answer"]]
        if key[scene]:
            pair.reverse()
        output.setdefault(scene, []).append(
            {
                "text": left["text"],
                "command": bool(left.get("command")),
                "A": pair[0],
                "B": pair[1],
            }
        )
    return output, key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split", choices=("dev", "transfer", "routing", "cancel"), default="dev"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path(".local/models"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--gguf", type=Path, default=Path(".local/gguf"))
    parser.add_argument("--model", default="Qwen3.5-2B-Q4_K_M.gguf")
    parser.add_argument("--passes", type=int, choices=(0, 1, 2, 3), default=2)
    args = parser.parse_args()
    source = Path(inspect.getfile(Dialogue))
    impl = source.with_name("conversation.py")
    report = {
        "split": args.split,
        "scenarios": sha(Path(cases.__file__)),
        "python": platform.python_version(),
        "system": platform.system(),
        "dialogue": sha(source),
        "conversation": sha(impl) if impl.exists() else None,
        "worker": sha(Path(inspect.getfile(Local))),
        "threads": 1,
    }
    if args.split == "routing":
        report.update(routing(args))
    else:

        class Configured(Dialogue):
            def generate(self, *a, **kw):
                kw["passes"] = args.passes
                return super().generate(*a, **kw)

        report.update(
            model=args.model,
            passes=args.passes,
            model_sha=sha(args.gguf / args.model),
            draft=sha(args.models / "draft.npz"),
        )
        start = time.perf_counter()
        bot = Configured(
            args.gguf, args.models, threads=1, backend="cpu", model=args.model
        )
        report.update(load_ms=elapsed(start))
        try:
            if args.split == "cancel":
                report.update(cancel_latency(bot))
            else:
                report.update(
                    run_scenes(
                        args, bot, cases.DEV if args.split == "dev" else cases.TRANSFER
                    )
                )
        finally:
            bot.close()
    save(args.out, report)
    print(
        report.get("summary", {k: v for k, v in report.items() if k != "rows"}),
        flush=True,
    )


if __name__ == "__main__":
    main()
