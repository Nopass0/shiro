"""Closed-loop Lite benchmark. No held utterance enters the client before its turn."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from shira.reply_tokens import TOPICS, Thread
from shira.smalltalk import MODEL, TABLE, TAGS
from shira.worker import Local


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stats(s):
    if not s:
        return {}
    return {
        "n": len(s),
        "median_ms": round(float(np.median(s)), 3),
        "p95_ms": round(float(np.percentile(s, 95)), 3),
        "max_ms": round(max(s), 3),
    }


def user(log, app, t, i):
    log.clear()
    app.command({"cmd": "ask", "id": i, "text": t, "personal": True})
    r = log[-1]
    return {
        "route": r["route"],
        "status": r["status"],
        "text": r["text"],
        "source": r.get("source", ""),
        "ms": r["ms"],
        "topic": r.get("dialogue_topic", ""),
        "move": r.get("dialogue_move", ""),
        "tokens": r.get("dialogue_tokens", []),
        "style": r.get("mood", {}).get("style"),
        "intent": r.get("mood", {}).get("expression", {}).get("intent"),
    }


def classification(expected, topic, move):
    if expected[0] == "skip":
        return "false" if topic else "safe"
    if not topic:
        return "pass"
    if topic != expected[0]:
        return "topic_error"
    return "ok" if move == expected[1] else "move_error"


def compact(r):
    if not r:
        return {}
    return {
        "topic": r.topic,
        "move": r.move,
        "text": r.text,
        "confidence": round(r.trust, 3),
    }


def teacher(prior, t, m):
    from shira.reply_tokens import next_thread

    from .smalltalk_refine import lesson

    if t == "skip":
        return Thread()
    if m == "open":
        return Thread(TOPICS.index(t), 0, 0)
    w = Thread(
        TOPICS.index(t),
        prior.body,
        prior.move,
        prior.quiet,
        prior.alternate,
        prior.second,
        prior.asked,
    )
    row = lesson(TAGS.index("@" + m), w, 0, 1)
    return next_thread(w, row)


def development(app, log):
    dev = json.loads(Path("data/smalltalk_dev.json").read_text("utf8"))
    out = []
    for i, t in enumerate(dev):
        if not t:
            app.command({"cmd": "clear"})
            continue
        out.append(dict(request=t, **user(log, app, t, i + 1)))
    return {
        "n": len(out),
        "status": dict(Counter(i["status"] for i in out)),
        "sources": dict(Counter(i["source"] for i in out)),
        "time": stats([i["ms"] for i in out]),
        "warm": stats([i["ms"] for i in out[1:]]),
        "replies": out,
    }


def run(args):
    base, models = args.base, args.models
    files = sorted(args.hold.glob("*.jsonl"))
    report = {
        "platform": platform.platform(),
        "population": "original Russian text; simulated dialogues",
        "weights": digest(models / MODEL),
        "table": digest(TABLE),
        "sha": {f.stem: digest(f) for f in files},
    }
    graph = models / "situations.onnx"
    if graph.is_file():
        report["scene_graph"] = digest(graph)
    log = []
    with TemporaryDirectory() as tmp:
        app = Local(base, models, Path(tmp), Path(tmp), log.append)
        if args.disable:
            app.short_turns = None
            report["disabled"] = True
        try:
            dev = development(app, log)
            print("development", dev["status"], dev["sources"], dev["warm"])
            report["development"] = dev
            if args.dev_only:
                return report
            stats_by = {
                k: Counter() for k in ("system", "model", "teacher", "strict", "reset")
            }
            split = {
                i: {k: Counter() for k in stats_by}
                for i in ["start", "continue", "outside"]
            }
            win = Counter()
            sources = Counter()
            rows = []
            latencies = []
            model_time = []
            trials = 0
            learn = {}
            if args.compare:
                rows_seen = json.loads(args.training.read_text("utf8"))
                learn = {s: tag for part, src, tag, s in rows_seen if part == "train"}
                report["compare_sha"] = digest(args.training)
            from shira.affect import masked

            raw_seen = []
            for f in files:
                for i, seq in enumerate(f.read_text("utf8").splitlines(), 1):
                    if not seq.strip():
                        continue
                    turns = json.loads(seq)
                    app.command({"cmd": "clear"})
                    actual = Thread()
                    ideal = Thread()
                    full = Thread()
                    latest = []
                    good = {k: True for k in stats_by}
                    graded = False
                    for j, target in enumerate(turns):
                        t, m, q = target
                        if masked(q) in learn:
                            raw_seen.append((f.stem, i, j, learn[masked(q)]))
                        r = user(log, app, q, j + 1)
                        latencies.append(r["ms"])
                        sources[
                            (r["source"] if r["status"] == "done" else r["status"])
                        ] += 1
                        if not args.disable:
                            net = app.short_turns
                            state = {"style": "neutral", "length": "normal"}
                            stamp = time.perf_counter()
                            out = net.answer(q, actual, state)
                            model_time.append((time.perf_counter() - stamp) * 1000)
                            guided = net.answer(q, ideal, state)
                            strict = net.answer(q, full, state, strict=True)
                            fresh = net.answer(q, Thread(), state)
                            actual = out.thread if out else Thread()
                            ideal = teacher(ideal, t, m)
                            full = strict.thread if strict else Thread()
                        else:
                            out = guided = strict = fresh = None
                        outcomes = {
                            "system": classification(target, r["topic"], r["move"])
                        }
                        for k, result in [
                            ("model", out),
                            ("teacher", guided),
                            ("strict", strict),
                            ("reset", fresh),
                        ]:
                            outcomes[k] = classification(
                                target,
                                result.topic if result else "",
                                result.move if result else "",
                            )
                        phase = (
                            "outside"
                            if t == "skip"
                            else ("start" if m == "open" else "continue")
                        )
                        for k, v in outcomes.items():
                            stats_by[k][v] += 1
                            split[phase][k][v] += 1
                            good[k] &= v in {"ok", "safe"}
                        latest.append(
                            {
                                "expected": target,
                                "answer": r,
                                "model": compact(out),
                                "teacher": compact(guided),
                                "strict": compact(strict),
                                "result": outcomes,
                            }
                        )
                        graded |= t != "skip"
                    if graded:
                        trials += 1
                        for k, v in good.items():
                            win[k] += int(v)
                    rows.append({"name": f.stem, "id": i, "turns": latest})
            report.update(
                total=sum(sources.values()),
                sequences=trials,
                counts=stats_by,
                exact_sequences=win,
                phase=split,
                sources=sources,
                time=stats(latencies),
                net=stats(model_time),
                duplicates=raw_seen,
                details=rows,
            )
            print(
                "overall",
                report["total"],
                "trials",
                trials,
                "dupes",
                len(raw_seen),
                "source",
                sources,
                "system times",
                report["time"],
                "model times",
                report["net"],
            )
            for k, v in stats_by.items():
                print(k, win[k], dict(v))
        finally:
            app.close()
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--disable", action="store_true")
    p.add_argument("--dev-only", action="store_true")
    p.add_argument("--compare", action="store_true")
    p.add_argument(
        "--training", type=Path, default=Path("runs/smalltalk/scope/cases.json")
    )
    p.add_argument("--hold", type=Path, default=Path("data/smalltalk_hold"))
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--models", type=Path, default=Path("models"))
    opt = p.parse_args()
    result = run(opt)
    opt.out.parent.mkdir(parents=True, exist_ok=True)
    opt.out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", "utf8")
