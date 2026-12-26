"""Evaluate clock arithmetic, visible evidence and role consistency through Local."""

from __future__ import annotations

import argparse
import inspect
import json
import statistics
import time
from pathlib import Path

from bench import conversation
from bench import grounded_cases as cases
from bench.conversation_cases import Turn


def summarize(rows, scripted):
    counts = {}
    previous = {}
    for row in rows:
        pair = row["scene"], row["turn"]
        if scripted and pair in cases.REPEATS | cases.NOVEL:
            prev = previous.get(row["scene"], "")
            same = bool(row["answer"]) and row["answer"] == prev
            if pair in cases.REPEATS:
                row["check"] = same
            elif pair in cases.NOVEL:
                row["check"] = row["check"] and not same
        previous[row["scene"]] = row["answer"]
        if row["check"] is not None:
            row["check"] = row["check"] and row["route"] == "chat" and row["stream_ok"]
        key = row["source"] or row["route"]
        counts[key] = counts.get(key, 0) + 1
    checks = [r["check"] for r in rows if r["check"] is not None]
    return {
        "turns": len(rows),
        "passed": sum(checks),
        "checked": len(checks),
        "sources": counts,
        "median_wall_ms": round(statistics.median(r["ms"] for r in rows), 2),
        "mean_wall_ms": round(statistics.mean(r["ms"] for r in rows), 2),
        "median_cpu_ms": round(statistics.median(r["cpu_ms"] for r in rows), 2),
        "cpu_seconds": round(sum(r["cpu_ms"] for r in rows) / 1000, 3),
        "stream_errors": sum(not r["stream_ok"] for r in rows),
        "nonchat": sum(r["route"] != "chat" for r in rows),
    }


def get_scenes(path):
    if path is None:
        return cases.SCENES
    items = json.loads(path.read_text("utf8"))
    if not isinstance(items, list) or not 1 <= len(items) <= 128:
        raise ValueError("Expected a short list of fictional conversations")
    result = {}
    for i, scene in enumerate(items):
        if (
            not isinstance(scene, list)
            or not 1 <= len(scene) <= 10
            or not all(isinstance(t, str) and 1 <= len(t) <= 4096 for t in scene)
        ):
            raise ValueError("Expected short scripts with text turns only")
        result[f"scene-{i + 1:02d}"] = [Turn(t) for t in scene]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scripts", type=Path)
    parser.add_argument("--base", type=Path, default=Path(".local/models"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--gguf", type=Path, default=Path(".local/gguf"))
    args = parser.parse_args()
    scenes = get_scenes(args.scripts)
    code = Path(inspect.getfile(conversation.Local)).parent
    sources = [
        "worker",
        "router",
        "goals",
        "dialogue",
        "conversation",
        "affect",
        "llama",
        "draft",
        "episodes",
        "memory",
    ]
    sources.extend(p.stem for p in sorted(code.glob("grounding*.py")))
    report = {
        "cases": conversation.sha(args.scripts or Path(cases.__file__)),
        "sources": {name: conversation.sha(code / (name + ".py")) for name in sources},
        "model": conversation.sha(args.gguf / "Qwen3.5-2B-Q4_K_M.gguf"),
        "draft": conversation.sha(args.models / "draft.npz"),
        "threads": 1,
        "passes": 2,
    }
    begin = time.perf_counter()
    bot = conversation.Dialogue(args.gguf, args.models, threads=1, backend="cpu")
    report["load_ms"] = conversation.elapsed(begin)
    try:
        run = conversation.run_scenes(args, bot, scenes)
    finally:
        bot.close()
    report["turn_spacing_s"] = run["turn_spacing_s"]
    report["rows"] = run["rows"]
    report["summary"] = summarize(run["rows"], args.scripts is None)
    conversation.save(args.out, report)
    print(report["summary"], flush=True)


if __name__ == "__main__":
    main()
