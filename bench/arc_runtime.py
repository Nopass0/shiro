"""Verify an ARC runtime using unlabeled requests and a separate local scorer."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np


def packets(tasks):
    return [
        {"ticket": i, "op": "solve", "train": train, "input": q}
        for i, (train, q) in enumerate(
            (
                (task["train"], question["input"])
                for task in tasks.values()
                for question in task["test"]
            ),
            1,
        )
    ]


def _digest(messages):
    return hashlib.sha256(
        json.dumps(messages, separators=(",", ":"), sort_keys=True).encode("utf8")
    ).hexdigest()


def run(messages, models):
    from shira.arc_task import ArcTask

    handler = ArcTask(models)
    if handler.solver.model is None:
        raise ValueError("ARC ranker missing")
    records = []
    for i, packet in enumerate(messages, 1):
        answer = handler.handle(packet)
        if not answer["ok"] or not answer["ranker"] or answer["ticket"] != i:
            raise RuntimeError("Invalid normal reply")
        if handler.handle(packet, lambda: True)["status"] != "cancelled":
            raise RuntimeError("Cancellation failed")
        if handler.handle(packet | {"output": [[0]]})["ok"]:
            raise RuntimeError("Accepted a query label")
        records.append(
            {
                "complete": answer["complete"],
                "ms": answer["elapsed_ms"],
                "guesses": [h["output"] for h in answer["hypotheses"]],
            }
        )
    return {
        "results": records,
        "requests_sha256": _digest(messages),
        "ranker_sha256": hashlib.sha256((models / "arc.npz").read_bytes()).hexdigest(),
        "runtime": platform.system(),
        "python": platform.python_version(),
        "numpy": np.__version__,
    }


def score(tasks, report):
    from scripts.arc_data import fingerprint

    messages = packets(tasks)
    records = report["results"]
    if len(records) != len(messages) or _digest(messages) != report["requests_sha256"]:
        raise ValueError("Reply file does not match the requests")
    groups = []
    i = 0
    for task in tasks.values():
        ranks = []
        for query in task["test"]:
            options = records[i]["guesses"]
            ranks.append(
                next((j for j, x in enumerate(options, 1) if x == query["output"]), 0)
            )
            i += 1
        groups.append(ranks)
    meta = {k: v for k, v in report.items() if k != "results"}
    meta.update(
        scope="ARC-AGI-1 fitting split via ArcTask.handle. No query labels or task IDs passed to the runtime.",
        task_digest=fingerprint(tasks),
        official_evaluation=False,
        questions=i,
        tasks=len(groups),
        cancellations=i,
        rejected_payloads_with_answer=i,
        ranker=True,
        abstained=sum(not row["guesses"] for row in records),
        timeouts=sum(not row["complete"] for row in records),
    )
    for k in (1, 2, 3):
        meta[f"top{k}"] = sum(all(0 < rank <= k for rank in group) for group in groups)
    meta["ms"] = {
        label: round(float(t), 3)
        for label, t in zip(
            ("p50", "p95", "max"),
            np.percentile([r["ms"] for r in records], [50, 95, 100]),
            strict=True,
        )
    }
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run", "score"))
    parser.add_argument("--work", type=Path, default=Path("runs/arc-runtime"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--wine", action="store_true", help="Label a Windows runtime test under Wine"
    )
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    source = args.work / "requests.json"
    replies = args.work / "replies.json"
    if args.phase == "run":
        result = run(json.loads(source.read_text("utf8")), args.models)
        if args.wine:
            if result["runtime"] != "Windows":
                parser.error("Wine mode requires a Windows interpreter")
            result["wine"] = True
        replies.write_text(json.dumps(result), "utf8")
        print("Verified", len(result["results"]), "requests")
        return
    from scripts.arc_data import load

    tasks = load("train")
    if args.phase == "prepare":
        source.write_text(json.dumps(packets(tasks)), "utf8")
        return
    report = score(tasks, json.loads(replies.read_text("utf8")))
    content = json.dumps(report, indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(content, "utf8")
    print(content, end="")


if __name__ == "__main__":
    if not __package__:
        # The embeddable Windows interpreter ignores PYTHONPATH by design.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
