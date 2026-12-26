"""Extract only user text or evaluate the independent extra conversation cases."""

from __future__ import annotations

import argparse
from pathlib import Path

from bench import grounded_extra_cases
from bench.conversation import check, save, sha
from bench.conversation_pairs import read


def user_turns():
    return [
        [turn.text for turn in dialog]
        for dialog in grounded_extra_cases.SCENES.values()
    ]


def evaluate(report):
    rows = iter(report["rows"])
    checks = []
    for i, (scene, dialog) in enumerate(grounded_extra_cases.SCENES.items(), 1):
        for k, turn in enumerate(dialog):
            row = next(rows, None)
            if (
                not row
                or row["text"] != turn.text
                or row["turn"] != k
                or row["scene"] != f"scene-{i:02d}"
                or row["command"]
                or turn.command
            ):
                raise ValueError("The transcript does not match the frozen dialogue")
            passed = check(turn, row["answer"])
            if passed is not None:
                passed = bool(passed and row["route"] == "chat" and row["stream_ok"])
            checks.append({"scene": scene, "turn": k, "passed": passed})
    if next(rows, None) is not None:
        raise ValueError("Extra turn in the transcript")
    scored = [r["passed"] for r in checks if r["passed"] is not None]
    return {"passed": sum(scored), "checked": len(scored), "rows": checks}


def compare(before, after):
    left, right = read(before), read(after)
    for k in ["cases", "model", "draft", "passes", "threads", "turn_spacing_s"]:
        if left[k] != right[k]:
            raise ValueError(f"Different {k}")
    for k in ["goals", "episodes", "affect", "memory", "llama", "draft", "dialogue"]:
        if left["sources"][k] != right["sources"][k]:
            raise ValueError(f"Different {k}")
    return {
        "cases_sha256": sha(Path(grounded_extra_cases.__file__)),
        "before_sha256": sha(before),
        "after_sha256": sha(after),
        "before": evaluate(left),
        "after": evaluate(right),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--before", type=Path)
    p.add_argument("--after", type=Path)
    args = p.parse_args()
    if bool(args.before) != bool(args.after):
        p.error("Supply both transcripts or neither")
    save(args.out, compare(args.before, args.after) if args.before else user_turns())


if __name__ == "__main__":
    main()
