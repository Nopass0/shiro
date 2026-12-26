"""Single-core text-only evaluation with optional frozen synthetic challenge."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from bench.brief_cases import (
    CUTS,
    conflicts,
    ellipses,
    omissions,
    ordinary,
    public,
    variables,
)
from shira.brief import Brief
from shira.brief_model import TAGS

CHALLENGE = Path("data/brief_challenge.json")
SPLIT = Path("reports/brief_split.json")
TRANSFER = Path("data/brief_transfer.json")
TRANSFER_SPLIT = Path("reports/brief_transfer_split.json")


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def challenge(data=CHALLENGE, split=SPLIT):
    sealed = json.loads(split.read_text(encoding="utf8"))
    if sha(data) != sealed["sha256"]:
        raise ValueError("Challenge changed since split")
    challenge = json.loads(data.read_text(encoding="utf8"))
    if dict(Counter(r["goal"] for r in challenge["probes"])) != sealed["stages"]:
        raise ValueError("Challenge stage count")
    for index, spec in enumerate(challenge["probes"]):
        extra = spec.get("clarification", "")
        parameterized = "{" in spec["text"] + extra
        for p, s in challenge["names"] if parameterized else [("", "")]:
            row = dict(spec)
            row["family"] = index
            row["text"] = spec["text"].format(P=p, S=s)
            row["clarification"] = extra.format(P=p, S=s)
            if row["goal"] == "shift":
                row["values"] = variables(p, s, row.get("group"), row["end"])
            yield row


def compare(row, parsed):
    status, steps = parsed["status"], parsed["steps"]
    if parsed["params"].get("send") is not False:
        return "invalid"
    if status != "ready" and (parsed["end"] or steps or not parsed["question"]):
        return "invalid"
    task = row["goal"]
    if task in ("blocked", "ask"):
        if status == "ready":
            return "false_ready"
        if task == "blocked":
            return "exact"
        if status != "ask":
            return "no_question"
        if (
            row.get("slot")
            and row["slot"] not in parsed["missing"] + parsed["conflicts"]
        ):
            return "wrong_question"
        return "exact"
    if status != "ready":
        return "unresolved" if status == "ask" else "unsupported"
    if parsed["kind"] != task:
        return "wrong_kind"
    if task == "shift":
        if parsed["end"] not in CUTS:
            return "invalid"
        if parsed["end"] != row["end"]:
            return "overrun" if parsed["end"] > row["end"] else "early_stop"
        if parsed["vars"] != row["values"]:
            return "wrong_variables"
    elif task == "screen":
        if parsed["end"] or steps != row["steps"]:
            return "wrong_sequence"
        predicted = [
            cmd[k]
            for cmd in parsed["params"]["screen"]
            for k in ("target", "order", "content")
            if k in cmd
        ]
        if row["values"] != predicted:
            return "wrong_variables"
    else:
        raise ValueError("Unknown task")
    return "exact"


def evaluate(reader, rows):
    families = defaultdict(list)
    family_goal = {}
    outcomes, by_goal, timing = Counter(), defaultdict(Counter), []
    accepted, correct_accepted = 0, 0
    seen = 0
    missing = Counter()
    for index, row in enumerate(rows):
        start = time.process_time_ns()
        result = reader.parse(row["text"], clarification=row.get("clarification", ""))
        timing.append((time.process_time_ns() - start) / 1e6)
        outcome = compare(row, result)
        outcomes[outcome] += 1
        key = row.get("family", index)
        families[key].append(outcome == "exact")
        family_goal[key] = row["goal"]
        by_goal[row["goal"]][outcome] += 1
        if row["goal"] in ("shift", "screen") and outcome == "unresolved":
            missing.update(result["missing"] + result["conflicts"])
        if result["status"] == "ready":
            accepted += 1
            correct_accepted += int(outcome == "exact")
        seen += 1
    by_family = {
        goal: {
            "all_instances_exact": sum(
                all(ok) for key, ok in families.items() if family_goal[key] == goal
            ),
            "count": sum(v == goal for v in family_goal.values()),
        }
        for goal in sorted(by_goal)
    }
    return {
        "instances": seen,
        "exact": outcomes["exact"],
        "ready": accepted,
        "wrong_ready": accepted - correct_accepted,
        "all_instances_exact": sum(map(all, families.values())),
        "families": len(families),
        "outcomes": dict(outcomes),
        "by_goal": {key: dict(values) for key, values in by_goal.items()},
        "by_family": by_family,
        "unresolved_fields": dict(missing),
        "cpu_ms_median": round(statistics.median(timing), 4),
        "cpu_ms_p95": round(sorted(timing)[int(0.95 * (seen - 1))], 4),
    }


class Lexical:
    """Ablation. Preserve guards and literal matches but remove the learned veto."""

    @staticmethod
    def scores(_text):
        return dict.fromkeys(TAGS, 1.0)


def run(folder, held=False, transfer=False):
    from bench import brief_cases
    from shira import brief, brief_model, brief_screen, brief_shift, brief_slots

    scripts = [brief, brief_model, brief_screen, brief_shift, brief_slots, brief_cases]
    files = [Path(__file__), folder / "brief.npz", Path("data/sight_route.json")]
    files.extend(Path(m.__file__) for m in scripts)
    if transfer:
        files.extend([TRANSFER_SPLIT, TRANSFER])
        batches = {"transfer": lambda: challenge(TRANSFER, TRANSFER_SPLIT)}
        split = "Second challenge revisited after error analysis. Development evidence only. Every parameterized wording must pass for all names for template credit."
    elif held:
        files.extend([SPLIT, CHALLENGE])
        batches = {"challenge": challenge}
        split = (
            "First challenge revisited after error analysis. Development evidence only."
        )
    else:
        split = "Open development cases. No independent generalization claim."
        batches = {
            "office_web": public,
            "development": lambda: ordinary(20),
            "omissions": lambda: omissions(12),
            "conflicts": lambda: conflicts(12),
            "ellipses": ellipses,
        }
    start = time.process_time_ns()
    model = Brief(folder)
    load_ms = (time.process_time_ns() - start) / 1e6
    first = model.parse("Покажи поручение на смену.")
    assert first["status"] == "ready"
    result = {
        "scope": "Synthetic text only. No actions or image recognition. Closed cases must return no steps and no end. Ready cases require the exact endpoint, identity fields or complete ordered screen command slots.",
        "split": split,
        "method": "Warm CPU milliseconds per parse, one thread. The lexical ablation keeps every structural check and sets all learned cue scores to 1.",
        "sha256": {f.parent.name + "/" + f.name: sha(f) for f in files},
        "load_cpu_ms": round(load_ms, 4),
    }
    for mode in ("combined", "lexical"):
        if mode == "lexical":
            model.reader = Lexical()
        result[mode] = {}
        for batch, factory in batches.items():
            stats = evaluate(model, factory())
            result[mode][batch] = stats
            print(
                mode,
                batch,
                stats["exact"],
                stats["instances"],
                "wrong ready",
                stats["wrong_ready"],
                flush=True,
            )
    assert result["sha256"] == {f.parent.name + "/" + f.name: sha(f) for f in files}
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", type=Path, default=Path("models"))
    ap.add_argument("--report", type=Path, required=True)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--challenge", action="store_true")
    mode.add_argument("--transfer", action="store_true")
    mode.add_argument(
        "--all", action="store_true", help="Include both previously examined challenges"
    )
    args = ap.parse_args()
    if args.report.exists() or args.report.is_symlink():
        ap.error("choose a fresh report path")
    if args.all:
        value = {
            "development": run(args.models),
            "revisited": run(args.models, held=True),
            "transfer": run(args.models, transfer=True),
        }
    else:
        value = run(args.models, args.challenge, args.transfer)
    with args.report.open("x", encoding="utf8") as f:
        json.dump(value, f, indent=2, allow_nan=False, ensure_ascii=False)
        f.write("\n")


if __name__ == "__main__":
    main()
