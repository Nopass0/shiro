"""Измерить пользу отказа в закрытом сценарии, не исполняя сами команды."""

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np

from bench.office_omission_eval import cases as permutation
from bench.office_request_eval import cases as broad
from bench.office_spoken_eval import metric, prediction, requests
from shira import office_request as parser
from shira.office_unbound import classes, predicate, probability

MODES = ("without", "rule", "net", "either")


def assess(text, net, threshold):
    start = time.thread_time_ns()
    x = classes(text)
    rule = not predicate(x)
    p = probability(x, net)
    learned = p >= threshold
    elapsed = time.thread_time_ns() - start
    return [False, rule, learned, rule or learned], p, elapsed


def legacy(net, threshold):
    stats = {}
    times = []
    for key, source in (
        ("broad", broad()),
        ("permutations_dev", permutation("dev")),
        ("permutations_held", permutation("held")),
    ):
        counts = Counter()
        for _, text, target in source:
            if not target:
                continue
            flags, _, ns = assess(text, net, threshold)
            times.append(ns)
            counts["inputs"] += 1
            for mode, on in zip(MODES, flags, strict=True):
                counts[mode] += int(on)
        stats[key] = counts
    stats["cpu_ms"] = dict(
        zip(
            ("median", "p95"),
            np.round(np.percentile(times, [50, 95]) / 1e6, 4),
            strict=True,
        )
    )
    return stats


@patch("shira.office_unbound.complete", new=lambda _text, _weights: None)
def evaluate(split, source, net, threshold):
    """Сравнить варианты на выходе разметчика до подключения фильтра.

    Замена действует только внутри обработки размеченного JSONL без клиента.
    Новую проверку в рабочем приложении измеряет bench.office_followthrough.
    """
    rows = [json.loads(s) for s in source.read_text(encoding="utf8").splitlines()]
    planner = parser.load("models")
    keys = requests(split)
    summary = {}
    details = []
    times = []
    for i, (ref, case) in enumerate(zip(keys, rows, strict=True), 1):
        if any(case[k] != v for k, v in ref.items()):
            raise ValueError("Другая запись")
        sample = {
            "index": i,
            "pcm": case["sha256"],
            "text": case["text"],
            "heard": case["heard"],
            "completed": case["completed"],
        }
        for origin in ("text", "heard"):
            item = case[origin]
            counts = summary.setdefault(origin, {key: Counter() for key in MODES})
            before = (
                prediction(item, planner)
                if origin == "text" or case["completed"]
                else None
            )
            if before:
                flags, p, ns = assess(item, net, threshold)
                times.append(ns)
            else:
                flags = [False] * len(MODES)
                p = None
            for mode, block in zip(MODES, flags, strict=True):
                got = metric(ref["expected"], None if block else before)
                counts[mode][got] += 1
            sample[origin + "_decision"] = {
                "result": metric(ref["expected"], before),
                "rule_veto": flags[1],
                "probability": None if p is None else round(p, 6),
            }
        details.append(sample)
    return {
        "summary": summary,
        "guard_cpu_ms": dict(
            zip(
                ("median", "p95"),
                np.round(np.percentile(times, [50, 95]) / 1e6, 4),
                strict=True,
            )
        ),
        "details": details,
    }


def run(model, report, folder, splits):
    base = json.loads(report.read_bytes())
    if base["weights_sha256"] != hashlib.sha256(model.read_bytes()).hexdigest():
        raise ValueError("Граф не совпал")
    with np.load(model, allow_pickle=False) as f:
        net = dict(f.items())
    threshold = base["validation"]["chosen"]["threshold"]
    result = {
        "scope": "Same inputs for all vetoes. No plan is modified or executed. rule = previous action test, net = learned unknown-word classifier, either = union. Rejected = invalid was rejected. Clarified = valid but abstained. False_plan = accepted incomplete instruction.",
        "parameters": base["parameters"],
        "model_sha256": base["weights_sha256"],
        "threshold": threshold,
        "request_sha256": hashlib.sha256(
            Path(parser.__file__).read_bytes()
        ).hexdigest(),
        "existing_supported_vetoes": legacy(net, threshold),
    }
    for split in splits:
        prefix = "pair" if split in ("dev", "held") else "bound"
        result[split] = evaluate(
            split, folder / f"{prefix}-{split}-cl15.jsonl", net, threshold
        )
        print(split, json.dumps(result[split]["summary"], ensure_ascii=False))
    return result


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("model", type=Path)
    arg.add_argument("report", type=Path)
    arg.add_argument("folder", type=Path)
    arg.add_argument("--blind", action="store_true")
    arg.add_argument("--out", type=Path, required=True)
    args = arg.parse_args()
    splits = ["dev", "held", "check"]
    if args.blind:
        splits.append("blind")
    stats = run(args.model, args.report, args.folder, splits)
    print(stats["existing_supported_vetoes"])
    with args.out.open("x", encoding="utf8") as f:
        print(json.dumps(stats, ensure_ascii=False, indent=2), file=f)


if __name__ == "__main__":
    main()
