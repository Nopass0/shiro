"""Audit exported test windows and compare reversible switches within each runner."""

import argparse
import json
import statistics
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path

from bench.lesson_movie import check

RUNS = (
    (52740119843, "73208ab", "9V74", "initial"),
    (52741546650, "be5ac3a", "7763", "empty-field"),
    (52742929142, "b07bb2e", "7763", "client,batch"),
    (52744267232, "31efca4", "9V45", "metadata_only"),
    (52745414742, "9861162", "9V74", "narrow"),
)


def stats(xs):
    us = sorted(xs)
    assert us and all(isinstance(x, int) and x >= 0 for x in us)
    return {
        "n": len(us),
        "p50": statistics.median(us),
        "p95": us[ceil(0.95 * len(us)) - 1],
        "max": us[-1],
    }


def timing(cases):
    events = [e for row in cases for e in row["actions"]]
    assert len(events) == 6 * len(cases)
    result = {
        "decision": stats(e["decision_us"] for e in events),
        "with_pipe": stats(e["with_pipe_us"] for e in events),
        "sum_per_form": stats(
            sum(e["perform_us"] + e["with_pipe_us"] for e in row["actions"])
            for row in cases
        ),
    }
    for i, key in enumerate(["click", "type"]):
        part = events[i::2]
        result[key] = stats(e["perform_us"] for e in part)
        if "trace_us" in part[0]:
            result[key + "_search"] = stats(
                sum(t for label, t in e["trace_us"] if label == "tree.search")
                for e in part
            )
    return result


def evaluate(folder, meta):
    number, head, cpu, features = meta
    data = check(folder)
    report = {
        "run": number,
        "commit": head,
        "epyc": cpu,
        "study": features,
        "independent_judge": [row["observed"] for row in data],
        "stops": [len(case["actions"]) for case in data[3:]],
        "primary_passes": timing(data[:3]),
    }
    if "," not in features and features in ("initial", "empty-field"):
        return report
    modes = defaultdict(list)
    labels = features.split(",")
    entries = json.loads((folder / "paired.json").read_text(encoding="utf-8"))
    keys = [tuple(row[x] for x in labels) for row in entries]
    assert len(entries) == (2 ** len(labels)) * 6
    assert all(isinstance(x, bool) for k in keys for x in k)
    assert keys == keys[::-1]
    for row, key in zip(entries, keys, strict=True):
        case = row["case"]
        i = case["test"]
        assert 0 <= i < 3
        base = data[i]
        for field in ("observed", "stop", "native_checks"):
            assert case[field] == base[field]
        for got, exp in zip(case["actions"], base["actions"], strict=True):
            assert got["step"] == exp["step"]
            assert got["network_goals"] and set(got["network_goals"]) == {3}
            assert got["source"] == "lesson"
            for name in ("op", "label", "proof", "arg"):
                assert got["proposal"][name] == exp["proposal"][name]
        modes["".join(str(int(v)) for v in key)].append(case)
    assert len(modes) == 2 ** len(labels)
    for cases in modes.values():
        assert Counter(c["test"] for c in cases) == {0: 2, 1: 2, 2: 2}
    report["within_runner"] = {k: timing(rows) for k, rows in modes.items()}
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "root", type=Path, help="contains lessons1 to lessons5, one artifact per folder"
    )
    ap.add_argument("-o", type=Path, default=Path("reports/lesson_windows.json"))
    args = ap.parse_args()
    result = {
        "units": "microseconds",
        "runner": "Windows Server 2025, EPYC, 4 logical processors",
        "scope": [
            "Within-run comparisons only, order reversed after first sweep.",
            "Only complete positive forms enter timing.",
            "sum_per_form sums pipe and perform. Excludes screenshots, approvals and pauses outside perform.",
            "initial excludes a separate wait and second inspection. Do not compare it to later versions.",
            "Stops are counts of actions proposed including a last rejected or incomplete action.",
        ],
        "experiments": [
            evaluate(args.root / f"lessons{i}", spec) for i, spec in enumerate(RUNS, 1)
        ],
    }
    args.o.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for exp in result["experiments"]:
        for name, row in exp.get("within_runner", {}).items():
            print(
                exp["study"],
                name,
                [row[k]["p50"] for k in ("click", "type", "sum_per_form")],
            )


if __name__ == "__main__":
    main()
