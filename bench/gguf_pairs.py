"""Blind scene-level review for the offline GGUF comparison.

Prepare once. Give only pairs.json and a copy of marks.json to each reader.
A 2 is a grounded natural answer satisfying the request and conversation,
a 1 is partially useful, awkward or adds unnecessary material, and a 0
misses the main task, invents facts or contradicts the established context.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import string
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from bench import gguf_cases as cases
from bench import gguf_dialogue as lab
from bench.gguf_sources import SOURCES

BASE = "shiro2"
PRACTICAL = {
    "points_over_baseline": 4.2,
    "net_scene_wins": 2,
    "max_median_followup_first_ratio": 1.25,
    "max_median_cpu_ratio": 1.35,
    "max_p95_wall_ratio": 1.50,
    "max_peak_process_bytes": 4_000_000_000,
    "max_gguf_bytes": 2_600_000_000,
}


def read(path):
    return json.loads(path.read_text("utf8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", "utf8")


def load(folder, names):
    reports = {}
    cases_hash = lab.digest(cases.__file__)
    code_hash = lab.digest(lab.__file__)
    for name in names:
        if name not in SOURCES or name in reports:
            raise ValueError("Unknown or duplicate lab key")
        report = read(folder / (name + ".json"))
        expected = {
            "source": asdict(SOURCES[name]),
            "case_sha256": cases_hash,
            "runner_sha256": code_hash,
            "threads": 1,
            "context": cases.CONTEXT,
            "max_tokens": cases.LIMIT,
            "draft_passes": 0,
            "greedy": True,
            "use_extra_bufts": False,
        }
        if any(report[k] != v for k, v in expected.items()):
            raise ValueError("Unexpected model fingerprint or settings for " + name)
        ordered = [
            (scene, i, msg)
            for scene, turns in cases.SCENES.items()
            for i, msg in enumerate(turns)
        ]
        previous = defaultdict(set)
        for (scene, i, msg), r in zip(ordered, report["rows"], strict=True):
            text = r["answer"]
            norm = " ".join(lab.words(text))
            if (
                (scene, i, msg.text) != (r["scene"], r["turn"], r["text"])
                or r["criterion"] != lab.criterion(msg, text)
                or r["repeat"] != (bool(norm) and norm in previous[scene])
            ):
                raise ValueError("Unexpected scene or check for " + name)
            previous[scene].add(norm)
        if report["summary"] != lab.summarize(report["rows"]):
            raise ValueError("Inconsistent summary for " + name)
        reports[name] = report
    if BASE not in reports or len(reports) < 2:
        raise ValueError("Include baseline and an alternative")
    return reports


def make_pairs(reports, rng):
    order, pairs, marks = {}, {}, {}
    start = 0
    for scene, turns in cases.SCENES.items():
        labels = list(reports)
        rng.shuffle(labels)
        names = dict(zip(string.ascii_uppercase[: len(labels)], labels, strict=True))
        order[scene] = names
        answers = {
            letter: [
                r["answer"] for r in reports[key]["rows"][start : start + len(turns)]
            ]
            for letter, key in names.items()
        }
        pairs[scene] = {"questions": [m.text for m in turns], "answers": answers}
        marks[scene] = {k: [None] * len(turns) for k in names}
        start += len(turns)
    return order, pairs, marks


def prepare(folder, review, names):
    reports = load(folder, names)
    order, pairs, marks = make_pairs(reports, random.SystemRandom())
    review.mkdir(exist_ok=False)
    write(review / "pairs.json", pairs)
    write(review / "marks.json", marks)
    write(
        review / "order.json",
        {
            "digests": {k: lab.digest(folder / (k + ".json")) for k in reports},
            "review": lab.digest(review / "pairs.json"),
            "order": order,
        },
    )


def unmask(marks, order):
    if marks.keys() != cases.SCENES.keys() or marks.keys() != order.keys():
        raise ValueError("Missing scene")
    out = defaultdict(dict)
    for scene, turns in cases.SCENES.items():
        if marks[scene].keys() != order[scene].keys():
            raise ValueError("Missing answer")
        for letter, values in marks[scene].items():
            if (
                not isinstance(values, list)
                or len(values) != len(turns)
                or not all(type(x) is int and 0 <= x <= 2 for x in values)
            ):
                raise ValueError(
                    f"Expected {len(turns)} integer ratings 0..2 for {scene}/{letter}"
                )
            out[order[scene][letter]][scene] = values
    return dict(out)


def scenarios(values, name):
    return {
        s: [statistics.mean(v[name][s][i] for v in values) for i in range(len(turns))]
        for s, turns in cases.SCENES.items()
    }


def compare(report, reference, scores, baseline):
    s, b = report["summary"], reference["summary"]
    scene_points = {scene: sum(v) for scene, v in scores.items()}
    difference = {k: v - sum(baseline[k]) for k, v in scene_points.items()}
    gained = sum(difference.values())
    won = sum(x > 0 for x in difference.values())
    lost = sum(x < 0 for x in difference.values())
    ratios = {
        k: s[k] / b[k] if s[k] is not None and b[k] else None
        for k in ("followup_first_ms", "p50_cpu_ms", "p95_ms")
    }
    quality = (
        gained >= PRACTICAL["points_over_baseline"]
        and won - lost >= PRACTICAL["net_scene_wins"]
    )
    performance = (
        report["peak_process_bytes"] is not None
        and report["peak_process_bytes"] <= PRACTICAL["max_peak_process_bytes"]
        and report["source"]["size"] <= PRACTICAL["max_gguf_bytes"]
        and s["model_answers"] == s["turns"]
        and s["control"] == 0
        and all(
            ratios[k] is not None and ratios[k] <= PRACTICAL[r]
            for k, r in [
                ("followup_first_ms", "max_median_followup_first_ratio"),
                ("p50_cpu_ms", "max_median_cpu_ratio"),
                ("p95_ms", "max_p95_wall_ratio"),
            ]
        )
    )
    return {
        "points": sum(scene_points.values()),
        "per_scene": scene_points,
        "gain": gained,
        "won": won,
        "lost": lost,
        "tied": len(scores) - won - lost,
        "relative_time": {
            k: round(x, 4) if x is not None else None for k, x in ratios.items()
        },
        "clears_quality_threshold": quality,
        "clears_performance_threshold": performance,
        "clears_both_thresholds": quality and performance,
    }


def score(folder, review, files):
    if not files or len(set(files)) != len(files):
        raise ValueError("Specify distinct ratings files")
    key = read(review / "order.json")
    reports = load(folder, key["digests"])
    if lab.digest(review / "pairs.json") != key["review"] or any(
        lab.digest(folder / (k + ".json")) != v for k, v in key["digests"].items()
    ):
        raise ValueError("Review material changed")
    pairs = read(review / "pairs.json")
    start = 0
    for scene, turns in cases.SCENES.items():
        end = start + len(turns)
        order = key["order"][scene]
        if sorted(order.values()) != sorted(reports) or pairs[scene] != {
            "questions": [m.text for m in turns],
            "answers": {
                letter: [r["answer"] for r in reports[k]["rows"][start:end]]
                for letter, k in order.items()
            },
        }:
            raise ValueError("Key does not match transcript")
        start = end
    values = [unmask(read(path), key["order"]) for path in files]
    baseline = scenarios(values, BASE)
    results = {}
    for name, report in reports.items():
        results[name] = compare(
            report, reports[BASE], scenarios(values, name), baseline
        )
        results[name]["reader_totals"] = [
            sum(map(sum, v[name].values())) for v in values
        ]
    return {
        "base": BASE,
        "maximum": 2 * start,
        "criteria": PRACTICAL,
        "order": key,
        "ratings_by_key": values,
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="job", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("folder", type=Path)
    p.add_argument("review", type=Path)
    p.add_argument("names", nargs="+", choices=SOURCES)
    p = commands.add_parser("score")
    p.add_argument("folder", type=Path)
    p.add_argument("review", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("ratings", type=Path, nargs="+")
    args = parser.parse_args()
    if args.job == "prepare":
        prepare(args.folder, args.review, args.names)
    else:
        write(args.out, score(args.folder, args.review, args.ratings))


if __name__ == "__main__":
    main()
