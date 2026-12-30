"""Freeze all answers before reading query labels. No official eval payloads.

Use --part simulated for a four-way speed/quality probe of the new cascade
alone. Published tasks compare three passes to the exact same guesses with a
fourth chance on abstentions only. The CPU watchdog is deliberately generous
for measuring completeness on shared test hosts. Client latency is separate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tarfile
import time
from pathlib import Path

import numpy as np

from bench import arc_external
from bench.arc_route_pairs import make
from scripts import arc_data
from shira import arc, arc_flow, arc_route

V2 = Path("data/raw/arc/v2.tar.gz")
REV = "f3283f727488ad98fe575ea6a5ac981e4a188e49"
SHA = "179681bc01d55810ee0e90d2717ef04b8d130496541c4853479a8d6fffa4b975"
PREFIX = f"ARC-AGI-2-{REV}/data/training/"
PARTS = ("simulated", "train", "dev", "concept", "transfer")
MODES = ("before", "fixed", "neural", "two", "fixed_two")


def external(path=V2):
    """New ARC-AGI-2 *training* tasks with disjoint IDs and checked inputs."""
    with path.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != SHA:
            raise ValueError("ARC-AGI-2 archive signature")
    arc_data._trusted(arc_data.ARCHIVE)
    with tarfile.open(arc_data.ARCHIVE, "r:gz") as t:
        ids = {
            Path(e.name).stem
            for e in t
            if re.fullmatch(
                re.escape(arc_data.ROOT)
                + r"data/(training|evaluation)/[a-f0-9]{8}\.json",
                e.name,
            )
        }
    if len(ids) != 800:
        raise ValueError("V1 ids")
    known = {
        arc_external._key(t)
        for split in ("train", "dev")
        for t in arc_data.load(split).values()
    }
    rows = []
    with tarfile.open(path, "r:gz") as t:
        entries = [
            e
            for e in t
            if e.isfile()
            and re.fullmatch(re.escape(PREFIX) + r"[a-f0-9]{8}\.json", e.name)
        ]
        if (
            len(entries) != 1000
            or sum(Path(e.name).stem not in ids for e in entries) != 233
        ):
            raise ValueError("V2 ids")
        for e in entries:
            if Path(e.name).stem in ids:
                continue
            if not 1 <= e.size <= 128 * 1024:
                raise ValueError("V2 size")
            task = json.loads(arc_data._read(t, e))
            key = arc_external._key(task)
            if key not in known:
                rows.append(task)
                known.add(key)
    return rows


def synthetic():
    rows = []
    for i in range(100):
        for k in range(8):
            demos, (q, y) = make(2, k, i)
            rows.append(
                {
                    "train": [
                        {"input": x.tolist(), "output": v.tolist()} for x, v in demos
                    ],
                    "test": [{"input": q.tolist(), "output": y.tolist()}],
                    "group": k,
                }
            )
    return rows


def data(part):
    if part == "transfer":
        return external()
    if part == "concept":
        return arc_external.dataset(arc_external.ARCHIVE)
    if part == "simulated":
        return synthetic()
    return list(arc_data.load(part).values())


def attempt(train, grid, mode, ranker, route):
    t = time.thread_time_ns()
    s = arc._Search(
        *arc._validated(train, grid), time.perf_counter() + 10, lambda: False
    )
    selected = None
    order = []
    if mode == "before":
        candidates = s.run()
        if not s.complete:
            raise TimeoutError("baseline")
    else:
        if mode in ("neural", "two"):
            order = route.order(s)
        else:
            order = list(range(8)) if s.same else [8]
        if mode in ("two", "fixed_two"):
            order = order[:2]
        selected = arc_flow.explore(s, order)
        candidates = list(s.found.values())
    predictions = [h.output.tolist() for h in arc._rank(s, candidates, ranker)[:3]]
    return {
        "guesses": predictions,
        "cost": (time.thread_time_ns() - t) * 1e-6,
        "checked": s.checked,
        "match": selected,
        "order": order,
    }


def evaluate(rows, simulated, ranker, route):
    locked = []
    for i, t in enumerate(rows):
        group = []
        for j, q in enumerate(t["test"]):
            before = (
                None
                if simulated
                else attempt(t["train"], q["input"], "before", ranker, route)
            )
            rec = {"before": before}
            if not before or not before["guesses"]:
                # Rotate timing order across trials to spread warm-up bias.
                modes = MODES[1:]
                a = ((i // 8 if simulated else i) + j) % len(modes)
                for mode in modes[a:] + modes[:a]:
                    rec[mode] = attempt(t["train"], q["input"], mode, ranker, route)
            group.append(rec)
        locked.append(group)
        if (i + 1) % 100 == 0:
            print(i + 1, len(rows), flush=True)
    return locked


def stats(a):
    if not a:
        return None
    return dict(
        zip(
            ("mean", "p50", "p95", "max"),
            [
                round(float(t), 4)
                for t in (np.mean(a), *np.percentile(a, [50, 95, 100]))
            ],
            strict=True,
        )
    )


def score(rows, locked, simulated):
    report = {
        "tasks": len(rows),
        "questions": sum(map(len, locked)),
        "attempted_fourth": sum("neural" in rec for group in locked for rec in group),
        "signature": hashlib.sha256(
            b"".join(arc_external._key(t) for t in rows)
        ).hexdigest(),
    }
    if simulated:
        pos = [
            rec["neural"]["order"].index(t["group"]) + 1
            for t, group in zip(rows, locked, strict=True)
            for rec in group
        ]
        report["prediction"] = {
            "top1": pos.count(1),
            "top2": sum(p <= 2 for p in pos),
            "average": sum(pos) / len(pos),
        }
    for mode in MODES[int(simulated) :]:
        ranks = []
        only = []
        total = []
        checked = []
        sha = hashlib.sha256()
        extra = []
        hist = {}
        for t, group in zip(rows, locked, strict=True):
            task = []
            for q, rec in zip(t["test"], group, strict=True):
                b = rec["before"]
                m = rec.get(mode, b)
                got = m["guesses"]
                sha.update(json.dumps(got, separators=(",", ":")).encode("ascii"))
                rank = (
                    0
                    if not got
                    else (got.index(q["output"]) + 1 if q["output"] in got else 4)
                )
                task.append(rank)
                total.append((b["cost"] if b else 0) + (m["cost"] if m is not b else 0))
                if m is not b:
                    only.append(m["cost"])
                    checked.append(m["checked"])
                    if got:
                        extra.append(rank)
                        tag = (*arc_route.NAMES, "compress")[m["match"]]
                        val = hist.setdefault(tag, [0, 0])
                        val[int(rank != 1)] += 1
            ranks.append(task)
        all_ranks = [r for group in ranks for r in group]
        report[mode] = {
            "tasks_top1": sum(all(r == 1 for r in g) for g in ranks),
            "tasks_top3": sum(all(1 <= r <= 3 for r in g) for g in ranks),
            "answers_top1": all_ranks.count(1),
            "answers_top3": sum(1 <= r <= 3 for r in all_ranks),
            "abstained": all_ranks.count(0),
            "wrong_first": sum(r >= 2 for r in all_ranks),
            "extra_first": extra.count(1),
            "extra_wrong": len(extra) - extra.count(1),
            "added_by_group_correct_wrong": hist,
            "cpu_ms": stats(total),
            "extra_cpu_ms": stats(only),
            "extra_programs": stats(checked),
            "guesses_digest": sha.hexdigest(),
        }
    return report


def benchmark(part, models=Path("models")):
    ranker = arc._load_ranker(models)
    route = arc_route.Route.read(models)
    if ranker is None or route is None:
        raise ValueError("Missing released weights")
    rows = data(part)
    sim = part == "simulated"
    report = score(rows, evaluate(rows, sim, ranker, route), sim)
    report.update(
        split=part,
        route_sha=arc_route.PIN,
        archives={"v1": arc_data.DIGEST, "v2": SHA, "concept": arc_external.DIGEST},
        clock="thread_time_ns, single CPU, no timeouts allowed, fourth pass includes independent validation. Simulated bypasses earlier passes.",
    )
    for m in MODES[int(sim) :]:
        r = report[m]
        print(
            part,
            m,
            r["tasks_top1"],
            r["answers_top1"],
            r["wrong_first"],
            r["extra_cpu_ms"],
            flush=True,
        )
    return report


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--part", choices=PARTS, required=True)
    p.add_argument("--dest", type=Path, default=Path("reports"))
    a = p.parse_args()
    report = benchmark(a.part)
    a.dest.mkdir(parents=True, exist_ok=True)
    (a.dest / ("arc_flow_" + a.part + ".json")).write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
