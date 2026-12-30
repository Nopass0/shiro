"""Audit the plan as a whole with controls that use the expected command
and the decoder independently. An abstention counts as a missed task."""

import argparse
import collections
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from shira.agenda import (
    ACT_NAMES,
    Instruction,
    Planner,
    Unclear,
    canonical,
    extract,
    parse_request,
)
from shira.phrase_input import Composer
from shira.phrasing import ACTS, EVENTS, SUBJECTS
from shira.semantic import Meaning


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(model, row, verbose=False):
    q = row["q"]
    lines = row["lines"]
    expect = row["expected"]
    ins = Instruction(
        canonical(row["key"]).replace("ё", "е"), row["topic"], row["act"], {}
    )
    assert ins.topic in EVENTS and ins.act in ACT_NAMES[1:]
    assert expect is None or type(expect) == int and 0 <= expect < 1440
    out = {}
    begin = time.perf_counter_ns()
    try:
        msg, source = model.plan(q, lines)
        body = model.render(msg)
        correct = (
            msg.clock == expect
            and ACTS[msg.act] == ins.act
            and SUBJECTS[msg.topic] == ins.topic
        )
        answer = "correct" if correct else "spurious" if expect is None else "wrong"
        out["choice"] = [ACTS[msg.act], SUBJECTS[msg.topic], msg.clock, source.row]
        out["draft"] = body
    except Unclear as e:
        answer = "miss" if expect is not None else "blocked"
        out["reason"] = str(e)
    out["ms"] = round((time.perf_counter_ns() - begin) * 1e-6, 3)
    out["outcome"] = answer
    try:
        pred = parse_request(q, model.purpose, model.enc)
        out["intent"] = (
            "pass"
            if (pred.act, pred.topic, pred.key) == (ins.act, ins.topic, ins.key)
            else "wrong"
        )
    except Unclear:
        out["intent"] = "passive"
    for control, simple in (("first", True), ("clock", False)):
        try:
            sel = extract(lines, ins, model.clock, simple=simple)
            out[control] = (
                "correct"
                if sel.clock == expect
                else "wrong"
                if expect is not None
                else "spurious"
            )
        except Unclear:
            out[control] = "miss" if expect is not None else "blocked"
    if verbose and answer not in ("correct", "blocked"):
        print(ins.key, q, lines, expect, out, flush=True)
    return out


def evaluate(model, path, verbose):
    logs = []
    for j, s in enumerate(path.read_text(encoding="utf8").splitlines()):
        if not s.strip():
            continue
        result = check(model, json.loads(s), verbose)
        logs.append(dict(number=j + 1, **result))
    stats = {
        k: dict(collections.Counter(item[k] for item in logs))
        for k in ("intent", "first", "clock", "outcome")
    }
    print(path.name, stats, flush=True)
    return {
        "sha256": digest(path),
        "n": len(logs),
        "summary": stats,
        "p50_p95_ms": np.percentile([l["ms"] for l in logs], [50, 95])
        .round(3)
        .tolist(),
        "logs": logs,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("inputs", nargs="+", type=Path)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--base", type=Path, default=Path(".local/models"))
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--source", default="development")
    a = p.parse_args()
    enc = Meaning(a.base)
    model = Planner(a.models, enc, Composer.open(a.models, enc))
    q = "Проверь время встречи по проекту «Линия» и составь напоминание о встрече."
    for _ in range(3):
        try:
            model.plan(q, ["Проект «Линия». Встреча в пятницу в 17:45."])
        except Unclear:
            pass
    report = {
        "base": a.source,
        "protocol": "Synthetic project entries. Given matching lines and near distractors, no Rust index or microphone in this test. Full match requires topic, type and requested time. Not a test of date accuracy or exact text. First/time controls are given gold name and event. Warm local latency includes decision and generation only.",
        "models": {
            k: digest(a.models / k)
            for k in ("agenda_clock.npz", "agenda_purpose.npz", "phrasing.npz")
        },
        "cases": {path.stem: evaluate(model, path, a.verbose) for path in a.inputs},
    }
    a.out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
