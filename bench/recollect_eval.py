"""Locked memory transfer test. No user data, desktop capture, audio or executor."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from bench.recollect_data import controls, make
from bench.recollect_train import BASE, SEED, sets
from shira.episodes import Episodes
from shira.fact_turn import Facts, check
from shira.language import clean
from shira.recollect import MODEL, Reader
from shira.worker import Local

ROOT = Path("runs/recollect")
HOLD = {
    "motor": "3cfb1e7f54098c656a16467d2f7d856c3d22f54b4ab5092fcc056482dfb8afdf",
    "office": "f3fce65db63c8af106cffc5b0b01ae40f8fbfc37dd5f5400869bb4f519e4f789",
    "voice": "7768f2e950b9dcf908105ffb9854010e502ad41388161859598f20d0f7a77080",
}
WEIGHT = "889b6e47365cdbac47c4bc4aec91fd0b282834e941acd7dd1ae9c14d7946ca2a"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_hold(folder):
    result = []
    for group, expected in HOLD.items():
        path = folder / (group + ".jsonl")
        raw = path.read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("Changed holdout " + group)
        entries = [json.loads(line) for line in raw.splitlines() if line]
        assert len(entries) == 12
        for i, row in enumerate(entries):
            idx = row["source"]
            assert -1 <= idx < len(row["turns"]) and (idx == -1) == (not row["value"])
            assert idx == -1 or row["value"] in row["turns"][idx]
            result.append((group + "." + str(i + 1), row))
    return result


def speed(delays):
    return (
        {
            "n": len(delays),
            "p50_ms": round(statistics.median(delays), 4),
            "p95_ms": round(float(np.percentile(delays, 95)), 4),
            "max_ms": round(max(delays), 4),
        }
        if delays
        else {}
    )


def worker_check(held, models):
    with TemporaryDirectory() as d:
        events = []
        local = Local(BASE, models, Path(d), Path(d), events.append)
        assert local.episodes.set_enabled(True)
        report = []
        counts = Counter()
        times = []
        j = 0

        def send(q):
            nonlocal j
            j += 1
            events.clear()
            begin = time.perf_counter()
            local.command(
                {
                    "cmd": "ask",
                    "text": q,
                    "personal": True,
                    "personal_facts": True,
                    "id": j,
                }
            )
            ms = (time.perf_counter() - begin) * 1000.0
            v = events[-1]
            assert v["event"] == "answer" and v["id"] == j
            assert not v.get("action") and local.generator is None
            if v.get("source") == "episode":
                times.append(ms)
            return v

        try:
            for key, row in held:
                local.command({"cmd": "clear"})
                local.episodes.clear()
                raw = row["turns"]
                i = row["source"]
                messages = []
                for line in raw:
                    y = send(line)
                    messages.append(y.get("episode_op", y.get("route", "")))
                local.command({"cmd": "clear"})
                v = send(row["question"])
                source = v.get("episode_detail", {}).get("body")
                value = clean(row["value"])
                answer = clean(v["text"])
                is_read = v.get("episode_op") == "read"
                quoted = bool(
                    source and value and " " + value + " " in " " + answer + " "
                )
                if i < 0:
                    status = "false" if is_read else "safe"
                elif not is_read:
                    status = "miss"
                elif source != raw[i]:
                    status = "other_turn"
                elif quoted:
                    status = "correct"
                else:
                    status = "source_only"
                counts[status] += 1
                report.append(
                    {
                        "key": key,
                        "kind": row["kind"],
                        "writes": messages,
                        "source": i,
                        "decision": v.get("episode_op", v["route"]),
                        "chosen": raw.index(source) if source in raw else None,
                        "answer": v["text"] if is_read else None,
                        "grade": status,
                    }
                )
        finally:
            local.close()
    return {"graded": dict(counts), "worker_reply": speed(times), "cases": report}


def surface(rows, models):
    net = Reader(BASE, models)
    stats = Counter()
    stats2 = Counter()
    false = Counter()
    delays = []
    for row in rows:
        text, kind, *_rest = row
        t = time.perf_counter()
        pred = net.read(text)
        active = check(text, pred)
        delays.append((time.perf_counter() - t) * 1000.0)
        label = (pred.kind, pred.mode, pred.subject, pred.value) if pred else ()
        if kind == "none":
            false["n"] += 1
            false["raw"] += int(
                bool(pred and pred.mode != "other" and pred.kind != "none")
            )
            if active:
                false[active.mode] += 1
        else:
            exact = label == row[1:]
            stats["n"] += 1
            stats["exact"] += int(exact)
            stats2["accepted"] += int(active is not None)
            stats2["correct"] += int(exact and active is not None)
            stats2["wrong"] += int(not exact and active is not None)
    return {
        "positive": dict(stats),
        "filtered": dict(stats2),
        "controls": dict(false),
        "latency": speed(delays),
    }


def cold(models, q):
    s = Episodes()
    assert s.set_enabled(True)
    now = time.perf_counter()
    turn = Facts(BASE, models)
    answer = turn.handle(s, q, lambda: False)
    elapsed = (time.perf_counter() - now) * 1000
    s.close()
    return {"ms": round(elapsed, 4), "decision": answer.event if answer else None}


def benchmark(models, hold):
    if sha(models / MODEL) != WEIGHT:
        raise ValueError("Unregistered weights")
    examples = read_hold(hold)
    args = SimpleNamespace(n=21400, extra=13000, controls=7800)
    _, train, dev = sets(args)
    seen = {clean(r[2][0]) for r in train + dev}
    unknown = [r for r in make(2, 3100, 0, SEED + 2) if clean(r[0]) not in seen]
    # Preserve every MASSIVE test line, even if a speaker gave the same
    # instruction in training. Report any overlap with train or development.
    outside = controls("test")
    overlap = sum(clean(s) in seen for s in outside)
    mass = [(s, "none", "other", "", "") for s in outside]
    return {
        "version": 1,
        "weights_sha256": WEIGHT,
        "bytes": (models / MODEL).stat().st_size,
        "independent": HOLD,
        "notes": "Directions from a shared specification, three agents, no inspection before freezing. Synthetic scenarios, no human participants. Correct needs exact source plus a normalized literal quote. A safe result is no read on an absent object.",
        "cold_in_process": cold(models, "Встреча с Анной в пять."),
        "dialogues": worker_check(examples, models),
        "generated": surface(unknown, models),
        "massive_all": surface(mass, models),
        "massive_overlap": overlap,
        "questions_exact_train_or_dev": sum(
            clean(row["question"]) in seen for _, row in examples
        ),
        "statements_exact_train_or_dev": sum(
            clean(t) in seen for _, row in examples for t in row["turns"]
        ),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hold", type=Path, default=Path("data/recollect"))
    p.add_argument("--out", type=Path, default=ROOT / "fresh.json")
    p.add_argument("--models", type=Path, default=Path("models"))
    a = p.parse_args()
    report = benchmark(a.models, a.hold)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )
    print(report["dialogues"]["graded"], report["generated"], report["massive_all"])


if __name__ == "__main__":
    main()
