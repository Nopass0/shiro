"""End-to-end, cross-topic tests of archive answers, version and attribution."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from bench.recollect_data import controls
from bench.recollect_eval import read_hold, speed, worker_check
from bench.recollect_pairs import generate
from shira.episodes import Episodes
from shira.fact_context import MODEL as PAIR
from shira.fact_turn import Facts
from shira.language import clean
from shira.recollect import MODEL

BASE = Path(".local/models")
FRESH = {
    "voice": "d9a88400ff1d7f213e642c69c2a2b49c79fbe1b2f9afd9960c67157e4b7871a5",
    "motor": "9454d6ff7f9cf5508bfacb35e46cc78fa7e17cec46a30a12dd67923da63c6859",
    "office": "8d8f36538801c827075777887b43889176389498a5ca86b149f7bc3c390d0081",
}


def cases(folder):
    examples = []
    for file, checksum in FRESH.items():
        src = (folder / (file + ".jsonl")).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(src).hexdigest() == checksum, file
        group = [json.loads(s) for s in src.splitlines() if s]
        assert len(group) == 25
        for i, obj in enumerate(group, 1):
            n = obj["source"]
            assert -1 <= n < len(obj["turns"]) and (n == -1) == (not obj["value"])
            assert not obj["value"] or obj["value"] in obj["turns"][n]
            examples.append((file + "." + str(i), obj))
    return examples


def run(opt):
    models = opt.models
    reader = Facts(BASE, models)
    report = {
        "models": {
            m: hashlib.sha256((models / m).read_bytes()).hexdigest()
            for m in [MODEL, PAIR, "recollect_edit.onnx"]
            if (models / m).exists()
        }
    }
    if opt.blind:
        rows = cases(opt.blind)
        report["dialogues"] = worker_check(rows, models)
        report["independent"] = FRESH
    if opt.regression:
        rows = read_hold(Path("data/recollect"))
        report["regression"] = worker_check(rows, models)
    if opt.synthetic:
        counts = Counter()
        topics = defaultdict(Counter)
        delays = defaultdict(list)
        errors = []
        positives = []

        def act(text, label):
            t = time.perf_counter()
            res = reader.handle(log, text, lambda: False)
            delays[label].append((time.perf_counter() - t) * 1000)
            return res

        with TemporaryDirectory() as d:
            log = Episodes(Path(d))
            assert log.set_enabled(True)
            try:
                for e in generate(opt.synthetic, opt.split, opt.seed):
                    log.clear()
                    reader.reset()
                    a = act(e.text, "learn")
                    reader.reset()
                    b = act(e.query, "recall")
                    q = clean(b.text) if b and b.event == "read" else ""
                    if e.value:
                        positives.append(e)
                        k = (
                            "miss"
                            if not q
                            else "exact"
                            if " " + clean(e.value) + " " in " " + q + " "
                            and b.item
                            and b.item["body"] == e.text
                            else "incorrect"
                        )
                    else:
                        k = ("false_" if q else "skip_") + e.label
                    counts[k] += 1
                    topics[e.kind][k] += 1
                    if k.startswith("false") or k == "incorrect":
                        errors.append(
                            [
                                e.label,
                                e.kind,
                                e.text,
                                e.query,
                                e.value,
                                a.event if a else None,
                                b.text,
                            ]
                        )
                if opt.massive:
                    counter = Counter()
                    intents = []
                    log.clear()
                    for e in positives[:80]:
                        reader.reset()
                        act(e.text, "prefill")
                    for q in controls(opt.massive):
                        reader.reset()
                        a = act(q, "ood")
                        key = a.event if a else "pass"
                        counter[key] += 1
                        if a:
                            intents.append([q, key])
                    report["massive"] = {"part": opt.massive, "decision": dict(counter)}
                    if opt.debug:
                        opt.out.with_suffix(".massive.json").write_text(
                            json.dumps(intents, ensure_ascii=False)
                        )
            finally:
                log.close()
        report.update(
            synthetic={
                "counts": dict(counts),
                "n": opt.synthetic,
                "topics": dict(topics),
                "part": opt.split,
                "seed": opt.seed,
                "latency": {k: speed(v) for k, v in delays.items()},
            }
        )
        if opt.debug:
            opt.out.with_suffix(".errors.json").write_text(
                json.dumps(errors, ensure_ascii=False, indent=2)
            )
    if opt.mix:
        rows = list(generate(opt.mix, opt.split, opt.seed + 8))
        positives = [e for e in rows if e.value]

        # The key comes from the synthetic generator, never from system outputs.
        # A later statement about the same entity overrides the earlier one.
        def topic(e):
            return (e.kind, clean(e.key).replace(" от ", " для "))

        repeated = 0
        rng = random.Random(opt.seed)
        errors = []
        counts = Counter()
        times = []
        with TemporaryDirectory() as d:
            log = Episodes(Path(d))
            assert log.set_enabled(True)
            try:
                for i in range(0, len(positives), 8):
                    block = positives[i : i + 8]
                    log.clear()
                    for e in block:
                        reader.reset()
                        reader.handle(log, e.text, lambda: False)
                    latest = {topic(e): e for e in block}
                    repeated += len(block) - len(latest)
                    rng.shuffle(block)
                    for qitem in block:
                        e = latest[topic(qitem)]
                        reader.reset()
                        t = time.perf_counter()
                        b = reader.handle(log, qitem.query, lambda: False)
                        times.append((time.perf_counter() - t) * 1000)
                        if b and b.event == "read":
                            if (
                                b.item["body"] == e.text
                                and " " + clean(e.value) + " "
                                in " " + clean(b.text) + " "
                            ):
                                counts["exact"] += 1
                            else:
                                counts["wrong"] += 1
                                errors.append(
                                    [
                                        qitem.query,
                                        e.text,
                                        e.value,
                                        b.item["body"],
                                        b.text,
                                    ]
                                )
                        else:
                            counts["miss"] += 1
            finally:
                log.close()
        report["mixed"] = {
            "counts": dict(counts),
            "latency": speed(times),
            "overwritten": repeated,
            "split": opt.split,
            "size": 8,
            "seed": opt.seed + 8,
        }
        if opt.debug:
            opt.out.with_suffix(".mix.json").write_text(
                json.dumps(errors, ensure_ascii=False, indent=2)
            )
    for k, v in report.items():
        print(k, v.get("graded", v.get("counts", v if k == "massive" else "-")))
    opt.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--blind", type=Path)
    p.add_argument("--regression", action="store_true")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--synthetic", type=int, default=0)
    p.add_argument("--mix", type=int, default=0)
    p.add_argument("--massive", choices=["validation", "test"])
    p.add_argument("--seed", type=int, default=23317)
    p.add_argument("--split", type=int, choices=[1, 2], default=1)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
