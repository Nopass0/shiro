"""Score the frozen ranker once, including supplied controls and real speech.

This benchmark cannot demonstrate correct recognition of real names. Golos
farfield contains spontaneous requests, not our prompted speaker task.
Only aggregate counts from this negative set are retained.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from bench.one_rank import DICT, GRAPH, ROOT, datasets, evaluate, refer
from shira.one_value import OneValue, fold, rank
from shira.slot_ear import Readback

WEIGHT = "839d267917c393ea38d136ba5548393c967e9c56d4f5f3a32a1905f48798789f"


def demo(args):
    path, table = args.weights, args.table
    assert hashlib.sha256(path.read_bytes()).hexdigest() == WEIGHT
    assert hashlib.sha256(table.read_bytes()).hexdigest() == DICT
    start = time.perf_counter_ns()
    net = OneValue(path, table)
    cold = (time.perf_counter_ns() - start) / 1e6
    return net, cold


def evaluate_synthetic(args):
    model, cold = demo(args)
    fit = json.loads((args.fits / "fit.json").read_text())
    assert (
        hashlib.sha256((args.fits / (fit["chosen"] + ".npz")).read_bytes()).hexdigest()
        == WEIGHT
    )
    info = {
        "weight": WEIGHT,
        "dictionary": DICT,
        "graph": GRAPH,
        "startup_ms": cold,
        "data_commit": "fe2b554",
        "chosen": fit["chosen"],
        "threshold": model.threshold,
        "train": fit["train"],
        "fits": {
            k: {j: s[j] for j in ("step", "loss", "threshold", "dev")}
            for k, s in fit["fits"].items()
        },
        "sets": {},
    }
    for part in ("dev", "test", "fresh"):
        rows, meta = datasets(args.root, part, model.book)
        if part == "dev":
            assert meta["input_sha"] == fit["dev"]["input_sha"]
        comp = refer(rows)
        preds = []
        total_ms = []
        for row in rows:
            i, key = row["i"], row["key"]
            with np.load(args.root / part / f"{i:05d}.npz", allow_pickle=False) as f:
                raw = str(f["raw"])
                scores = f["scores"].astype("f")
            if not len(scores):
                values = ""
            else:
                assert len(scores) % 10 == 0
                blocks = list(scores.reshape(-1, 10, 35))
                t = time.perf_counter_ns()
                proposal = model.suggest(raw, (key,), blocks)
                total_ms.append((time.perf_counter_ns() - t) / 1e6)
                values = fold(proposal["values"][0].lower()) if proposal else ""
            if row["opt"] is not None:
                word, p = rank(row["opt"], model.params)
                if values:
                    assert p >= model.threshold and values == fold(word)
            preds.append(values)
        assert total_ms
        for mode, stats in comp.items():
            stats["learned"] = evaluate(rows, preds, mode)
        if part == "dev":
            assert comp["all"]["learned"] == fit["fits"][fit["chosen"]]["dev"]
        per_key = {
            k: evaluate(
                [r for r in rows if r["key"] == k],
                [q for r, q in zip(rows, preds, strict=True) if r["key"] == k],
            )
            for k in ("имя", "город")
        }
        detail = [
            [r["i"], r["mode"], int(bool(q)), int(bool(q) and q == r["gold"])]
            for r, q in zip(rows, preds, strict=True)
        ]
        info["sets"][part] = {
            "source": meta,
            "latency_ms_p50_95_99_max": np.percentile(total_ms, [50, 95, 99, 100])
            .round(3)
            .tolist(),
            "by_mode": comp,
            "by_field": per_key,
            "predictions": detail,
        }
        print(part, comp["all"]["learned"], flush=True)
    args.output.write_text(json.dumps(info, indent=2, ensure_ascii=False) + "\n")


def negatives(a):
    from bench.far_audio import SHA, dataset
    from bench.help_voice_data import Stream

    if not (0 <= a.fold < a.parts and a.parts <= 8):
        raise ValueError("invalid shard")
    assert hashlib.sha256(a.graph.read_bytes()).hexdigest() == GRAPH
    stream = Stream(a.graph)
    single, _ = demo(a)
    both = Readback(Path("models/slot_ear.npz"))
    start = time.monotonic()
    fields = ("имя", "город")
    result = {
        "n": 0,
        "recognized": 0,
        "seconds": 0,
        "emitted": {
            "name": 0,
            "city": 0,
            "either": 0,
            "both_fields": 0,
        },
        "source": SHA,
        "graph": GRAPH,
        "ranker": WEIGHT,
        "fold": a.fold,
        "parts": a.parts,
    }
    for i, (_, x) in enumerate(dataset(a.real)):
        if i % a.parts != a.fold:
            continue
        raw, mat = stream.process(x)
        assert len(mat) % 10 == 0
        scores = list(mat.reshape(-1, 10, 35))
        emitted = result["emitted"]
        result["n"] += 1
        result["seconds"] += len(x) / 16000
        if raw:
            result["recognized"] += 1
            hits = [bool(single.suggest(raw, [f], scores)) for f in fields]
            emitted["name"] += int(hits[0])
            emitted["city"] += int(hits[1])
            emitted["either"] += int(any(hits))
            emitted["both_fields"] += int(bool(both.suggest(raw, fields, scores)))
        if result["n"] % 100 == 0:
            print(result["n"], round(time.monotonic() - start, 2), flush=True)
    result["elapsed"] = round(time.monotonic() - start, 3)
    result["seconds"] = round(result["seconds"], 3)
    print(result)
    a.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--fits", type=Path, default=ROOT / "fits")
    p.add_argument("--table", type=Path, default=Path("models/slot_words.tsv"))
    p.add_argument("--weights", type=Path, default=Path("models/one_value.npz"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--graph", type=Path, default=Path(".local/models/tone.onnx"))
    p.add_argument("--real", type=Path)
    p.add_argument("--parts", type=int, default=1)
    p.add_argument("--fold", type=int, default=0)
    args = p.parse_args()
    if args.real:
        negatives(args)
    else:
        evaluate_synthetic(args)
