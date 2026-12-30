"""Score the frozen optional veto on a held-out Piper voice, never tune here."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from bench.slot_examples import rows
from bench.slot_fit import compare, examples, matrix, vector
from shira.slot_ear import Readback

WEIGHT = "218a7fb744c702e88c5bc771428e70331f9019f302bb966397f0f45cb7abdcc1"
PIN = {
    "train": "313d5f1a1241519f1552159568ecb3a8cc2204594cca0ca17b67b3e71e7b06f0",
    "dev": "49f5ed12cb59c398df20d7112768fc795af57b85701a251454cd02177864ae83",
    "test": "76d3237ba7f88024d75fb56f458f1a07da6abd911cf639384cf04d2694e0915e",
}


def score(a):
    for part, expected in PIN.items():
        assert hashlib.sha256(repr(rows(part)).encode()).hexdigest() == expected
    assert hashlib.sha256(a.weights.read_bytes()).hexdigest() == WEIGHT
    model = Readback(a.weights)
    info = json.loads(a.models.read_text())
    best = info["candidates"][info["chosen"]]
    assert float(model.threshold) == float(np.float32(best["threshold"]))
    report = {
        "weights": WEIGHT,
        "chosen": info["chosen"],
        "frozen_at": "62d6f9f",
        "scope_of_freeze": "data protocol only",
        "inputs": PIN,
        "training": best,
        "selection": {
            k: [v["step"], v["loss"], v["threshold"], v["gated"]["utility"]]
            for k, v in info["candidates"].items()
        },
        "sets": {},
    }
    for split in ("dev", "test"):
        data, sha, graph = examples(a.input, split)
        assert graph == best["graph"]
        if split == "dev":
            assert sha == best["dev_sha"]
        x, _ = matrix(data)
        p = model.predict(x)
        prediction = vector(data, p)
        times = []
        for row, pred in zip(x, p, strict=True):
            start = time.perf_counter_ns()
            actual = model.predict(row)
            times.append((time.perf_counter_ns() - start) / 1000)
            assert abs(float(pred) - float(actual)) < 1e-6
        groups = {"all": lambda d: True}
        if split == "test":
            groups.update(
                {
                    "new_fields": lambda d: d["new"],
                    "known_fields": lambda d: not d["new"],
                }
            )
        metrics = {}
        for title, fn in groups.items():
            stat = {
                "exact": compare(data, subset=fn),
                "search": compare(data, "search", subset=fn),
                "gated": compare(data, "veto", prediction, model.threshold, fn),
            }
            metrics[title] = stat
            print(split, title, stat["exact"], stat["gated"], flush=True)
        if split == "dev":
            assert metrics["all"]["gated"] == best["gated"]
        memo = {
            "capture": sha,
            "count": len(data),
            "scores": metrics,
            "multiple_or_missing": sum(d["burst"] != 1 for d in data),
            "clip_seconds": sum(d["duration"] for d in data) / 16000,
            "features_ms_p50_p95_max": np.percentile(
                [d["ms"] for d in data if d["ev"]], [50, 95, 100]
            ).tolist(),
            "head_us_p50_p95_max": np.percentile(times, [50, 95, 100]).tolist(),
            "predictions": [
                [
                    d["id"],
                    int(d["valid"]),
                    round(float(y), 4),
                    int(d["correct"]),
                    int(y >= model.threshold),
                ]
                for d, y in zip(data, prediction, strict=True)
            ],
        }
        report["sets"][split] = memo
    a.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, default=Path("runs/relay/dictation"))
    p.add_argument("--models", type=Path, default=Path("runs/relay/slots/models.json"))
    p.add_argument("--weights", type=Path, default=Path("models/slot_ear.npz"))
    p.add_argument("--out", type=Path, default=Path("reports/slot_ear.json"))
    score(p.parse_args())
