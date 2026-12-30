"""Compare recorded Russian speech trials without exporting voice data or transcripts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.package_windows import BASE, COMPACT_ASR

SEED = 12893


def read(path):
    result = json.loads(path.read_text("utf8"))
    if "parameters" in result:
        source = result.pop("items")
        info = result["parameters"]
        if info["count"] != result["progress"] or len(source) != info["count"]:
            raise ValueError("incomplete room corpus")
        rows = [dict(zip(result["schema"], v, strict=True)) for v in source]
        identity = info["files"]
        model = info["model"]
    else:
        rows = result.pop("trials")
        if result["clips"] != len(rows):
            raise ValueError("incomplete individual recordings")
        identity = tuple(row["file"] for row in rows)
        model = result["sha256"]
    shared = np.asarray(
        [(t["samples"], t["words"], t["chars"]) for t in rows], np.int64
    )
    errors = np.asarray([t["errors"] for t in rows], np.int64)
    if (
        not np.all(shared[:, 0] > 0)
        or not np.all(errors >= 0)
        or errors.sum() != result["errors"]
        or shared[:, 1].sum() != result["words"]
    ):
        raise ValueError("aggregate mismatch")
    return identity, model, result, shared, errors


def compare(original, compact, *, expected=COMPACT_ASR):
    aid, orig, a, data, left = read(original)
    bid, model, b, other, right = read(compact)
    if not (
        orig == BASE["tone.onnx"]
        and model == expected
        and aid == bid
        and np.array_equal(data, other)
    ):
        raise ValueError("mismatched speech experiment")
    if a.get("ort") != b.get("ort") or a.get("threads") != b.get("threads"):
        raise ValueError("inconsistent speech engines")
    for key in ("ort", "threads", "input"):
        if a.get("parameters", {}).get(key) != b.get("parameters", {}).get(key):
            raise ValueError("inconsistent sampling")
    delta = right - left
    words = data[:, 1]
    rng = np.random.default_rng(SEED)
    trials = []
    for _ in range(80):
        idx = rng.integers(0, len(delta), (125, len(delta)))
        n = words[idx].sum(1)
        if (n > 0).all():
            trials.extend((delta[idx].sum(1) * 100.0 / n).tolist())
    return {
        "original": a,
        "variant": b,
        "clips": len(left),
        "seconds": round(float(data[:, 0].sum() / 16000), 3),
        "lower_errors": int((delta < 0).sum()),
        "same_count": int((delta == 0).sum()),
        "higher_errors": int((delta > 0).sum()),
        "delta_wer_pp": round(float(100 * delta.sum() / words.sum()), 4),
        "paired_bootstrap_per_clip_95_pp": np.round(
            np.quantile(trials, [0.025, 0.975]), 4
        ).tolist(),
        "wall_ratio": round(a["rtf"] / b["rtf"], 3),
        "cpu_ratio": round(a["cpu_rtf"] / b["cpu_rtf"], 3),
        "errors_by_row": [
            [int(w), int(l), int(r)] for w, l, r in zip(words, left, right, strict=True)
        ],
    }


def run(windows, local=None):
    result = {
        "script": "bench.recognition_comparison",
        "seed": SEED,
        "resamples": 10000,
        "rows": "Reference words, baseline errors, variant errors. One row per recording.",
        "windows": {
            "run": 52639237589,
            "cpu": "Intel Xeon Platinum 8573C",
            "threads": 1,
            "fleurs_7": compare(
                windows / "test-original.json", windows / "test-7.json"
            ),
            "fleurs_8": compare(
                windows / "test-original.json",
                windows / "test-8.json",
                expected="a025802bbc0b6b70ded2a3bd502a72c7c2599bb7fb4759a4112d4230edb14090",
            ),
            "far_7": compare(windows / "room-original.json", windows / "room-7.json"),
        },
    }
    if local:
        result["local"] = {
            "far_7": compare(local / "far-plain.json", local / "far-q7.json")
        }
        for name in ("Nehalem", "Haswell"):
            src = local / (name + "-q7.json")
            if src.is_file():
                q = json.loads(src.read_text("utf8"))
                result["local"][name] = {
                    k: q[k] for k in ("ort", "graph", "steps", "partial")
                }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("windows", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--local", type=Path)
    args = p.parse_args()
    values = run(args.windows, args.local)
    args.out.write_text(
        json.dumps(values, ensure_ascii=False, indent=1) + "\n", encoding="utf8"
    )
    for platform in ("windows", "local"):
        for key, t in values.get(platform, {}).items():
            if isinstance(t, dict) and "lower_errors" in t:
                print(
                    platform,
                    key,
                    t["lower_errors"],
                    t["higher_errors"],
                    t["delta_wer_pp"],
                    t["paired_bootstrap_per_clip_95_pp"],
                    t["cpu_ratio"],
                )
