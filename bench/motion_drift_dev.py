"""Freeze the sparse-camera gate after rehearsal, separately from fitting."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_drift as drift
from bench import motion_drift_fit as fit
from bench.motion_impulse_cache import cache
from bench.personal_timing_report import dump

MORE = ("c06/32417", "c07/17827", "c08/03471", "c09/00375", "c10/00603")
REPORT = Path("reports/motion-drift-calibration.json")


def process(root):
    """Check five more known development clips after choosing the weights."""
    rows = {
        r["episode"]: r for file in cache.SOURCES for r in json.loads(file.read_bytes())
    }
    selected = [rows[k] for k in MORE]
    if (
        set(MORE) & set(cache.TRAIN + cache.DEV)
        or any(
            r["part"] != "dev" or r["fold"] != "train" or r["bytes"] > 120_000_000
            for r in selected
        )
        or cache.sha(cache.MOD.read_bytes()) != cache.TIMING
    ):
        raise ValueError("Not a development recording or wrong starting model")
    folds = cache.split()
    examples = []
    with TemporaryDirectory(dir=root) as work:
        classes = Path(work)
        cache.compile_sources([cache.JAVA], classes, [cache.MOD])
        for row in selected:
            meta, raw = cache.scan(row["group"], row["shard"], folds, row["offset"])
            if any(row[k] != v for k, v in meta.items()):
                raise ValueError("Unbound recording")
            with TemporaryDirectory(dir=classes) as tmp:
                movie = Path(tmp) / "one.mp4"
                cache.video(row, movie)
                result = cache.pipe(
                    movie, cache.jvm(classes, "PulseReplay", row["count"])
                )
            z = np.frombuffer(result, dtype=cache.DTYPE).reshape(-1, 5, cache.TICKS)
            cache.check(z)
            y, audit = cache.actions(raw)
            if len(y) != row["count"] or audit != row["axis_agreement"]:
                raise ValueError("Bad alignment")
            examples.append((z, y[: len(z) * cache.TICKS].reshape(-1, cache.TICKS, 11)))
    return examples


def summarize(training_cache, extra):
    values = drift.decode(drift.WEIGHTS.read_bytes())
    if len(extra) != len(MORE):
        raise ValueError("Wrong development batch")
    details = {}
    for name, (z, y) in (
        ("initial", fit.read(training_cache, "dev")),
        ("additional", tuple(map(np.concatenate, zip(*extra)))),
    ):
        before = fit.diagnostics(z, y, values, calibration=0)
        after = fit.diagnostics(z, y, values, calibration=1)
        details[name] = {
            "ticks": len(z) * drift.TICKS,
            "rates": {
                s: {**d, "single_gap": before[s]["drift"]} for s, d in after.items()
            },
        }
    return {
        "weights": cache.sha(drift.WEIGHTS.read_bytes()),
        "first": list(cache.DEV),
        "additional_traces": dict(
            zip(
                MORE,
                [
                    cache.sha(z.astype(cache.DTYPE, copy=False).tobytes())
                    for z, _ in extra
                ],
            )
        ),
        "calibration": "Selected among twelve exploratory thresholds on the initial and additional development sets. Scale the threshold by the fraction of accepted images in the most recent eight ticks, including now. No model refit.",
        **details,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "cache", "report"):
        p.add_argument(key, type=Path)
    args = p.parse_args()
    dump(args.report, summarize(args.cache, process(args.work)))
