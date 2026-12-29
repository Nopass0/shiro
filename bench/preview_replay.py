"""Locked, paired command previews on actual Front input packets.

Real input file, pre-roll and microphone mixtures are identical in each arm.
The fast predictor may add provisional text only. Require bitwise identity of
the original events and the samples and control messages passed to ASR.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from bench.preview_fit import metrics
from bench.preview_rows import BASE, ENV, MODEL, PACKET, streams
from bench.preview_select import ordinary
from shira.duplex import Front
from shira.prefix import Preview


def trial(inputs, callbacks, side, timing, mic, ref, env):
    events, jobs = callbacks
    events.clear()
    jobs.clear()
    inputs.reset()
    positioned = []
    dropped = 0
    for i, (a, b) in enumerate(
        zip(mic.reshape(-1, PACKET), ref.reshape(-1, PACKET), strict=True)
    ):
        n = len(events)
        start = time.perf_counter_ns()
        inputs.packet(a, b, playing=bool(env))
        timing[side].append((time.perf_counter_ns() - start) / 1e6)
        for event in events[n:]:
            positioned.append((i, event))
            if event.get("provisional") and event["event"] != "keyword":
                dropped += 1
    inputs.end()
    assert dropped == 0
    hint = next(
        ((i, e["code"]) for i, e in positioned if e["event"] in ("keyword", "stop")),
        (-1, 0),
    )
    early = next(
        ((i, e["code"]) for i, e in positioned if e.get("provisional")), (-1, 0)
    )
    return (
        hint,
        early,
        [(i, e) for i, e in positioned if not e.get("provisional")],
        list(jobs),
    )


def make_data(rows):
    labels = list(zip(*rows, strict=True))
    d = {
        k: np.array(v)
        for k, v in zip(
            (
                "source",
                "key",
                "kind",
                "env",
                "first",
                "old_at",
                "old",
                "new_at",
                "new",
                "extra_at",
                "extra",
            ),
            labels,
            strict=True,
        )
    }
    last = max(76, int(max(d["old_at"].max(), d["new_at"].max())) + 1)
    d["dt"] = (np.arange(1, last + 1) * PACKET - d["first"][:, None]) / 16.0
    return d


def comparison(d):
    old = ordinary(d, d["old"], d["old_at"], True)
    new = ordinary(d, d["new"], d["new_at"], True)
    extra = ordinary(d, d["extra"], d["extra_at"], True)
    good = []
    for side in ("old", "new"):
        good.append(
            (d["key"] == d[side])
            & (d["key"] > 1)
            & ((d[side + "_at"] + 1) * PACKET >= d["first"])
        )
    a, b = good
    saved = (d["old_at"] - d["new_at"])[a & b] * 32
    diff = b.astype("i") - a
    sources, idx = np.unique(d["source"][d["key"] > 1], return_inverse=True)
    group = np.bincount(idx, weights=diff[d["key"] > 1])
    sizes = np.bincount(idx)
    rng = np.random.default_rng(73511)
    draw = rng.integers(0, len(group), (10000, len(group)))
    resampled = group[draw].sum(1) / sizes[draw].sum(1)
    other = d["key"] == 0
    return {
        "distinct_ordinary": len(sources),
        "views": len(d["key"]),
        "original": old,
        "updated": new,
        "preview_only": extra,
        "both_right": len(saved),
        "saved_median_ms": float(np.median(saved)) if len(saved) else None,
        "earlier": int((saved > 0).sum()),
        "later": int((saved < 0).sum()),
        "new_only": int((b & ~a).sum()),
        "old_only": int((a & ~b).sum()),
        "change_source_cluster_interval": np.quantile(resampled, [0.025, 0.975])
        .round(6)
        .tolist(),
        "other_previews": {
            str(k): [
                int((d["kind"] == k).sum()),
                int(((d["kind"] == k) & (d["new"] > 1)).sum()),
            ]
            for k in np.unique(d["kind"][other])
        },
        "provisional_on_stop": int(((d["key"] == 1) & (d["extra"] > 1)).sum()),
        "all_codes_original": metrics(d, d["old"], d["old_at"]),
        "all_codes_first_event": metrics(d, d["new"], d["new_at"]),
    }


def run(args):
    lock = json.loads(args.lock.read_bytes())
    path = args.models / "preview.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != lock["sha256"]:
        raise ValueError("preview checkpoint changed")
    events, jobs = [], []
    inputs = Front(args.base, args.models, events.append, jobs.append, lambda *_: None)
    chosen = Preview(path)
    rows = []
    timing = [[], []]
    start = time.perf_counter()
    n = 0
    for i, (s, key, kind, env, first, _last, mic, ref) in enumerate(
        streams(args.split)
    ):
        record = {}
        for side in (0, 1) if i % 2 else (1, 0):
            inputs.preview = chosen if side else None
            record[side] = trial(inputs, (events, jobs), side, timing, mic, ref, env)
        old, _, original, a = record[0]
        new, proposed, updated, b = record[1]
        # The detector serial is per run. Compare after removing that field.
        filtered = lambda pairs: [
            (i, {k: v for k, v in e.items() if k != "id"}) for i, e in pairs
        ]
        assert filtered(original) == filtered(updated)
        for (u, _, x), (v, _, y) in zip(a, b, strict=True):
            assert u == v
            if isinstance(x, np.ndarray):
                assert np.array_equal(x, y)
            else:
                assert x == y
            n += 1
        rows.append((s, key, kind, env, first, *old, *new, *proposed))
        if i % 100 == 0:
            print(i, round(time.perf_counter() - start, 2), flush=True)
    d = make_data(rows)
    t = []
    for raw in timing:
        a = np.asarray(raw)
        t.append(
            {
                "packets": len(raw),
                "mean_ms": round(float(a.mean()), 6),
                "over_32_ms": int((a > 32).sum()),
                "p50_p95_p99_max_ms": np.quantile(a, [0.5, 0.95, 0.99, 1])
                .round(6)
                .tolist(),
            }
        )
    by = {}
    for env, name in enumerate(ENV):
        u = d["env"] == env
        section = {k: v[u] for k, v in d.items()}
        by[name] = {
            s: ordinary(section, section[s], section[s + "_at"]) for s in ("old", "new")
        }
    report = {
        "sha256": lock["sha256"],
        "part": args.split,
        "identical_asr_messages": n,
        "time_old_new": t,
        "results": comparison(d),
        "environments": by,
    }
    with args.out.open("x") as f:
        f.write(json.dumps(report, indent=2) + "\n")
    print("original", report["results"]["original"])
    print("updated", report["results"]["updated"])
    print(t)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", type=int, default=2, choices=[1, 2])
    p.add_argument("--lock", type=Path, default=Path("reports/preview_train.json"))
    p.add_argument("--base", type=Path, default=BASE)
    p.add_argument("--models", type=Path, default=MODEL)
    p.add_argument("--out", type=Path, default=Path("reports/preview_test.json"))
    run(p.parse_args())
