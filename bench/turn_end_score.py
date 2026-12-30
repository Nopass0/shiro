"""Choose at most one speculative short-utterance endpoint per turn, on dev only."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from statistics import median


def parameters():
    for rule, mode, last, floor in itertools.product(
        range(6),
        ("one", "two", "both"),
        (0.55, 0.72, 0.82, 0.88, 0.92, 0.95, 0.98),
        (0.0, 0.58, 0.75, 0.88),
    ):
        yield {"rule": rule, "mode": mode, "last": last, "floor": floor}


def vote(probe, cfg):
    def enough(v):
        return v[0] and v[1] >= cfg["last"] and v[2] >= cfg["floor"]

    a, b = probe["votes"]
    if cfg["mode"] == "one":
        return enough(a)
    return enough(b) and (cfg["mode"] != "both" or enough(a))


def middle(values):
    return round(median(values), 2) if values else None


def score(rows, cfg, debit=0):
    n = base = hit = correct = fast = false = old_false = both = extra = old_late = (
        late
    ) = 0
    repeats = 0
    calls = []
    lags = []
    old = []
    diff = []
    solely = []
    for row in rows:
        onset = row["base"]
        flagged = onset is not None
        times = []
        for p in row["probes"]:
            if cfg["rule"] in p["on"]:
                calls.append(p["ms"])
                if vote(p, cfg):
                    times.append(p["t"] + debit)
        chosen = min(times, default=None)
        if not row["target"]:
            false += int(bool(times))
            old_false += int(flagged)
            extra += int(bool(times) and not flagged)
            continue
        n += 1
        if flagged:
            base += 1
            old.append(onset)
            old_late += int(onset <= 450)
        if times:
            hit += 1
            solely.append(chosen)
        if flagged or times:
            correct += 1
            fastest = min(([onset] if flagged else []) + times)
            lags.append(fastest)
            late += int(fastest <= 450)
        if flagged and times:
            both += 1
            diff.append(max(0, onset - chosen))
            fast += int(onset - chosen >= 64)
            repeats += int(onset <= chosen)
    return {
        "pos": n,
        "neg": len(rows) - n,
        "base": base,
        "base_false": old_false,
        "base_median": middle(old),
        "base_450": old_late,
        "probes": len(calls),
        "probe_median": middle(solely),
        "profile_two_median": middle(calls),
        "probe_hits": hit,
        "probe_false": false,
        "extra_false": extra,
        "both": both,
        "ahead64": fast,
        "base_first_or_same": repeats,
        "saved_median_both": middle(diff),
        "saved_total": round(sum(diff), 2),
        "hits": correct,
        "median": middle(lags),
        "within450": late,
    }


def summary(rows, cfg):
    # Sensitivity estimate only. A separate desktop run measures actual latency.
    debit = 28 if cfg["mode"] == "one" else 56
    return {
        "policy": cfg,
        "raw": score(rows, cfg),
        "assumed_ms": debit,
        "estimated": score(rows, cfg, debit),
    }


def rank(result):
    s = result["estimated"]
    # No incorrect speculative stop allowed on dev, even on a clip
    # that was already a false detection on the default path.
    return (
        s["probe_false"] == 0,
        -s["probe_false"],
        s["within450"],
        s["hits"],
        s["ahead64"],
        s["saved_total"],
        -s["probes"],
        result["policy"]["last"],
        result["policy"]["floor"],
    )


def analyse(rows, source):
    if source:
        cfg = json.loads(source.read_text())["choice"]["policy"]
        extra = {"dev_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    else:
        candidates = [summary(rows, cfg) for cfg in parameters()]
        clean = [q for q in candidates if q["raw"]["probe_false"] == 0]
        if not clean:
            raise ValueError("no viable endpoint")
        cfg = max(clean, key=rank)["policy"]
        extra = {
            "eligible": len(clean),
            "sweep": len(candidates),
            "best_by_rule": [
                max((t for t in candidates if t["policy"]["rule"] == j), key=rank)
                for j in range(6)
            ],
        }
    groups = sorted({r["group"] for r in rows})
    return {
        "split": "test" if source else "dev",
        "n": len(rows),
        "choice": summary(rows, cfg),
        "by_group": {
            k: score([r for r in rows if r["group"] == k], cfg) for k in groups
        },
        **extra,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("logs", type=Path, nargs="+")
    p.add_argument("--selection", type=Path)
    args = p.parse_args()
    rows = sorted(
        (r for path in args.logs for r in json.loads(path.read_text())),
        key=lambda r: r["i"],
    )
    expected = 1577 if args.selection else 1165
    if [r["i"] for r in rows] != list(range(expected)):
        raise ValueError(f"expected {expected} cases in order, got {len(rows)}")
    report = analyse(rows, args.selection)
    print(report["choice"])
    args.out.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
