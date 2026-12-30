"""Score all Chase trials, including maps with no forward motion.

The first sealed runner aborted before aggregation on three search-only maps.
Keep that protocol intact. Replay the same tasks, then repeat on a separate
fixed range. The only changed scoring rule is the empty-denominator penalty.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_tempo_arena as t

LOCK = Path("reports/motion-tempo-audit-freeze.json")
REPLAY = t.REPORT
CONFIRM = Path("reports/motion-tempo-confirm.json")
SEEDS = ((t.FIRST, t.SLOW, t.SPECIAL), (931301, 944301, 951701))
MODES = ("freeze", "black", "hidden")


def protocol():
    return {
        "previous_lock": t.pairs.sha(t.FROZEN),
        "audit_sha256": t.pairs.sha(Path(__file__)),
        "first": list(SEEDS[0]),
        "confirmation": list(SEEDS[1]),
        "reused": "Same 479 recorded demonstrations and continuation weights. New maps only for confirmation.",
        "amendments": [
            "The first evaluation aborted at its positive-denominator check. Keep ALL search-only maps as failures.",
            "Charge one unit of absolute error, the maximum, whenever no forward movement was emitted. Also report conditional error.",
            "Preserve all original gates, sample size, modes, rates and confidence procedure. Also check wrong commands and visual choices across all six profiles.",
        ],
    }


def loss(z, target):
    """Missing movement is maximally penalized even for a walking-only example."""
    return np.where(z["forward"] > 0, np.abs(t.ratio(z) - target), 1.0)


def measure(z, target, weights, estimate):
    yes = z["forward"] > 0
    if not yes.any() or not weights[yes].sum() or np.any(z["done"][~yes]):
        raise ValueError("Invalid denominator accounting")
    matched = t.ratio(z)[yes]
    error = loss(z, target)
    return {
        **t.totals(z),
        "without_forward": int((~yes).sum()),
        "without_weight": int(weights[~yes].sum()),
        "future_share_mae": round(float(np.average(error, weights=weights)), 7),
        "conditional_mae": round(
            float(np.average(error[yes], weights=weights[yes])), 7
        ),
        "emitted_mean": round(float(matched.mean()), 7),
        "tracking_mae": None
        if estimate is None
        else round(float(np.abs(matched - estimate[yes]).mean()), 7),
    }


def score(exe, source, confirmation, play=t.play):
    ids, future, weight, pref = source
    first, slow, guards = SEEDS[confirmation]
    n = len(future)
    config = t.plan(n)
    rates = np.array([r for r, _, _ in config])
    switches = np.array([m == "switch" for _, _, m in config])

    def group(name, index, stress=False):
        rows = []
        for j, i in enumerate(index):
            rate, hard, intent = config[i]
            if stress:
                rate = "5"
            pace = "off" if name == "off" else f"{pref[name][i]:.9f}"
            rows.append(
                (
                    (slow if stress else first) + j,
                    rate,
                    pace,
                    t.BURST if rate == "20" else t.SLOW_BURST,
                    hard,
                    intent,
                )
            )
        print("stress" if stress else "trial", name, len(rows), flush=True)
        result = play(exe, rows)
        if result["interrupted"].any() or not np.array_equal(
            result["switch"], switches[index]
        ):
            raise ValueError("Incomplete control sequence")
        return result

    z = {name: group(name, np.arange(n)) for name in t.GROUPS}

    def panel(mask):
        return {
            name: measure(
                t.select(series, mask),
                future[mask],
                weight[mask],
                None if name == "off" else pref[name][mask],
            )
            for name, series in z.items()
        }

    full = panel(np.ones(n, bool))
    errors = {name: loss(v, future) for name, v in z.items()}
    intervals = {
        name: t.rhythm.interval(ids, weight, (v - errors["fraction"]) * weight)
        for name, v in errors.items()
        if name != "fraction"
    }
    off, personal = (z[k]["done"].astype(bool) for k in ("off", "fraction"))
    transferred = {
        "finish_both": int((off & personal).sum()),
        "finish_only_with_lesson": int((~off & personal).sum()),
        "finish_only_without": int((off & ~personal).sum()),
        "finish_neither": int((~off & ~personal).sum()),
        "no_forward_in_every_profile": int(
            np.logical_and.reduce([v["forward"] == 0 for v in z.values()]).sum()
        ),
        "same_trajectory": int((z["off"]["hash"] == z["fraction"]["hash"]).sum()),
    }
    subset = np.random.default_rng(2841).choice(n, t.NLOW, replace=False)
    stress = {name: t.totals(group(name, subset, True)) for name in ("off", "fraction")}
    signals = {}
    for mode in MODES:
        rows = [
            (guards + j, r, 0.4, t.BURST if r == "20" else t.SLOW_BURST, "hard", mode)
            for j in range(t.NGUARD)
            for r in (*t.MIX, "drop", "5")
        ]
        print("guard", mode, len(rows), flush=True)
        out = play(exe, rows)
        signals[mode] = t.totals(out)
        signals[mode]["proper_stop"] = bool(
            (out["interrupted"] == 1).all()
            and np.all(out["ticks"] - out["last_clean"] == 4)
        )

    chosen = full["fraction"]
    trials = [*full.values(), *stress.values(), *signals.values()]
    gates = {
        "transfer": all(
            chosen["future_share_mae"] < full[x]["future_share_mae"]
            for x in ("off", "training_prior", "last_state", "crossed")
        ),
        "paired": all(intervals[x][0] > 0 for x in ("off", "last_state")),
        "delivery": chosen["done"] >= max(0.95 * n, full["off"]["done"] - 0.03 * n),
        "correct": all(x["clean"] for x in [*signals.values(), chosen, stress["off"]])
        and signals["freeze"]["proper_stop"]
        and signals["black"]["proper_stop"]
        and not signals["hidden"]["tags"],
        "all_profiles_clean": all(x["clean"] for x in trials),
    }
    return {
        "lock": t.pairs.sha(LOCK),
        "confirmation": confirmation,
        "count": n,
        "recordings": len(np.unique(ids)),
        "total_runs": sum(x["n"] for x in trials),
        "forward_recorded": int(weight.sum()),
        "methods": full,
        "paired_results": transferred,
        "vs_fraction": intervals,
        "rates": {r: panel(rates == r) for r in t.MIX},
        "force_low": stress,
        "guards": signals,
        "gates": gates,
        "passed": all(gates.values()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--confirmation", action="store_true")
    a = p.parse_args()
    if json.loads(t.FROZEN.read_bytes()) != t.protocol():
        p.error("Original exercise or protocol changed")
    if a.freeze:
        if any(f.exists() for f in (LOCK, REPLAY, CONFIRM)):
            p.error("Preserve prior evidence")
        t.net.dump(LOCK, protocol())
        return
    out = a.output or (CONFIRM if a.confirmation else REPLAY)
    if not a.cache or out.exists() or protocol() != json.loads(LOCK.read_bytes()):
        p.error("Need the sealed amendment, --cache and a new output file")
    with TemporaryDirectory() as tmp:
        exe = Path(tmp) / "tempo"
        subprocess.run([*t.arena.COMPILE, t.PROGRAM, "-o", exe], check=True)
        report = score(exe, t.dataset(a.cache), a.confirmation)
    t.net.dump(out, report)
    print(report["gates"])


if __name__ == "__main__":
    main()
