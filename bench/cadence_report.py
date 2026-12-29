"""Paired evaluation of the frozen pilot in the Shiro slalom environment.

Usage from the project root:
    rustc --edition=2021 -C target-cpu=x86-64 -O bench/cadence.rs -o runs/cadence/recovery
    python -m bench.cadence_report runs/cadence/test --run runs/cadence/recovery
The Rust evaluator refuses to overwrite results. With no --run, read logs only.
"""

import argparse
import csv
import hashlib
import json
import re
import subprocess
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

LOCK = Path("reports/cadence_train.json")
MODEL = Path("models/slalom_cadence.bin")
LAG = Path("models/slalom_lag.bin")
STATE = MODEL.with_suffix(".npz")
FIELDS = [
    "seed",
    "start",
    "goal",
    "tick",
    "fresh",
    "seen",
    "mask",
    "yaw",
    "pitch",
    "render_ns",
    "decide_ns",
    "frame_ns",
    "done",
    "jumps",
    "bars",
    "faults",
    "gusts",
    "state",
]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def spec(name):
    m = re.fullmatch(r"(full|repeat|zero|hold)(1|2|3|6)(0|2)(k?)", name)
    require(m, f"bad condition {name}")
    policy, period, delay, fixed = m.groups()
    return (
        "predict" if policy == "full" else policy,
        int(period),
        int(delay),
        bool(fixed),
    )


def frozen(path=LOCK, data=None):
    lock = json.loads(path.read_text(encoding="utf-8"))
    sel = lock["fit"][lock["selected"]]
    require(
        (lock["period"], lock["threshold"], lock["intervals"]) == (6, 0.33, [1, 4]),
        "clock",
    )
    require(
        sha(MODEL) == sel["binary"] and sha(STATE) == lock["npz"], "readout changed"
    )
    require(
        sha(LAG) == lock["initial"] == sel["init_sha256"], "initial adapter changed"
    )
    if data is not None:
        sums = [sha(data / name) for name in ("train-a.bin", "train-b.bin", "dev.bin")]
        require(sums == sel["files"], "training or validation data changed")
    return lock


def run(binary, name, first, n, base, dump=False):
    policy, period, delay, fixed = spec(name)
    model = MODEL if policy in ("predict", "zero") else LAG
    command = [
        binary,
        "eval",
        model,
        str(first),
        str(n),
        base,
        policy,
        str(period),
        str(delay),
        "keep" if fixed else "switch",
    ]
    if dump:
        command += ["dump"]
    subprocess.run(command, check=True)


def parity(binary, first, n=4):
    """Use independent PyTorch GRU replay of the Rust observation stream."""
    import torch

    from .train_slalom import GOALS, OBS, Reflex

    with tempfile.TemporaryDirectory() as temp:
        base = Path(temp) / "parity"
        run(binary, "full62", first, n, base, True)
        rows = np.fromfile(base.with_suffix(".float"), dtype="<f4").reshape(
            -1, OBS + GOALS
        )
        with base.with_suffix(".csv").open(encoding="utf-8") as f:
            ticks = [int(r["tick"]) for r in csv.DictReader(f)]
    require(len(rows) == len(ticks), "feature count mismatch")
    starts = np.flatnonzero(np.asarray(ticks) == 0)
    require(len(starts) == n and starts[0] == 0, "missing episode boundary")
    net = Reflex("cadence")
    with np.load(STATE, allow_pickle=False) as w:
        net.load_state_dict({k: torch.from_numpy(w[k]) for k in w.files}, strict=True)
    with torch.inference_mode():
        out = np.concatenate(
            [
                net(torch.from_numpy(clip[None, :, :OBS]))[0].numpy()[0]
                for clip in np.split(rows, starts[1:])
            ]
        )
    delta = np.abs(rows[:, OBS:] - out)
    require(float(delta.max()) < 1e-4, "Rust/PyTorch replay disagrees")
    return {
        "first": first,
        "trials": n,
        "decisions": len(rows),
        "outputs": int(out.size),
        "max_abs": float(delta.max()),
        "mean_abs": float(delta.mean()),
    }


def pct(values):
    if len(values) == 0:
        return None
    return {
        p: round(float(q) / 1e6, 6)
        for p, q in zip(
            ("p50", "p95", "p99", "max"), np.percentile(values, [50, 95, 99, 100])
        )
    }


def read(path, name, first, n):
    _, period, delay, fixed = spec(name)
    states = Counter()
    steps, optic, timing, masks, yaw = [], [], [], [], []
    sim, won, clean, faults, bars, jumps, gusts = [], [], [], [], [], [], []
    done = tick = since = old = 0
    mismatch = 0
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        require(next(reader, None) == FIELDS, "bad header")
        for row in reader:
            require(len(row) == len(FIELDS), "bad field count")
            seed, start, goal, i, fresh, seen, mask = map(int, row[:7])
            dx, dy = map(float, row[7:9])
            draw, decide, elapsed, progress, leap, crossed, hit, wind = map(
                int, row[9:17]
            )
            state = row[-1]
            trial = len(won)
            require(
                (seed, start, i) == (first + trial // 2, trial % 2, tick), "trial order"
            )
            require(goal == (start if fixed else start ^ (done & 1)), "invalid plan")
            require(fresh in (0, 1), "invalid observation")
            if period != 6:
                require(fresh == int(tick % period == 0), "wrong clock")
            if fresh:
                old, since = goal, 0
            else:
                since += 1
                require(tick and since <= 3, "stale view")
            require(old == seen, "new token leaked into stale view")
            mismatch += int(goal != seen)
            require(0 <= mask < 64 and mask & 12 != 12, "key mask")
            require(abs(dx) <= 14 and abs(dy) <= 9, "invalid motion")
            require(
                tick >= delay or (mask == 0 and dx == dy == 0), "input arrived early"
            )
            require(0 <= done <= progress <= min(6, done + 1), "invalid gate progress")
            require(
                0 <= crossed <= progress
                and min(leap, hit, wind, draw, decide, elapsed) >= 0,
                "invalid counts or clocks",
            )
            require((progress == 6) == (state == "Complete"), "bad finish")
            require(elapsed >= max(draw, decide), "invalid duration")
            require(tick < 460, "episode too long")
            timing.append((draw, decide, elapsed))
            optic.append(fresh)
            masks.append(mask)
            yaw.append(dx)
            tick += 1
            done = progress
            if state != "Running":
                require(
                    state in {"Complete", "WrongGate", "Timeout", "Edge"},
                    "bad terminal state",
                )
                states[state] += 1
                won.append(int(state == "Complete"))
                clean.append(int(state == "Complete" and hit == 0))
                sim.append(progress)
                faults.append(hit)
                jumps.append(leap)
                bars.append(crossed)
                gusts.append(wind)
                steps.append(tick)
                tick = done = since = old = 0
    require(not tick and len(won) == n and n % 2 == 0 and n > 0, "incomplete run")
    rgb, mask = np.asarray(optic, bool), np.asarray(masks)
    draw, cost, elapsed = np.asarray(timing).T
    turn = (mask & 1 != 0) & (np.abs(yaw) >= 0.75)
    return {
        "trials": n,
        "completed": sum(won),
        "collision_free": sum(clean),
        "terminal": dict(states),
        "finish_by_start": [sum(won[i::2]) for i in (0, 1)],
        "gates": sum(sim),
        "seconds_simulated": round(sum(steps) * 0.05, 3),
        "mean_seconds_completed": round(
            float(np.mean([x for x, y in zip(steps, won) if y])) * 0.05, 4
        )
        if sum(won)
        else None,
        "ticks": sum(steps),
        "rendered": int(rgb.sum()),
        "rgb_hz": round(float(20 * rgb.mean()), 4),
        "late_colour_ticks": mismatch,
        "gusts": sum(gusts),
        "contacts": sum(faults),
        "cleared": sum(bars),
        "jumps": sum(jumps),
        "forward_turn": int(turn.sum()),
        "forward_turn_jump": int((turn & (mask & 16 != 0)).sum()),
        "ms": {
            "render": pct(draw[rgb]),
            "control_rgb": pct(cost[rgb]),
            "control_gap": pct(cost[~rgb]),
            "total": pct(elapsed),
            "over_50ms": int((elapsed >= 50e6).sum()),
        },
        "outcomes": "".join(map(str, won)),
    }


def paired(a, b, *, samples=10000, seed=1786):
    """Bootstrap both start colours together. Exact sign test on non-tied tracks."""
    from math import comb

    x, y = [np.array(list(m["outcomes"]), dtype=np.int8) for m in (a, b)]
    require(len(x) == len(y) > 0 and len(x) % 2 == 0, "unpaired samples")
    diff = (x - y).reshape(-1, 2).sum(axis=1)
    plus, minus = int((diff > 0).sum()), int((diff < 0).sum())
    n = plus + minus
    chance = 2 * sum(comb(n, i) for i in range(min(plus, minus) + 1)) / 2**n
    rng = np.random.default_rng(seed)
    boot = 50 * rng.choice(diff, (samples, len(diff)), replace=True).mean(axis=1)
    return {
        "pp": round(50 * float(diff.mean()), 3),
        "ci95_pp": np.round(np.percentile(boot, [2.5, 97.5]), 3).tolist(),
        "tracks_better": plus,
        "tracks_worse": minus,
        "tracks_tied": len(diff) - n,
        "sign_p_two_sided": min(1.0, chance),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument(
        "--run", type=Path, help="generate the locked suite in a new directory"
    )
    ap.add_argument(
        "--parity", type=Path, help="Rust binary to run the GRU parity check"
    )
    ap.add_argument("--training-data", type=Path)
    ap.add_argument(
        "--no-parity",
        action="store_true",
        help="Only Rust replay, no torch import (native environment)",
    )
    ap.add_argument("--out", type=Path, default=Path("runs/cadence/report.json"))
    args = ap.parse_args()
    lock = frozen(data=args.training_data)
    first, n = lock["test"]
    if args.run:
        args.dir.mkdir(parents=True, exist_ok=False)
        for key in lock["test_modes"]:
            run(args.run.resolve(), key, first, n, args.dir / key)
    extra = args.parity or args.run
    report = {
        "first": first,
        "trials": n,
        "lock": sha(LOCK),
        "model": sha(MODEL),
        "baseline": sha(LAG),
        "bootstrap": {"samples": 10000, "seed": 1786, "unit": "seed, two starts"},
        "environment": "Shiro slalom, hard, late gust, 384x216 software RGB, 20 ticks/s",
    }
    if extra and not args.no_parity:
        report["parity"] = parity(extra.resolve(), lock["pilot"][0])
    all_modes = report["modes"] = {
        k: read(args.dir / (k + ".csv"), k, first, n) for k in lock["test_modes"]
    }
    for k, r in all_modes.items():
        print(
            k, r["completed"], r["collision_free"], r["rgb_hz"], r["ms"]["total"]["p95"]
        )
    comparisons = [
        ("full62", "repeat12 repeat22 repeat32 repeat62 full22 full32"),
        ("full60", "repeat10 repeat20 repeat30 repeat60 full20 full30"),
        ("full32", "repeat32 hold32 zero32"),
        ("full30", "repeat30"),
        ("full22", "repeat22"),
        ("full20", "repeat20"),
    ]
    report["paired"] = {
        a + "-" + b: paired(all_modes[a], all_modes[b])
        for a, others in comparisons
        for b in others.split()
    }
    args.out.parent.mkdir(exist_ok=True, parents=True)
    args.out.write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
