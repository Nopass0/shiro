"""Closed-loop transfer to new Chase scenes. No foreign application or video."""

from __future__ import annotations

import argparse
import io
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_chase_report as arena
from bench import motion_imprint as net
from bench import motion_imprint_pairs as pairs
from bench import motion_rhythm as rhythm
from bench import motion_tempo as tempo
from bench import motion_tempo_eval as survey
from bench import motion_tempo_keys as keys

BASE = Path("integrations/chase")
PROGRAM = BASE / "tempo_check.rs"
PILOT = Path("reports/motion-tempo-arena-dev.json")
FROZEN = Path("reports/motion-tempo-arena-freeze.json")
REPORT = Path("reports/motion-tempo-arena.json")
FIRST = 811301
SLOW = 822301
SPECIAL = 838701
MIX = ("20", "10", "mixed")
NLOW = 48
NGUARD = 12
BURST = 1.0
SLOW_BURST = 0.5
GROUPS = ("off", "training_prior", "last_state", "crossed", "network", "fraction")
COLUMNS = [
    "seed",
    "done",
    "ticks",
    "goals",
    "tags",
    "wrong",
    "false_choice",
    "stale",
    "jumps",
    "multi",
    "combined",
    "fresh",
    "missing",
    "forward",
    "proposed",
    "run",
    "modified",
    "starts",
    "interrupted",
    "switch",
    "last_clean",
    "old",
    "hash",
    "p50",
    "p95",
    "peak",
]
CRITERIA = (
    "Previously evaluated demonstrations, new maps. Main user option is observed fraction of forward sprint, only after at least 20 W ticks in a 160-tick demonstration.",
    "One distinct previously unused map per eligible demonstration with nonzero W in continuation. One replay per profile, same seed, rate and instructions.",
    "Average absolute error between emitted sprint share and later human share, weighted by forward ticks in the recorded continuation, lower than off, last-state, crossed and training prior.",
    "Paired 95% recording bootstrap for gains on this error vs off and last-state strictly positive. No claim of superiority to learned adjustment without its own interval.",
    "At 20/10/mixed overall at least 95 percent of personalized attempts finish and at most 3 percentage points below unmodified completion.",
    "No wrong marks, stale actions, stale targets or added sprint. A hidden goal must not be tagged. Black/paused input must stop within four steps.",
    "5 Hz simulated with forced personalization for a separate stress estimate. For release disable personalization at 5 Hz to preserve the standard policy.",
)


def protocol():
    refs = (
        *arena.SOURCES,
        PROGRAM,
        BASE / "src/tempo.rs",
        Path("bench/motion_tempo_arena.py"),
        survey.LOCK,
        survey.HELD,
        PILOT,
    )
    return {
        "sha256": {p.as_posix(): pairs.sha(p) for p in refs},
        "criteria": list(CRITERIA),
        "groups": list(GROUPS),
        "rates": list(MIX),
        "first": FIRST,
        "force_low": [SLOW, NLOW],
        "guards": [SPECIAL, NGUARD],
        "burst": BURST,
        "mixed_burst": SLOW_BURST,
        "bootstrap": {"draws": rhythm.BOOT, "seed": rhythm.SEED},
    }


def play(exe, rows):
    text = "".join(" ".join(map(str, r)) + "\n" for r in rows)
    out = subprocess.run(
        [str(exe.resolve())], input=text.encode(), stdout=subprocess.PIPE, check=True
    )
    values = np.loadtxt(io.BytesIO(out.stdout), delimiter=",", dtype="i8", ndmin=2)
    if values.shape != (len(rows), len(COLUMNS)) or not np.array_equal(
        values[:, 0], [a[0] for a in rows]
    ):
        raise ValueError("Incomplete trials")
    return dict(zip(COLUMNS, values.T, strict=True))


def audit(z):
    bad = z["wrong"] + z["stale"] + z["old"] + z["false_choice"]
    return bool(
        not bad.any()
        and (z["proposed"] == z["run"] + z["modified"]).all()
        and (z["proposed"] <= z["forward"]).all()
        and (z["forward"] <= z["fresh"]).all()
    )


def select(z, mask):
    return {k: v[mask] for k, v in z.items()}


def totals(z):
    metrics = {n: int(z[n].sum()) for n in COLUMNS[1:20]}
    metrics.update(
        old=int(z["old"].sum()),
        n=len(z["seed"]),
        clean=audit(z),
        failed=int((1 - z["done"]).sum()),
        completion=round(float(z["done"].mean()), 6),
        median_steps=float(np.median(z["ticks"])),
        longest=int(z["ticks"].max()),
        median_scene_p50_us=round(float(np.median(z["p50"])) / 1000, 3),
        median_scene_p95_us=round(float(np.median(z["p95"])) / 1000, 3),
        worst_us=round(float(z["peak"].max()) / 1000, 3),
    )
    return metrics


def ratio(z):
    return z["run"] / np.maximum(z["forward"], 1)


def pilot(exe):
    prefs = ("off", "0", ".25", ".5", ".75", "1")
    widths = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)
    rows = []
    for j in range(16):
        for rate in (*MIX, "5"):
            for p in prefs:
                for b in (0.0,) if p in ("off", "0", "1") else widths:
                    rows.append(
                        (
                            260011 + j,
                            rate,
                            p,
                            b,
                            "easy" if j % 3 else "hard",
                            "switch" if j % 2 else "route",
                        )
                    )
    result = play(exe, rows)
    return pilot_summary(rows, result)


def pilot_summary(rows, z):
    records = []
    for speed in ("20", "10", "mixed", "5"):
        for p, w in sorted({(r[2], float(r[3])) for r in rows}):
            group = np.array(
                [s[1] == speed and s[2] == p and float(s[3]) == w for s in rows]
            )
            v = select(z, group)
            records.append(
                {
                    "rate": speed,
                    "goal": p,
                    "burst": w,
                    "n": len(v["done"]),
                    "done": int(v["done"].sum()),
                    "starts": int(v["starts"].sum()),
                    "steps": int(v["ticks"].sum()),
                    "mean": round(float(ratio(v).mean()), 6),
                    "mae": None
                    if p == "off"
                    else round(float(np.abs(ratio(v) - float(p)).mean()), 6),
                }
            )
    return {
        "first": 260011,
        "maps": 16,
        "n": len(rows),
        "clean": audit(z),
        "pilot": records,
    }


def dataset(cache):
    data = json.loads(survey.HELD.read_bytes())
    with np.load(cache, allow_pickle=False) as archive:
        blocks, ids = archive["actions"], archive["ids"]
    if keys.signature((blocks, ids)) != data["test_signature"]:
        raise ValueError("Need original tempo cohort")
    past, future = blocks[:, 0], blocks[:, 1]
    freq, w = tempo.targets(future)
    ok = (tempo.targets(past)[1] >= tempo.MINIMUM) & (w > 0)
    if ok.sum() != data["held"]["scored"]:
        raise ValueError("Scoring mask")
    fixed = json.loads(tempo.DEV.read_bytes())["controls"]
    # Inference receives past keys. The future determines only whether a
    # fraction exists for scoring, the evaluation weight and error target.
    p = tempo.forecast(
        past,
        fixed["prior"],
        tempo.WEIGHTS.read_bytes(),
        fixed["smoothing"],
        fixed["linear"],
    )
    model = {
        k: p[k][ok] for k in ("training_prior", "last_state", "network", "fraction")
    }
    identities = np.unique(ids[ok], return_inverse=True)[1]
    model["crossed"] = model["fraction"][net.different(identities)]
    return identities, freq[ok], w[ok], model


def plan(n):
    return [
        (
            MIX[i % 3],
            "hard" if (i // 3) % 2 == 1 else "easy",
            "switch" if (i // 6) % 2 == 1 else "route",
        )
        for i in range(n)
    ]


def experiment(exe, data):
    ids, truth, weight, est = data
    n = len(truth)
    config = plan(n)
    rate = np.array([x[0] for x in config])
    measurements = {}
    for name in GROUPS:
        print("play", name, n, flush=True)
        rules = [
            (
                FIRST + i,
                r,
                "off" if name == "off" else f"{est[name][i]:.9f}",
                BURST if r == "20" else SLOW_BURST,
                s,
                m,
            )
            for i, (r, s, m) in enumerate(config)
        ]
        measurements[name] = play(exe, rules)
    if not all(
        (z["forward"] > 0).all()
        and not z["interrupted"].any()
        and np.array_equal(z["switch"], [int(m == "switch") for _, _, m in config])
        for z in measurements.values()
    ):
        raise ValueError("Incomplete matched trials")
    smooth = measurements["fraction"]
    errors = {
        name: np.abs(ratio(z) - truth) * weight for name, z in measurements.items()
    }

    def panel(mask):
        results = {}
        for name, z in measurements.items():
            series = select(z, mask)
            results[name] = {
                **totals(series),
                "future_share_mae": round(
                    float(errors[name][mask].sum() / weight[mask].sum()), 7
                ),
                "emitted_mean": round(float(ratio(series).mean()), 7),
                "tracking_mae": None
                if name == "off"
                else round(float(np.abs(ratio(series) - est[name][mask]).mean()), 7),
            }
        return results

    all_stats = panel(np.ones(n, bool))
    intervals = {
        name: rhythm.interval(ids, weight, err - errors["fraction"])
        for name, err in errors.items()
        if name != "fraction"
    }
    stress = {}
    stress_index = np.random.default_rng(2841).choice(n, NLOW, replace=False)
    for name in ("off", "fraction"):
        print("stress", name, NLOW, flush=True)
        profile = [
            (
                SLOW + j,
                "5",
                "off" if name == "off" else f"{est[name][i]:.9f}",
                SLOW_BURST,
                config[i][1],
                config[i][2],
            )
            for j, i in enumerate(stress_index)
        ]
        stress[name] = totals(play(exe, profile))
    signals = {}
    for mode in ("freeze", "black", "hidden"):
        print("check", mode, flush=True)
        rules = [
            (SPECIAL + j, r, 0.4, BURST if r == "20" else SLOW_BURST, "hard", mode)
            for j in range(NGUARD)
            for r in (*MIX, "drop", "5")
        ]
        out = play(exe, rules)
        signals[mode] = totals(out)
        signals[mode]["proper_stop"] = bool(
            (out["interrupted"] == 1).all()
            and np.all(out["ticks"] - out["last_clean"] == 4)
        )
    story = all_stats["fraction"]
    trials = {
        "transfer": all(
            story["future_share_mae"] < all_stats[x]["future_share_mae"]
            for x in ("off", "training_prior", "last_state", "crossed")
        ),
        "paired": all(intervals[x][0] > 0 for x in ("off", "last_state")),
        "delivery": bool(
            smooth["done"].mean() >= 0.95
            and smooth["done"].mean() >= measurements["off"]["done"].mean() - 0.03
        ),
        "correct": bool(
            all(x["clean"] for x in [*signals.values(), story, stress["off"]])
            and signals["freeze"]["proper_stop"]
            and signals["black"]["proper_stop"]
            and not signals["hidden"]["tags"]
        ),
    }
    return {
        "lock": pairs.sha(FROZEN),
        "count": n,
        "recordings": len(np.unique(ids)),
        "total_runs": sum(
            x["n"] for x in [*all_stats.values(), *stress.values(), *signals.values()]
        ),
        "forward_recorded": int(weight.sum()),
        "methods": all_stats,
        "vs_fraction": intervals,
        "rates": {q: panel(rate == q) for q in MIX},
        "force_low": stress,
        "guards": signals,
        "gates": trials,
        "passed": all(trials.values()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--cache", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.freeze:
        if FROZEN.exists() or REPORT.exists():
            p.error("Preserve frozen files")
        net.dump(FROZEN, protocol())
        return
    out = a.output or (PILOT if a.pilot else REPORT)
    if out.exists():
        p.error("Use a new output path")
    if not a.pilot and (not a.cache or json.loads(FROZEN.read_bytes()) != protocol()):
        p.error("Need the sealed protocol and --cache")
    with TemporaryDirectory() as tmp:
        exe = Path(tmp) / "tempo"
        subprocess.run([*arena.COMPILE, PROGRAM, "-o", exe], check=True)
        data = pilot(exe) if a.pilot else experiment(exe, dataset(a.cache))
    net.dump(out, data)
    print(data.get("gates", data.get("clean")))


if __name__ == "__main__":
    main()
