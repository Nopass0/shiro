"""Lock a single causal refresh test before collecting a frame of its videos."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_still_eval as replay
from bench import motion_still_fit as fit
from bench.motion_lease import sha, timings
from bench.motion_pulse_cache import TICKS
from bench.motion_pulse_cache import sha as digest
from bench.personal_timing_report import dump
from scripts import vpt_stream as source

LOCK = Path("reports/motion-still-freeze.json")
FINAL = Path("reports/motion-still-held.json")
DEVELOPMENT = Path("reports/motion-still-dev.json")
TRAINING = Path("reports/motion-still-fit.json")
PARITY = Path("reports/motion-still-parity.json")
RESERVED = [
    *[
        Path("data/vpt_" + s + ".json")
        for s in (
            "manifest",
            "expanded",
            "expanded_test",
            "followup",
            "followup_targets",
            "reaction",
            "reaction_targets",
            "reserved",
        )
    ],
    *[Path("reports/motion-" + s + ".json") for s in ("lease", "fresh", "pulse-held")],
]
# Read the publisher split and TAR headers only to choose these six.
FRESH = [
    ("c06/53913", 119, 27948544, 28102656, 25928508),
    ("c06/15596", 40, 786099200, 786508288, 29863645),
    ("c07/13665", 204, 51122176, 51758592, 32301542),
    ("c07/03383", 58, 639345664, 640152576, 89803153),
    ("c08/02959", 41, 295206400, 295417856, 7706726),
    ("c10/01528", 14, 108082688, 108761088, 7677374),
]
CAP = 10
ARMS = ("exact", "learned")
RULE = {
    "require_eligible_fraction": 0.90,
    "cancel_at_four_known": 0.95,
    "cancel_at_four_novel": 0.85,
    "held_motion_drop": 0.90,
    "excess_clean_loss": 0.02,
    "excess_perturbed_loss": 0.10,
}


def prior_records():
    for path in RESERVED:
        obj = json.loads(path.read_bytes())
        yield from (
            obj if isinstance(obj, list) else obj.get("rows", obj.get("episodes", []))
        )


def targets():
    names = {r["episode"] for r in prior_records()}
    records = [
        {
            "episode": e,
            "group": e[:3],
            "fold": "test",
            "shard": s,
            "offset": o,
            "start": t,
            "bytes": n,
        }
        for e, s, o, t, n in FRESH
    ]
    if (
        len(records) != 6
        or len({r["episode"] for r in records}) != 6
        or len({(r["group"], r["shard"]) for r in records}) != 6
        or any(r["episode"] in names or r["bytes"] > 90000000 for r in records)
        or not (set(fit.TRAIN) | set(fit.DEV)).issubset(names)
    ):
        raise ValueError("reused or invalid holdout")
    return records


def check_distinct(rows):
    prior = list(prior_records())
    for field in ("sha256", "actions_sha256", "episode"):
        seen = {row[field] for row in prior if field in row}
        for row in rows:
            if row[field] in seen:
                raise ValueError("holdout overlap", field)
            seen.add(row[field])


def parity(work, weights):
    from scripts.minecraft import compile_sources

    x = fit.data(work, "dev")
    params, threshold = fit.decode(weights.read_bytes())
    values = x["x"][x["diff"] != 0].astype(">f4")
    expected = fit.probability(values.astype("f"), params)
    with TemporaryDirectory(dir=work) as d:
        root = Path(d)
        compile_sources(
            [
                fit.CLASSES[0],
                Path("integrations/motion/still/Still.java"),
                Path("bench/StillCheck.java"),
            ],
            root,
            [],
        )
        (root / "shiro").mkdir()
        (root / "shiro" / "still.bin").write_bytes(weights.read_bytes())
        cmd = replay.jvm(root, "StillCheck", len(values))
        result = subprocess.check_output(cmd, input=values.tobytes())
    actual = np.frombuffer(result, ">f4")
    errors = (actual >= threshold) != (expected >= threshold)
    maximum = float(np.max(np.abs(actual - expected)))
    if maximum > 1e-5 or errors.any() or not np.isfinite(maximum):
        raise ValueError("JVM parity", maximum, int(errors.sum()))
    return {
        "sha256": digest(weights.read_bytes()),
        "development_pairs": int(x.size),
        "non_identical": len(values),
        "observed": int((actual >= threshold).sum()),
        "disagreements": int(errors.sum()),
        "max_abs_error": maximum,
    }


def protocol():
    weights = fit.WEIGHTS.read_bytes()
    fit.decode(weights)
    check = json.loads(PARITY.read_bytes())
    params = json.loads(TRAINING.read_bytes())
    if (
        check["sha256"] != digest(weights)
        or check["disagreements"]
        or params["sha256"] != check["sha256"]
    ):
        raise ValueError("weights or parity")
    paths = [
        *replay.SOURCES,
        *RESERVED,
        DEVELOPMENT,
        TRAINING,
        PARITY,
        Path("bench/StillCheck.java"),
        *[Path("bench/motion_still_" + f + ".py") for f in ("fit", "eval", "report")],
        Path("bench/motion_pulse_cache.py"),
        Path("scripts/vpt_stream.py"),
        Path("scripts/minecraft.py"),
        Path("shira/optim.py"),
    ]
    return {
        "controller": replay.TIMING,
        "sha256": check["sha256"],
        "files": {p.as_posix(): sha(p) for p in paths},
        "publisher_revision": source.REV,
        "split": source.SPLIT,
        "train": list(fit.TRAIN),
        "dev": list(fit.DEV),
        "targets": targets(),
        "max_windows_per_movie": CAP,
        "window": TICKS,
        "known": list(replay.MODES[1:7]),
        "novel": list(replay.MODES[7:]),
        "plan": replay.string(replay.panel(True)),
        "rates": list(replay.RATES),
        "freeze_interval": [replay.START, replay.END],
        "acceptance": RULE,
        "scope": "These are VPT replays plus injected display faults. No game, GL capture, creative jump guard, human action labels or world state. An input interval is 50 ms in simulated time.",
        "primary": "Retain at least 90% of windows to onset for each group. Require cancellation by duplicate four on at least 95% of eligible known and 85% of novel freezes. Require at least 90% fewer stale-motion ticks across both groups and no more than 2 pp extra live losses on clean streams and 10 pp on each perturbed group. Reject any output after cancellation.",
    }


def reduce_panel(raw, modes):
    base = {
        k: r
        for k, r in raw.items()
        if not k.endswith("_stop") and k.split("_", 1)[1] in modes
    }
    stress = {
        k: r
        for k, r in raw.items()
        if k.endswith("_stop") and k.split("_", 1)[1][:-5] in modes
    }
    n = sum(r["windows"] for r in stress.values())
    out = {
        "normal_windows": sum(r["windows"] for r in base.values()),
        "freeze_windows": n,
    }
    for actor in ARMS:
        standard = {
            field: sum(r[actor][field] for r in base.values())
            for field in (
                "live",
                "live_dropped",
                "held",
                "held_accepted",
                "held_motion",
                "held_any_nonzero",
                "cancelled",
            )
        }
        fixed = {
            field: sum(r[actor][field] for r in stress.values())
            for field in (
                "started",
                "cancel4",
                "cancelled_end",
                "motion_while_frozen",
                "nonzero_while_frozen",
                "accepted_while_frozen",
                "has_motion_while_frozen",
            )
        }
        out[actor] = {**standard, **fixed}
    return out


def assess(panel):
    result = {}
    for group, modes in [
        ("clean", replay.MODES[:1]),
        ("known", replay.MODES[1:7]),
        ("novel", replay.MODES[7:]),
    ]:
        r = reduce_panel(panel, modes)
        a, b = (r[key] for key in ARMS)
        if (
            not b["live"]
            or not r["freeze_windows"]
            or a["live"] != b["live"]
            or a["held"] != b["held"]
        ):
            raise ValueError("panel totals")
        r["excess_live_loss"] = (b["live_dropped"] - a["live_dropped"]) / b["live"]
        result[group] = r
    checks = {}
    old, new = 0, 0
    for name, record in result.items():
        rate = RULE["excess_clean_loss" if name == "clean" else "excess_perturbed_loss"]
        checks[name + "_live"] = record["excess_live_loss"] <= rate
        if name == "clean":
            continue
        m = record["learned"]
        checks[name + "_retained"] = (
            m["started"] >= record["freeze_windows"] * RULE["require_eligible_fraction"]
        )
        checks[name + "_timeout"] = (
            m["started"] > 0
            and m["cancel4"] >= m["started"] * RULE["cancel_at_four_" + name]
        )
        for k in ("held_motion", "motion_while_frozen"):
            old += record["exact"][k]
            new += record["learned"][k]
    checks["stale_reduction"] = (
        old > 0 and (old - new) >= old * RULE["held_motion_drop"]
    )
    result.update(
        checks=checks, pass_all=all(checks.values()), stale_motion_ticks=[old, new]
    )
    return result


def latency(records, plan):
    data = np.concatenate([d[2:] for d in records], dtype=replay.TRACE)
    result = {}
    for hz in range(4):
        use = [
            i for i, (rate, _, freeze) in enumerate(plan) if rate == hz and not freeze
        ]
        group = data[:, use]
        actors = {}
        for slot, actor in enumerate(ARMS):
            a = group["arm"][..., slot]
            # Exclude first observations, which need no RGB comparison.
            timed = a["age"] >= 0
            timed[..., 0] = False
            actors[actor] = {
                "descriptor": timings(a["feature"][timed]),
                "entire_tick": timings(a["ns"][timed]),
                "passed_tick": timings(a["ns"][timed & (a["age"] == 0)]),
            }
        result[replay.RATES[hz]] = actors
    return result


def held(work, out):
    lock = json.loads(LOCK.read_bytes())
    if lock != protocol():
        raise ValueError("protocol binding")
    if out.exists():
        raise FileExistsError(out)
    plan = replay.panel(True)
    folds = source.split()
    work.mkdir(parents=True, exist_ok=True)
    traces = []
    rows = []
    with TemporaryDirectory(dir=work) as d:
        cp = Path(d)
        replay.build(cp, fit.WEIGHTS)
        for row in targets():
            print("measure", row["episode"], flush=True)
            meta, _ = source.scan(row["group"], row["shard"], folds, row["offset"])
            if (
                any(meta[k] != v for k, v in row.items())
                or not TICKS * 3 <= meta["count"] <= 20000
            ):
                raise ValueError("episode metadata")
            z, info = replay.replay(cp, meta, plan, fit.WEIGHTS, work, CAP)
            rows.append(info)
            check_distinct(rows)
            traces.append(z)
    joined = np.concatenate(traces, dtype=replay.TRACE)
    panel = replay.evaluate(joined, plan)
    results = {
        "freeze_sha256": sha(LOCK),
        "weights": lock["sha256"],
        "per_arm_ticks": int(joined.size),
        "unique_input_windows": len(joined),
        "rows": rows,
        "assessment": assess(panel),
        "latency": latency(traces, plan),
        "conditions": panel,
        "per_movie": {
            r["episode"]: assess(replay.evaluate(z, plan))
            for r, z in zip(rows, traces, strict=True)
        },
    }
    dump(out, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["parity", "freeze", "held"])
    p.add_argument("--work", type=Path)
    p.add_argument("--out", type=Path, default=FINAL)
    a = p.parse_args()
    if a.mode == "freeze":
        dump(LOCK, protocol())
    elif a.work is None:
        p.error("supply private replay cache via --work")
    elif a.mode == "parity":
        dump(PARITY, parity(a.work, fit.WEIGHTS))
    else:
        held(a.work, a.out)
