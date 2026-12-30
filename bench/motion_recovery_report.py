"""Frozen closed-loop test of the Gates visual jump verifier on unseen tracks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

COURSE = Path("integrations/course")
SRC = COURSE / "src"
LOCK = Path("reports/motion-recovery-freeze.json")
DEV = Path("reports/motion-recovery-dev.json")
REPORT = Path("reports/motion-recovery-held.json")
PILOT = Path("reports/motion-recovery-pilot.json")
RATES = ["Full", "Half", "Mixed", "Drop", "Quarter"]
LOSSES = ["Off", "Before", "After"]
FAMILIES = {"ordinary": 69621, "wide": 95101}
N = 48
DRAWS = 4096
SEED = 731881
FLAGS = ["--edition=2021", "-Ctarget-cpu=x86-64", "-Copt-level=3", "-Ccodegen-units=1"]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    with path.open("x", encoding="utf8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def protocol():
    files = [SRC / f"{m}.rs" for m in ("brain", "recovery", "trial", "world", "tests")]
    files += [
        COURSE / "recovery_check.rs",
        Path("bench/motion_recovery_fit.py"),
        Path(__file__),
        DEV,
        PILOT,
        Path("shira/optim.py"),
    ]
    files += [
        Path("models/motion") / f"{m}.bin" for m in ("course", "stride", "recovery")
    ]
    paths = [f.resolve().relative_to(Path.cwd().resolve()) for f in files]
    fit = json.loads(DEV.read_bytes())
    if (
        fit["parity"]["mismatches"]
        or sha(files[-1].read_bytes()) != fit["weights_sha256"]
    ):
        raise ValueError("Unverified detector")
    return {
        "files": {f.as_posix(): sha(f.read_bytes()) for f in paths},
        "toolchain": FLAGS,
        "development": {
            "training": [21551, 21650],
            "twins": [21651, 21690],
            "pilots": [[31250, 31297], [90312, 90333], [48332, 48332]],
        },
        "test": {k: [start, start + N - 1] for k, start in FAMILIES.items()},
        "starts": ["stationary", "rolling"],
        "rates": RATES,
        "loss": LOSSES,
        "attempts": 2 * N * 2 * len(RATES) * len(LOSSES) * 2,
        "fault": "Remove the first ground-eligible jump onset within 1.95 units of the plane of gate (seed + rolling) % 3. Before and After differ in whether the normal refractory interval is consumed. No fault information reaches the verifier.",
        "primary": "For each of 10 Hz, mixed and omitted frames, pool Before and After equally. Require at least 25% fewer blocked ticks at the affected gate and faster next physical takeoff. Both paired upper 95% bounds on the mean differences must be negative. Require no reduction in finish count. Analyse all trials, including unexposed and timed out.",
        "secondary": "No new or changed command or alarms on intact runs and at 5 Hz. Same number of identified losses on the same ticks. Zero commands on stale frames, disarm by tick 160, no earlier retry than tick of first alarm, and no early return from an interrupted run. Nondecreasing finish count and no increase in blocked ticks at the affected gate at 20 Hz.",
        "scoring": "Unexposed attempts score zero delay. If the next launch or crossing is absent after exposure, charge through tick 161. Finish time is capped at 160. Resample whole seeds within each layout family including both starts and stages. Identical refresh schedules with missing callbacks and with duplicates are not independent replicates.",
        "bootstrap": {"draws": DRAWS, "seed": SEED},
    }


def parse(raw, first, size):
    text = raw.decode("ascii")
    reader = csv.DictReader(io.StringIO(text))
    result = {}
    for data in reader:
        r = {
            k: int(v)
            if k
            not in {
                "rate",
                "loss",
                "rolling",
                "verify",
                "signature",
                "reaction_ms",
                "observed_ms",
            }
            else v
            for k, v in data.items()
        }
        if r["verify"] not in ("true", "false") or r["rolling"] not in (
            "true",
            "false",
        ):
            raise ValueError("Expected boolean")
        verify = r["verify"] == "true"
        rolling = r["rolling"] == "true"
        key = (r["seed"], rolling, r["rate"], r["loss"], verify)
        gate = (r["seed"] + rolling) % 3 if r["loss"] != "Off" else 0
        if r["gate"] != gate or key in result or len(r["signature"]) != 16:
            raise ValueError("Bad pair", key)
        if not 1 <= r["ticks"] <= 160 or not (
            r["finish"] == 0 or r["ticks"] == r["finish"]
        ):
            raise ValueError("Unfinished row", key)
        for k in ("reaction_ms", "observed_ms"):
            arr = np.array(r[k].split(), dtype=float)
            if not np.isfinite(arr).all() or np.any(arr < 0):
                raise ValueError("Bad timing", key)
            r[k] = arr
        if not (
            0 < len(r["reaction_ms"]) <= r["ticks"]
            and len(r["observed_ms"]) == r["probes"]
        ):
            raise ValueError("Missing timing", key)
        r["miss"] = int(r["lost"] > 0)
        r["finish_count"] = int(r["finish"] > 0)
        r["contacts"] = int(r["contact_ticks"] > 0)
        r["alarm_count"] = int(r["alarm"] > 0)
        r["early_alarm"] = int(
            r["alarm"] > 0 and (r["lost"] == 0 or r["alarm"] <= r["lost"])
        )
        r["back_count"] = int(r["backing"] > 0)
        r["changed_count"] = int(r["changed"] > 0)
        for field in ("airborne", "through"):
            r[field + "_delay"] = (r[field] or 161) - r["lost"] if r["lost"] else 0
            r[field + "_count"] = int(r[field] > 0)
        result[key] = r
    expected = {
        (s, rolling, rate, loss, v)
        for s in range(first, first + size)
        for rolling in (False, True)
        for rate in RATES
        for loss in LOSSES
        for v in (False, True)
    }
    if set(result) != expected:
        raise ValueError("Missing attempts", len(result), len(expected))
    return result


def stats(v):
    if len(v) == 0:
        return {"n": 0}
    return {
        "n": len(v),
        "p50_p95_p99_max_ms": np.quantile(v, [0.5, 0.95, 0.99, 1]).round(6).tolist(),
        "gt50": int((v > 50).sum()),
    }


COUNTS = (
    "miss",
    "airborne_count",
    "through_count",
    "alarm_count",
    "early_alarm",
    "back_count",
    "contacts",
    "contact_ticks",
    "finish_count",
    "gates",
    "blocked",
    "hits",
    "triples",
    "leaps",
    "changed_count",
    "changed",
    "stale",
    "equal",
    "omitted",
    "probes",
    "actions",
)


def metrics(rows):
    n = len(rows)
    data = {k: sum(r[k] for r in rows) for k in COUNTS}
    for k in ("airborne_delay", "through_delay", "ticks"):
        denom = data["miss"] if k != "ticks" else n
        data["mean_" + k] = round(sum(r[k] for r in rows) / denom, 5) if denom else None
    return {"trials": n, **data}


def compare(a, b, idx):
    keys = [
        "contact_ticks",
        "airborne_delay",
        "through_delay",
        "finish_count",
        "ticks",
        "blocked",
    ]
    # Each slice contains all settings and starts belonging to the same card.
    diff = np.array([[v[k] - u[k] for k in keys] for u, v in zip(a, b, strict=True)])
    z = diff.reshape(idx.shape[1], -1, len(keys)).mean(axis=1)
    boot = z[idx].mean(axis=1)
    interval = np.stack(
        [
            np.quantile(boot, 0.025, axis=0),
            z.mean(axis=0),
            np.quantile(boot, 0.975, axis=0),
        ],
        axis=1,
    )
    return {
        "off": metrics(a),
        "on": metrics(b),
        "difference": dict(zip(keys, interval.round(6).tolist(), strict=True)),
        "paired": {
            "different_commands": sum(
                u["signature"] != v["signature"] for u, v in zip(a, b, strict=True)
            ),
            "different_losses": sum(
                u["lost"] != v["lost"] for u, v in zip(a, b, strict=True)
            ),
            "finish_gained": int((diff[:, 3] > 0).sum()),
            "finish_lost": int((diff[:, 3] < 0).sum()),
            "blocked_less": int((diff[:, 0] < 0).sum()),
            "blocked_more": int((diff[:, 0] > 0).sum()),
        },
    }


def assess(records, families, size):
    rng = np.random.default_rng(SEED)
    idx = np.concatenate(
        [
            rng.integers(n * size, (n + 1) * size, (DRAWS, size))
            for n in range(len(families))
        ],
        axis=1,
    )
    seeds = [s for first in families.values() for s in range(first, first + size)]

    def paired(rate, losses):
        return [
            [
                records[s, roll, rate, l, v]
                for s in seeds
                for roll in (False, True)
                for l in losses
            ]
            for v in (False, True)
        ]

    values = records.values()
    checks = {
        "stale": all(not r["stale"] for r in values),
        "complete": all(
            (r["finish"] and r["stopped"] == 0)
            or (r["stopped"] == 160 and r["ticks"] == 160)
            for r in values
        ),
        "armed": all(
            not r["early_alarm"] and (not r["retry"] or r["retry"] > r["alarm"] > 0)
            for r in values
        ),
        "no_loss_in_controls": all(not r["lost"] for r in values if r["loss"] == "Off"),
    }
    rates = {}
    for rate in RATES:
        sections = {loss: compare(*paired(rate, [loss]), idx) for loss in LOSSES}
        merged = paired(rate, LOSSES[1:])
        both = compare(*merged, idx)
        sections["combined"] = both
        sections["by_layout"] = {
            family: {
                "off": metrics(
                    [r for r in merged[0] if first <= r["seed"] < first + size]
                ),
                "on": metrics(
                    [r for r in merged[1] if first <= r["seed"] < first + size]
                ),
            }
            for family, first in families.items()
        }
        sections["ms"] = {
            label: stats(np.concatenate([r[col] for r in merged[i]]))
            for label, i, col in (
                ("baseline", 0, "reaction_ms"),
                ("enabled", 1, "reaction_ms"),
                ("visual_check", 1, "observed_ms"),
            )
        }
        rates[rate] = sections
        intact = sections["Off"]
        checks[rate + "_passive"] = not (
            intact["on"]["alarm_count"]
            or intact["on"]["changed"]
            or intact["paired"]["different_commands"]
        )
        checks[rate + "_exposures"] = not both["paired"]["different_losses"]
        x, y = both["off"], both["on"]
        if rate == "Quarter":
            checks[rate + "_equal"] = not (
                both["paired"]["different_commands"] or y["alarm_count"] or y["changed"]
            )
        elif rate == "Full":
            checks[rate + "_safety"] = (
                y["contact_ticks"] <= x["contact_ticks"]
                and y["finish_count"] >= x["finish_count"]
            )
        else:
            checks[rate + "_primary"] = (
                x["contact_ticks"] > 0
                and y["contact_ticks"] <= 0.75 * x["contact_ticks"]
                and y["finish_count"] >= x["finish_count"]
                and both["difference"]["contact_ticks"][2] < 0
                and both["difference"]["airborne_delay"][2] < 0
            )
    return {
        "attempts": len(records),
        "rates": rates,
        "checks": checks,
        "passed": all(checks.values()),
    }


def run(binary, output, pilot):
    if pilot:
        families, size = {"wide": 90312}, 22
        meta = {"pilot": True}
    else:
        if json.loads(LOCK.read_bytes()) != protocol():
            raise ValueError("Protocol changed")
        families, size = FAMILIES, N
        meta = {"lock": sha(LOCK.read_bytes())}
    with TemporaryDirectory() as work:
        if binary is None:
            binary = Path(work) / "recovery"
            subprocess.run(
                ["rustc", *FLAGS, COURSE / "recovery_check.rs", "-o", binary],
                check=True,
            )
        records = {}
        for start in families.values():
            raw = subprocess.check_output([binary, "sample", str(start), str(size)])
            records.update(parse(raw, start, size))
        result = assess(records, families, size)
        meta.update(
            os=platform.system(),
            arch=platform.machine(),
            rust=subprocess.check_output(["rustc", "--version"], text=True).strip(),
        )
        save(output, {**meta, **result})
        print(result["checks"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.freeze:
        save(LOCK, protocol())
    elif a.output:
        run(None, a.output, a.pilot)
    else:
        p.error("--freeze or --output is required")
