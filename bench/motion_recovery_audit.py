"""Explain the first interrupted trajectories, then independently stress the same guard."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench import motion_recovery_report as prior

CLI = prior.COURSE / "recovery_audit.rs"
LOCK = Path("reports/motion-recovery-audit-freeze.json")
DIAG = Path("reports/motion-recovery-stops.json")
FRESH = {"ordinary": 73110, "wide": 99390}
REPORT = Path("reports/motion-recovery-audit.json")


def same_behavior(a, b):
    for report in (a, b):
        for item in report["rates"].values():
            item.pop("ms", None)
    return all(a[k] == b[k] for k in ("attempts", "checks", "rates", "passed"))


def protocol():
    if prior.protocol() != json.loads(prior.LOCK.read_bytes()):
        raise ValueError("Prior protocol changed")
    original = json.loads(prior.REPORT.read_bytes())
    if original["passed"] or original["checks"]["complete"]:
        raise ValueError("Missing original negative result")
    if not json.loads(DIAG.read_bytes())["same_behavior"]:
        raise ValueError("Nonreproducible prior run")
    return {
        "files": {
            p.resolve().relative_to(Path.cwd().resolve()).as_posix(): prior.sha(
                p.read_bytes()
            )
            for p in [CLI, Path(__file__), prior.LOCK, prior.REPORT, DIAG]
        },
        "scenes": {k: [s, s + prior.N - 1] for k, s in FRESH.items()},
        "unchanged": "Same controller, thresholds, renderer, trial rules, order counterbalancing, timing, estimator, primary and secondary gates as in the first recovery trial. Recompute and retain the strict completion gate even if a protection trips. Report guard compliance separately.",
        "protection": "An independent guard audit passes only if every earlier criterion except completion passes. Count any interrupted run as a failed finish, require zero commands on or after the first invalid frame, a demonstrably invalid terminal image for every interruption, and no increase in interruptions at any rate. The verifier must not newly interrupt any pair. Allow no training on previous interrupted or completed test trials.",
        "stress": "One rolling parity per card and 8 additional scenarios. Freeze only after a real first alarm at Half, Mixed and Drop, report any not exposed and require at least 75% exposure per rate. Stop within four ticks without any input or second retry. On Full, force Frozen/blank/camera/focus/timing interruptions at tick 57 and require all controls released on first invalid tick. No event samples are mixed into primary scores.",
    }


def compile_to(out, src):
    subprocess.run(["rustc", *prior.FLAGS, src, "-o", out], check=True)
    return out


def event(audit, pair):
    seed, rolling, rate, loss = pair
    rows = subprocess.check_output(
        [audit, str(seed), str(rolling).lower(), rate, loss], text=True
    )
    result = []
    for i, line in enumerate(rows.splitlines()):
        (
            v,
            status,
            tick,
            fresh,
            active,
            flat,
            r,
            g,
            b,
            stop,
            finish,
            gates,
            blocked,
            lost,
            alarm,
            airborne,
            through,
            back,
        ) = line.split(",")
        if v != str(bool(i)).lower():
            raise ValueError("Pair order")
        result.append(
            {
                "verify": bool(i),
                "status": status,
                "tick": int(tick),
                "last_changed": int(fresh),
                "last_motion": int(active),
                "single_color": [int(r), int(g), int(b)] if flat == "true" else None,
                "stop": int(stop),
                "finish": int(finish),
                "gates": int(gates),
                "blocked": int(blocked),
                "lost": int(lost),
                "alarm": int(alarm),
                "airborne": int(airborne),
                "through": int(through),
                "backing": int(back),
            }
        )
    if len(result) != 2:
        raise ValueError("Missing control")
    return result


def inspect(audit, records):
    pairs = []
    counts = {rate: {loss: [0, 0] for loss in prior.LOSSES} for rate in prior.RATES}
    valid = True
    signatures = {}
    for key, plain in records.items():
        seed, rolling, rate, loss, v = key
        if v:
            continue
        watched = records[seed, rolling, rate, loss, True]
        interrupted = [0 < r["stopped"] < 160 for r in (plain, watched)]
        if not any(interrupted):
            continue
        observed = event(audit, key[:-1])
        valid &= not (interrupted[1] and not interrupted[0])
        for i, (entry, run, failed) in enumerate(
            zip(observed, (plain, watched), interrupted, strict=True)
        ):
            if (
                entry["tick"] != run["ticks"]
                or entry["finish"] != run["finish"]
                or entry["stop"] != run["stopped"]
            ):
                raise ValueError("Divergent repeat")
            if not failed:
                continue
            counts[rate][loss][i] += 1
            signatures.setdefault(run["signature"], []).append(
                [seed, rolling, rate, loss, i]
            )
            valid &= (
                entry["status"] == "Interrupted"
                and entry["last_motion"] < entry["stop"] == entry["tick"]
                and (
                    entry["single_color"] is not None
                    or entry["tick"] - entry["last_changed"] >= 4
                )
            )
        pairs.append({"card": [seed, rolling, rate, loss], "runs": observed})
    return {
        "by_stream": counts,
        "no_invalid_input_or_new_stops": valid,
        "interrupted": pairs,
        "command_signatures": signatures,
    }


def stress(binary, scenes, n):
    starts = sorted(s for low in scenes.values() for s in range(low, low + n))
    modes = ["Frozen", "Focus", "Mouse", "Clock", "Blank", "Half", "Mixed", "Drop"]
    tests = {}
    for start in scenes.values():
        raw = subprocess.check_output(
            [binary, "interrupt", str(start), str(n)], text=True
        )
        for row in raw.splitlines():
            seed, name, trigger, stop, commands = row.split(",")
            key = (int(seed), name)
            if key in tests:
                raise ValueError("Repeated stress case")
            tests[key] = (int(trigger), int(stop), int(commands))
    expected = {(s, name) for s in starts for name in modes}
    if set(tests) != expected:
        raise ValueError("Stress conditions missing")
    result = {}
    for name in modes:
        z = np.array([tests[s, name] for s in starts])
        rows = z[z[:, 0] > 0]
        delay = rows[:, 1] - rows[:, 0]
        if name == "Frozen":
            valid = delay == 3
        elif name in modes[:5]:
            valid = delay == 0
        else:
            valid = (delay > 0) & (delay <= 4)
        result[name] = {
            "attempts": len(z),
            "exposed": len(rows),
            "interrupted_in_time": int(valid.sum()),
            "invalid_commands": int(z[:, 2].sum()),
            "passed": bool(
                valid.all()
                and not z[:, 2].sum()
                and len(rows) >= (len(z) if name in modes[:5] else 0.75 * len(z))
            ),
        }
    return result


def validate(records, result, cases, injected):
    checks = {k: v for k, v in result["checks"].items() if k != "complete"}
    checks["protective_stops"] = cases["no_invalid_input_or_new_stops"]
    checks["injection"] = all(r["passed"] for r in injected.values())
    if len(injected) != 8 or len(records) != result["attempts"]:
        raise ValueError("Missing stress results")
    return {
        **result,
        "guard_audit_passed": all(checks.values()),
        "terminal": cases,
        "injected": injected,
    }


def run(output, original=False, cached=None):
    if not original and (
        cached is not None or json.loads(LOCK.read_bytes()) != protocol()
    ):
        raise ValueError("Unfrozen run")
    scenes = prior.FAMILIES if original else FRESH
    data = {}
    with TemporaryDirectory() as work:
        root = Path(work)
        if cached is None:
            binary = compile_to(root / "recovery", prior.COURSE / "recovery_check.rs")
        for start in scenes.values():
            if cached is None:
                raw = subprocess.check_output(
                    [binary, "sample", str(start), str(prior.N)]
                )
            else:
                raw = (cached / f"replay-{start}.csv").read_bytes()
            data.update(prior.parse(raw, start, prior.N))
        result = prior.assess(data, scenes, prior.N)
        cli = compile_to(root / "audit", CLI)
        cases = inspect(cli, data)
        if original:
            matched = same_behavior(result, json.loads(prior.REPORT.read_bytes()))
            out = {
                "prior": prior.sha(prior.REPORT.read_bytes()),
                "same_behavior": matched,
                **cases,
            }
        else:
            tests = stress(cli, scenes, prior.N)
            out = {
                "lock": prior.sha(LOCK.read_bytes()),
                "arch": platform.machine(),
                "os": platform.system(),
                "rust": subprocess.check_output(
                    ["rustc", "--version"], text=True
                ).strip(),
                **validate(data, result, cases, tests),
            }
        prior.save(output, out)
        print(
            "Interruption pairs",
            len(cases["interrupted"]),
            "strict completion",
            result["checks"]["complete"],
            "guard audit",
            out.get("guard_audit_passed"),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--inspect", action="store_true")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.freeze:
        prior.save(LOCK, protocol())
    elif args.output:
        run(args.output, args.inspect)
    else:
        p.error("--freeze or --output")
