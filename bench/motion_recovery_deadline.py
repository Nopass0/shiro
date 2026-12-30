"""Compare the portable deadline with Gates 3.0 on old and new courses."""

from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from bench import motion_recovery_audit as audit
from bench import motion_recovery_report as prior

SOURCE = prior.COURSE / "deadline_check.rs"
DEADLINE = prior.SRC / "deadline.rs"
TRIALS = {"replay": audit.FRESH, "new": {"ordinary": 67521, "wide": 96601}}
LOCK = Path("reports/motion-deadline-freeze.json")
REPORT = Path("reports/motion-deadline.json")


def protocol():
    if json.loads(audit.LOCK.read_bytes()) != audit.protocol():
        raise ValueError("Prior protocol changed")
    paths = [SOURCE, DEADLINE, Path(__file__), audit.LOCK, audit.REPORT]
    return {
        "files": {
            p.resolve().relative_to(Path.cwd()).as_posix(): prior.sha(p.read_bytes())
            for p in paths
        },
        "starts": TRIALS,
        "cards_per_block": prior.N,
        "test": "Half, Mixed and Drop freeze immediately after the first loss alarm. All schedules also freeze after tick 33 + seed mod 17 or run with no fault as a negative control. Trigger denotes the most recent fresh frame. Require zero input on stale frames, zero changed actions before the fault or on healthy runs, expiry exactly four ticks from the last fresh observation in every exposed run, and at least 75% exposure for the alarm trials.",
    }


def evaluate(items):
    z = {}
    expect = sum(2 + (r not in ("Quarter", "Full")) for r in prior.RATES) * 2 * prior.N
    if (
        len(items) != expect
        or len({(r["seed"], r["rate"], r["experiment"]) for r in items}) != expect
    ):
        raise ValueError("Missing rows")
    passed = True
    for rate in prior.RATES:
        z[rate] = {}
        for case in ("healthy", "rolling", "alarm"):
            if case == "alarm" and rate in ("Full", "Quarter"):
                continue
            scenarios = [
                r for r in items if r["rate"] == rate and r["experiment"] == case
            ]
            if len(scenarios) != prior.N * 2:
                raise ValueError("Unequal scenario sizes")
            active = [r for r in scenarios if int(r["trigger"]) > 0]
            mismatch = sum(int(r["healthy_mismatch"]) for r in scenarios)
            bad = sum(int(r["bad_input"]) for r in scenarios)

            def hist(k, active=active):
                return dict(
                    sorted(
                        Counter(
                            str(int(r[k]) - int(r["trigger"])) for r in active
                        ).items()
                    )
                )

            before = hist("old_stop")
            after = hist("new_stop")
            if case == "healthy":
                ok = not active
            else:
                ok = len(active) >= len(scenarios) * (
                    0.75 if case == "alarm" else 1
                ) and after == {"4": len(active)}
            settled = ok and not mismatch and not bad
            z[rate][case] = {
                "attempts": len(scenarios),
                "triggered": len(active),
                "before": before,
                "after": after,
                "unexpected_input": bad,
                "pre_trigger_divergence": mismatch,
                "passed": settled,
            }
            passed = passed and settled
    return {"rates": z, "paired_attempts": len(items), "passed": passed}


def run(output):
    if protocol() != json.loads(LOCK.read_bytes()):
        raise ValueError("Frozen test changed")
    with TemporaryDirectory() as d:
        binary = audit.compile_to(Path(d) / "deadline", SOURCE)
        result = {"lock": prior.sha(LOCK.read_bytes())}
        for name, pair in TRIALS.items():
            rows = []
            for seed in pair.values():
                raw = subprocess.check_output(
                    [binary, str(seed), str(prior.N)], text=True
                )
                rows += list(csv.DictReader(io.StringIO(raw)))
            result[name] = evaluate(rows)
            print(
                name, result[name]["passed"], result[name]["rates"]["Drop"], flush=True
            )
    prior.save(output, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.freeze:
        prior.save(LOCK, protocol())
    elif a.output:
        run(a.output)
    else:
        p.error("--freeze or --output")
