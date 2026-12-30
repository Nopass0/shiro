"""Compare two fixed routes, preserving per-request matches and class errors."""

import argparse
import hashlib
import json
from collections import Counter
from math import comb
from pathlib import Path

from bench.command_sets import cases


def differences(rows, old, new):
    assert len(rows) == len(old) == len(new)
    before = Counter()
    changes = Counter()
    events = []
    for i, ((g, _), x, y) in enumerate(zip(rows, old, new, strict=True)):
        before["correct_before"] += int(x == g)
        before["correct_after"] += int(y == g)
        before["n"] += 1
        changes["won"] += int(x != g and y == g)
        changes["lost"] += int(x == g and y != g)
        if y != x:
            events.append([i, int(g), x, y])
    m = min(changes["won"], changes["lost"])
    n = changes["won"] + changes["lost"]
    return {
        **before,
        **changes,
        "descriptive_mcnemar_p": min(
            1, 2 * sum(comb(n, k) for k in range(m + 1)) / (2**n)
        ),
        "changed": [*events],
    }


def audit(folder, version, out):
    base = folder / "trans_review.json"
    with base.open(encoding="utf-8") as f:
        live = json.load(f)
    raw = json.loads((folder / "trans_raw.json").read_text())
    rows = cases()
    z = {
        "commit": version,
        "scope": "Frozen local route and raw heads. Authored RU prompts. NEXT is active only with a prior task. No external OS actions.",
        "dev_and_transfer": {},
        "validation": {},
        "legacy90": live["legacy90"]["metrics"],
        "time": live["time"],
        "platform": live["platform"],
        "weights": live["weights_sha256"],
        "probes": live["source_sha256"],
        "encoder_bytes": live["meaning_files"],
        "isolated_action_approvals": live["controls_in_memory"],
        "ctrl_dev": live["development_controls"],
    }
    for key, pair in live["comparisons"].items():
        original, corrected = pair["base"], pair["gated"]
        result = differences(rows[key], original["predicted"], corrected["predicted"])
        result.update(before=original["metrics"], after=corrected["metrics"])
        if "joint" in corrected:
            result.update(
                numeric_steps={
                    k: corrected[k]
                    for k in (
                        "joint",
                        "expected_contexts",
                        "failed_steps_given_goal",
                        "idle_resume",
                    )
                },
                original_joint=original["joint"],
            )
        z["dev_and_transfer"][key] = result
    for name, data in raw["models"].items():
        f = folder / "request" / name
        train = json.loads((f / "request.json").read_text())
        assert (
            data["sha256"]
            == hashlib.sha256((f / "request.npz").read_bytes()).hexdigest()
        )
        metrics = {}
        for key in ("hold", "transfer", "controls"):
            scores = raw["sets"][key]["scores"][name]
            metrics[key] = [
                scores[x] for x in ("right", "wrong_action", "false_action", "miss")
            ]
        z["validation"][name] = {
            **data,
            "input": Path(train["args"]["input"]).stem,
            "steps": train["args"]["steps"],
            "test_counts_correct_wrong_false_miss": metrics,
        }
    z["training_sources"] = {
        k: json.loads((folder / f"{k}.json").read_text())
        for k in ("requests", "extended")
    }
    z["caveats"] = [
        "Validation used for checkpoint selection. 'hold' was used to diagnose and revise the generator and routing. Six contexts for a command are not independent.",
        "The same author wrote held examples and designed the model. Binomial tests assume independent discordant pairs, not established in this templated exercise.",
        "Base runs with the same command parser before the final two heads. This isolates changes made by the decision gate. No safety guarantee.",
        "The two probes used different states for 'controls'. The action review explicitly sets scene WINDOW in this first export. Per-class rows use the idle state.",
        "One-off CPU measurements under load, including interruptions. No claims about legacy laptop latency.",
    ]
    out.write_text(json.dumps(z, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for key, x in z["dev_and_transfer"].items():
        print(key, x["won"], x["lost"], x["descriptive_mcnemar_p"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--folder", type=Path, default=Path("runs/relay"))
    ap.add_argument("--version", default="fedd163")
    ap.add_argument("--out", type=Path, default=Path("reports/request_transfer.json"))
    a = ap.parse_args()
    audit(a.folder, a.version, a.out)
