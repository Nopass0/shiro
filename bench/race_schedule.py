"""Pair runs in ABBA order and separate UI, control and callback tails."""

import argparse
import json
from pathlib import Path

from bench.race_report import stats, summary


def assess(root, inputs, prefix, order):
    rows = []
    for case in ("race", "stop", "ears", "talk"):
        spec = inputs / (case + ".json")
        for i, kind in enumerate(order):
            p = root / f"{prefix}-{i}-{case}" / "result.json"
            row = summary(p, spec, False)
            assert int(row["threaded"]) == int(kind)
            assert len(row["stalls_ms"]) == 3
            assert all(end - start >= 215 for start, end in row["stalls_ms"])
            assert not row["warning"]
            rows.append([i, row, p])
        for key in ("input_pcm", "voice", "duration_ms", "echo"):
            assert len({r[key] for _, r, _ in rows[-len(order) :]}) == 1
    totals = {}
    for kind in (0, 1):
        group = [(r, p) for _, r, p in rows if int(r["threaded"]) == kind]
        steps, delivery, late = [], [], []
        for r, p in group:
            body = json.loads(p.read_bytes())
            steps.extend(x[3] for x in body["moves"][1:])
            delivery.extend(x[2] for x in body["moves"])
            late.extend(body["audio"]["callback_late_ms"])
        totals[("serial", "parallel")[kind]] = {
            "traces": len(group),
            "race_success": sum(r["final"] == "success" for r, _ in group),
            "pause": sum(r["final"] == "paused" for r, _ in group),
            "gaps": len(steps),
            "spacing_ms": stats(steps),
            "over_75": sum(s > 75 for s in steps),
            "over_150": sum(s > 150 for s in steps),
            "under_25": sum(s < 25 for s in steps),
            "tick_cost_ms": stats(delivery),
            "callbacks": len(late),
            "audio_late_ms": stats(late),
            "audio_late_over_8ms": sum(r["callbacks_late_8ms"] for r, _ in group),
        }
    return {"order": order, "totals": totals, "runs": [r for _, r, _ in rows]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--inputs", type=Path, default=Path("runs/race-audio"))
    ap.add_argument("--prefix", default="ab1")
    ap.add_argument("--order", choices=("0110", "1001"), default="0110")
    ap.add_argument("--env", required=True)
    a = ap.parse_args()
    metrics = assess(a.root, a.inputs, a.prefix, a.order)
    print(json.dumps(metrics["totals"], indent=2))
    a.out.write_text(
        json.dumps(
            {"env": a.env, **metrics}, indent=2, ensure_ascii=False, allow_nan=False
        )
        + "\n",
        encoding="utf-8",
    )
