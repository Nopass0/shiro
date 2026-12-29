"""Pair runs in ABBA order and separate UI, control and callback tails."""

import argparse
import json
from pathlib import Path

from bench.race_report import stats, summary


def assess(root, inputs, prefix, order, pools=False, mixed=False):
    rows = []
    for case in ("race", "stop", "ears", "talk"):
        spec = inputs / (case + ".json")
        for i, kind in enumerate(order):
            p = root / f"{prefix}-{i}-{case}" / "result.json"
            row = summary(p, spec, False)
            if pools or mixed:
                assert row["threaded"] and row["voice_threads"] == 2 - int(kind)
                expected = 1 if mixed else row["voice_threads"]
                assert row["asr_threads"] in (None, expected)
            else:
                assert int(row["threaded"]) == int(kind)
            assert len(row["stalls_ms"]) == 3
            assert all(end - start >= 215 for start, end in row["stalls_ms"])
            assert not row["warning"]
            rows.append([i, row, p])
        for key in ("input_pcm", "voice", "duration_ms", "echo"):
            assert len({r[key] for _, r, _ in rows[-len(order) :]}) == 1
    totals = {}
    for kind in (0, 1):
        group = [(r, p) for i, r, p in rows if int(order[i]) == kind]
        events = [e for r, _ in group for e in r["mutes"]]
        fields = ("mute_ms", "asr_ms", "reply_from_asr_ms", "before_stop_ms")
        steps, delivery, late = [], [], []
        for r, p in group:
            body = json.loads(p.read_bytes())
            steps.extend(x[3] for x in body["moves"][1:])
            delivery.extend(x[2] for x in body["moves"])
            late.extend(body["audio"]["callback_late_ms"])
        labels = ("2+2", "1+1") if pools else ("serial", "parallel")
        if mixed:
            labels = ("1+2", "1+1")
        totals[labels[kind]] = {
            "speech": {
                k: {"count": len(vals), "latency": stats(vals)}
                for k in fields
                for vals in [[e[k] for e in events if e[k] is not None]]
            },
            "clarifications": sum(e["vote"] == 9 for e in events),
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
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--pools", action="store_true")
    group.add_argument("--mixed", action="store_true")
    a = ap.parse_args()
    metrics = assess(a.root, a.inputs, a.prefix, a.order, a.pools, a.mixed)
    print(json.dumps(metrics["totals"], indent=2))
    a.out.write_text(
        json.dumps(
            {"env": a.env, **metrics}, indent=2, ensure_ascii=False, allow_nan=False
        )
        + "\n",
        encoding="utf-8",
    )
