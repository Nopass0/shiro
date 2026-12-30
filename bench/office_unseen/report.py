"""Сводка без исходных документов. В неудачной серии учитываются прерванные клики."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from collections import Counter
from pathlib import Path

from .__main__ import summary
from .session import verify
from .tasks import ALL
from .transport import require


def distribution(nums):
    values = sorted(nums)
    require(len(values) > 0, "Пустая выборка")
    return {
        "n": len(values),
        "median_ms": round(statistics.median(values), 3),
        "p95_ms": round(values[(95 * len(values) - 1) // 100], 3),
    }


def collect(root, job, revision, artifact):
    src = (root / "results.json").read_bytes()
    doc = json.loads(src)
    traces = doc["traces"]
    require(
        len(traces) == len(ALL) and all(t["web"]["visible"] for t in traces),
        "Серия неполна",
    )
    for i, (case, t) in enumerate(zip(ALL, traces, strict=True)):
        folder = root / f"trial-{i:02}"
        require(t == json.loads((folder / "log.json").read_bytes()), "Журнал изменён")
        if t["ok"]:
            verify(folder, case, t)
    complete = [t for t in traces if t.get("end") == "complete" and t["ok"]]
    arrivals = summary(traces)
    out = {
        "run_job": job,
        "sha": revision,
        "artifact_id": artifact,
        "results_sha256": hashlib.sha256(src).hexdigest(),
        "seed": doc["seed"],
        "platform": doc["platform"],
        "browser": sorted({t["web"]["version"] for t in traces}),
        "spoken_unique": len({t["voice"]["wav"] for t in traces if "voice" in t}),
        "positive_typed": sum("voice" not in t for t in complete),
        "positive_spoken": sum("voice" in t for t in complete),
        "reported_clicks": doc["summary"]["browser_clicks"],
        "receiver_counts": {k: v for k, v in arrivals.items() if not k.endswith("_ms")},
        "output_counts": dict(
            Counter(f for t in complete for f in t["result"]["files"])
        ),
        "unresolved": [
            {
                "id": t["index"],
                "condition": t["fault"],
                "where": t.get("end", "click"),
                "reason": t.get("native", {}).get(
                    "status", t.get("web", {}).get("stop", "page")
                ),
            }
            for t in traces
            if not t["ok"]
        ],
        "times": {
            "web_vision": distribution(
                [r["vision_ms"] for t in traces for r in t["web"]["steps"]]
            ),
            "form_vision": distribution(
                [
                    r["vision_ms"]
                    for t in traces
                    for r in t.get("native", {}).get("steps", [])
                ]
            ),
            "web_capture": distribution(
                [r["capture_ms"] for t in traces for r in t["web"]["steps"]]
            ),
            "plan": distribution([t["plan_ms"] for t in traces]),
            "complete": distribution([t["elapsed_ms"] for t in complete]),
        },
    }
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--set",
        nargs=4,
        action="append",
        required=True,
        metavar=("FOLDER", "RUN/JOB", "COMMIT", "ARTIFACT"),
    )
    args = parser.parse_args()
    runs = [collect(Path(f), job, rev, int(id)) for f, job, rev, id in args.set]
    with args.report.open("x", encoding="utf8") as f:
        print(json.dumps(runs, ensure_ascii=False, indent=2), file=f)


if __name__ == "__main__":
    main()
