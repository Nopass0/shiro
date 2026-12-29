"""Сжать локальные журналы учебных форм без сохранения скриншотов."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np


def summary(data):
    cases = data["results"]
    attempts = [r for r in cases if r["wanted"]]
    active = [r for r in cases if r["reply"]["hits"]]
    ms = np.array([r["ms"] for r in cases])
    profiles = []
    for p in dict.fromkeys(tuple(r["profile"]) for r in cases):
        rows = [r for r in cases if tuple(r["profile"]) == p]
        profiles.append(
            {
                "profile": p,
                "n": len(rows),
                "exact": sum(r["ok"] for r in rows),
                "failures": [
                    (r["key"], r["reply"]["reason"]) for r in rows if not r["ok"]
                ],
            }
        )
    return {
        "seed": data["seed"],
        "chromium": data["engine"],
        "n": len(cases),
        "exact": sum(r["ok"] for r in cases),
        "positive": len(attempts),
        "positive_exact": sum(r["ok"] for r in attempts),
        "negative": len(cases) - len(attempts),
        "negative_exact": sum(r["ok"] for r in cases if not r["wanted"]),
        "clicks": sum(len(r["reply"]["hits"]) for r in active),
        "off_target": sum(
            len(r["reply"]["hits"])
            - sum((Counter(r["actual"]) & Counter(r["wanted"])).values())
            for r in active
        ),
        "no_action_on_positive": sum(not r["reply"]["hits"] for r in attempts),
        "median_ms": round(float(np.median(ms)), 3),
        "p95_ms": round(float(np.percentile(ms, 95)), 3),
        "profiles": profiles,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--run", nargs=2, action="append", required=True, metavar=("NAME", "RESULTS")
    )
    args = parser.parse_args()
    train = json.loads(args.model.read_text(encoding="utf8"))
    data = {
        "training_report": args.model.name,
        "sha256": train["sha256"],
        "clock": "Linux, taskset -c 3, один поток ONNX. PNG → решение, без запуска процесса, рендера и проверки DOM.",
        "runs": {
            key: summary(
                json.loads((Path(folder) / "checks.json").read_text(encoding="utf8"))
            )
            for key, folder in args.run
        },
    }
    args.out.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
