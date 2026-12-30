"""Collect the model selection curves without redistributing external examples."""

import json
from collections import Counter
from pathlib import Path


def write(root=Path("runs/smalltalk"), out=Path("reports/smalltalk_fit.json")):
    def summary(folder):
        experiments = {}
        path = root / folder
        items = json.loads((path / "cases.json").read_text())
        for q in sorted(path.glob("*/report.json")):
            r = json.loads(q.read_text())
            if "epochs" not in r:
                continue
            r["selected"] = r["epochs"][r["best"] - 1]
            r["curve"] = [[e["loss"], e["score"]] for e in r.pop("epochs")]
            r.pop("counts")
            experiments[q.parent.name] = r
        return {
            "data": dict(Counter(f"{a}/{b}" for a, b, *_ in items)),
            "models": experiments,
        }

    result = {"classifiers": {v: summary(v) for v in (".", "cx", "scope")}}
    result["decoders"] = {}
    for name in ("refine", "plain", "step"):
        x = json.loads((root / name / "report.json").read_text())
        x["selected"] = x["history"][x["best"] - 1]
        x["curve"] = [
            [e["loss"], *[r["correct"] for r in e["report"]]] for e in x.pop("history")
        ]
        result["decoders"][name] = x
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", "utf8")


if __name__ == "__main__":
    write()
