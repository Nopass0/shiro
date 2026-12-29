"""Офлайн-проверка числа, подписи, решения и точки на каждом сохранённом кадре."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from bench.office_counts_report import audit
from integrations.office.choices import Choice
from integrations.office.counts import Guard, Inspect, name
from integrations.office.digits import Digits


def replay(folder, reader):
    checks = audit(folder)
    doc = json.loads((folder / "result.json").read_bytes())
    issues = []
    totals = Counter()
    for row in doc["scenarios"]:
        reader.clear()
        guard = Guard(row["source"], row["command"])
        wanted = {name(w) for w in row["wanted"]}
        for i, step in enumerate(row["steps"]):
            image = cv2.imdecode(
                np.frombuffer((folder / step["frame"]).read_bytes(), np.uint8),
                cv2.IMREAD_COLOR,
            )
            options = reader.inspect(image, row["command"])
            result = guard.next(options)
            complete = bool(len(options) == len(row["source"]))
            if i == 0:
                totals["first"] += 1
                totals["missing"] += int(row["rule"] == "missing")
                totals["visible"] += sum(bool(v) for v in row["visible"])
                known = 0
                if complete:
                    for prop, label, q in zip(
                        options, row["names"], row["visible"], strict=True
                    ):
                        known += int(
                            name(prop.label) == name(label) and str(prop.number) == q
                        )
                        totals["label"] += int(name(prop.label) == name(label))
                        totals["number"] += int(str(prop.number) == q)
                    totals["known"] += known
                totals["first_exact"] += int(known == len(row["source"]))
            if not wanted:
                good = result.state not in ("click", "done")
                totals["blocked"] += int(good)
            elif step["state"] == "click":
                good = (
                    result.state == "click"
                    and name(result.label) == name(step["label"])
                    and result.x == step["x"]
                    and result.y == step["y"]
                )
                totals["repeat_click"] += int(good)
            elif step["state"] == "done":
                good = result.state == "done"
                totals["repeat_done"] += int(good)
            else:
                good = (
                    i == 0 and result.state == "click" and name(result.label) in wanted
                )
                totals["new_proposal"] += int(good)
            if not good:
                issues.append({"frame": step["frame"], "state": result.state})
            totals["frames"] += 1
            totals["exact"] += int(good)
        reader.clear()
    return {
        "renderer": doc["renderer"],
        "seed": doc["seed"],
        "frames_sha256": checks["frames_sha256"],
        "totals": dict(totals),
        "issues": issues,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("input", type=Path, nargs="+")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    reader = Inspect(Choice(), Digits())
    output = {
        "weights": {
            p: hashlib.sha256((Path("models") / p).read_bytes()).hexdigest()
            for p in [
                "window_box.npz",
                "window_caption.onnx",
                "office_digits.npz",
                "office_initial.npz",
            ]
        }
    }
    for d in args.input:
        v = replay(d, reader)
        print(d.name, v["totals"], v["issues"][:12], flush=True)
        output[d.name] = v
        args.out.write_text(
            json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
