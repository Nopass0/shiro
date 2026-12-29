"""Проверить действия по каждой строке журнала и собрать сводку по окнам."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from bench.office_choices_native import MODES, summary
from integrations.office.counts import name


def confirm(ok):
    if not ok:
        raise ValueError("Нарушена согласованность журнала")


def audit(folder):
    data = (folder / "result.json").read_bytes()
    doc = json.loads(data)
    scenarios = doc["scenarios"]
    compact = summary(scenarios)
    confirm(compact == doc["summary"])
    per_mode = {
        mode: summary([s for s in scenarios if s["mode"] == mode]) for mode in MODES
    }
    confirm(per_mode == doc["modes"])
    serial = hashlib.sha256()
    states = Counter()
    tasks = Counter()
    misses = []
    totals = Counter()
    for task in scenarios:
        trace = task["steps"]
        expected = sorted(task["wanted"])
        actual = sorted(task["actual"])
        presses = task["pressed"]
        errors = sum(p not in expected for p in presses)
        confirm(errors == task["wrong"])
        undo = bool(task["mode"] == "undo" and expected)
        final = trace[-1]["state"]
        states[final] += 1
        good = (
            actual == expected
            and len(presses) == len(expected) + int(undo)
            and not errors
            and (
                not expected
                and final not in ("click", "done")
                or expected
                and final == "done"
            )
        )
        confirm(bool(good) == task["ok"])
        if not good:
            misses.append(
                {"frame": trace[-1]["frame"], "reason": final, "rule": task["rule"]}
            )
        elif expected and undo:
            totals["recovered"] += 1
        if not expected:
            totals["negative"] += 1
            totals["blocked"] += int(not presses and not actual)
        source = {name(k): q for k, q in task["source"]}
        for i, entry in enumerate(trace):
            fn = entry["frame"]
            confirm(bool(re.fullmatch(r"\d{2}-\d{2}-\d.png", fn)))
            blob = (folder / fn).read_bytes()
            confirm(blob[:8] == b"\x89PNG\r\n\x1a\n")
            serial.update(blob)
            proposal = entry.get("proposal", [])
            redraw = entry.get("redraw")
            if redraw:
                import cv2
                import numpy as np

                img = cv2.imdecode(np.frombuffer(blob, np.uint8), cv2.IMREAD_COLOR)
                stable = bool(redraw["stable"])
                confirm(redraw["new"] != redraw["old"] and stable == entry["confirmed"])
                confirm(not stable or bool(redraw["same_proposal"]))
                confirm(
                    hashlib.sha256(img.tobytes()).hexdigest()
                    == redraw["new" if stable else "old"]
                )
                totals["redraw"] += 1
                totals["redraw_verified"] += int(stable)
            if i == 0:
                if len(proposal) == len(task["visible"]):
                    for item, label, value in zip(
                        proposal, task["names"], task["visible"], strict=True
                    ):
                        totals["read"] += int(
                            name(item["label"]) == name(label)
                            and str(item["number"]) == value
                        )
                        totals["reported"] += 1
                totals["known"] += sum(bool(v) for v in task["visible"])
            if entry["state"] == "click" and entry.get("confirmed", True):
                confirm(i < len(presses))
                confirm(name(presses[i]) == name(entry["label"]))
                if "confirmed" in entry:
                    totals["rechecked"] += 1
            if entry["state"] not in ("done", "click"):
                continue
            confirm(len(proposal) == len(source))
            observed = {name(row["label"]): row["number"] for row in proposal}
            confirm(observed == source)
            selected = {name(row["label"]) for row in proposal if row["selected"]}
            confirm(selected == {name(s) for s in expected})
            checked = {name(row["label"]) for row in proposal if row["checked"]}
            confirm(checked <= selected and len(checked) == entry["checked"])
            if entry["state"] == "click":
                pick = [
                    r for r in proposal if (r["x"], r["y"]) == (entry["x"], entry["y"])
                ]
                confirm(
                    len(pick) == 1 and pick[0]["selected"] and not pick[0]["checked"]
                )
                confirm(name(pick[0]["label"]) == name(entry["label"]))
            totals["frames_verified"] += 1
        tasks[task["rule"], bool(good)] += 1
    return {
        "seed": doc["seed"],
        "build": doc["build"],
        "renderer": doc["renderer"],
        "result_sha256": hashlib.sha256(data).hexdigest(),
        "frames_sha256": serial.hexdigest(),
        "weights": doc["weights"],
        "summary": compact,
        "modes": per_mode,
        "decisions": dict(states),
        "checks": dict(totals),
        "misses": misses,
        "rules": {
            r: {"exact": tasks[r, True], "total": tasks[r, True] + tasks[r, False]}
            for r in sorted({k[0] for k in tasks})
        },
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument(
        "--run", action="append", nargs=2, required=True, metavar=("NAME", "FOLDER")
    )
    a = cli.parse_args()
    rows = {}
    for title, folder in a.run:
        rows[title] = audit(Path(folder))
        print(title, rows[title]["summary"], rows[title]["checks"], flush=True)
    a.out.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
