"""Свести результаты запуска учебных окон и независимо проверить критерии."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from bench.office_choices_native import summary


def inspect(folder):
    report = (folder / "result.json").read_bytes()
    data = json.loads(report)
    cases = data["scenarios"]
    statistics = summary(cases)
    if statistics != data["summary"]:
        raise ValueError("Итоговые счётчики не согласуются с действиями.")
    frames = set()
    digest = hashlib.sha256()
    causes, failures = Counter(), []
    extra, undo_exact, duplicates = 0, 0, 0
    for row in cases:
        needed = sorted(row["wanted"])
        steps = row["steps"]
        last = steps[-1]["state"]
        inputs = row["pressed"]
        undo = bool(needed) and row["mode"] == "undo"
        budget = len(needed) + int(undo)
        off_target = sum(label not in needed for label in inputs)
        extra += max(0, len(inputs) - budget)
        allowed = Counter(needed)
        if undo and inputs and inputs[0] in needed:
            allowed[inputs[0]] += 1
        duplicates += sum(
            max(0, inputs.count(label) - n) for label, n in allowed.items()
        )
        valid = (
            len(inputs) == budget
            and off_target == 0
            and sorted(row["actual"]) == needed
            and (last == "done" if needed else last not in ("done", "click"))
        )
        if row["ok"] != valid or row["wrong"] != off_target:
            raise ValueError("Результат формы расходится с фактическими отметками.")
        if len(inputs) != len(steps) - 1 or any(
            s["state"] != "click" for s in steps[:-1]
        ):
            raise ValueError("У действий нет ответов.")
        if valid and undo:
            undo_exact += 1
        if not valid:
            causes[last] += 1
            failures.append({"step": steps[-1]["frame"], "reason": last})
        for s in steps:
            name = s["frame"]
            if Path(name).name != name or not name.endswith(".png") or name in frames:
                raise ValueError("Повтор или неверное имя кадра.")
            pixels = (folder / name).read_bytes()
            if pixels[:8] != b"\x89PNG\r\n\x1a\n":
                raise ValueError("Повреждённый снимок.")
            digest.update(
                name.encode("ascii") + b"\0" + hashlib.sha256(pixels).digest()
            )
            frames.add(name)
    if {p.name for p in folder.glob("*.png")} != frames:
        raise ValueError("Есть кадры без записи действия.")
    first = [r["steps"][0]["ms"] for r in cases]
    others = [s["ms"] for r in cases for s in r["steps"][1:]]

    def latency(arr):
        if not arr:
            return None
        return {
            "n": len(arr),
            "median_ms": round(float(np.median(arr)), 3),
            "p95_ms": round(float(np.percentile(arr, 95)), 3),
        }

    return {
        "renderer": data["renderer"],
        "build": data["build"],
        "set": "scope"
        if data.get("scope")
        else "contrast"
        if data.get("contrast")
        else "challenge"
        if data.get("challenge")
        else "fresh"
        if data.get("fresh")
        else "pilot",
        "seed": data["seed"],
        "weights": data["weights"],
        "result_sha256": hashlib.sha256(report).hexdigest(),
        "ordered_png_digest": digest.hexdigest(),
        "summary": statistics,
        "negative": sum(not row["wanted"] for row in cases),
        "negative_exact": sum(row["ok"] and not row["wanted"] for row in cases),
        "beyond_budget": extra,
        "duplicate_target_presses": duplicates,
        "recovered_first_reset": undo_exact,
        "first": latency(first),
        "following": latency(others),
        "modes": {
            mode: summary([row for row in cases if row["mode"] == mode])
            for mode in sorted({row["mode"] for row in cases})
        },
        "profiles": {
            font: summary([row for row in cases if row["style"][0] == font])
            for font in sorted({row["style"][0] for row in cases})
        },
        "failure_reasons": dict(causes),
        "failures": failures,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--run", nargs=3, metavar=("ID", "REV", "DIR"), action="append", required=True
    )
    args = ap.parse_args()
    data = {
        "clock": "От готовой матрицы BGR до решения. Без IPC, ввода, перерисовки и записи файлов.",
        "wrong": "Число событий вне запрошенного набора, даже если итог затем исправлен.",
        "beyond_budget": "Все события сверх требуемого количества, включая повторы по нужным пунктам.",
        "duplicate_target_presses": "Повторы одного пункта сверх допустимого, с учётом первого сброса в режиме undo.",
        "series": [
            {"run": int(identifier), "revision": revision, **inspect(Path(folder))}
            for identifier, revision, folder in args.run
        ],
    }
    args.out.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
