"""Сравнение двух маршрутов чтения на строго одинаковых кадрах окна."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np

from integrations.office.choices import CaptionCache, Choice
from integrations.office.review import without_focus


def ms(rows, key):
    durations = [row[key] for row in rows]
    return {
        "median": round(float(np.median(durations)), 3),
        "p95": round(float(np.percentile(durations, 95)), 3),
        "sum": round(float(sum(durations)), 3),
    }


def measure(rows):
    return {
        "frames": len(rows),
        "hits": sum(r["hit"] for r in rows),
        "labels": sum(r["labels"] for r in rows),
        "mismatches": sum(r["different"] for r in rows),
        "cpu_ms": {k: ms(rows, k) for k in ("original", "cached")},
        "wall_ms": {k: ms(rows, k + "_wall") for k in ("original", "cached")},
    }


def compare(folder, model):
    pages = json.loads((folder / "result.json").read_bytes())["scenarios"]
    timings = []
    digest = hashlib.sha256()
    differences = []
    for page in pages:
        cache = CaptionCache(model)
        for i, step in enumerate(page["steps"]):
            file = folder / step["frame"]
            data = file.read_bytes()
            digest.update(data)
            frame = without_focus(
                cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            )
            values, row = {}, {"first": i == 0}
            last = cache.values
            work = [("original", model.scan), ("cached", cache.scan)]
            for key, reader in work[:: 1 if len(timings) % 2 else -1]:
                t = time.perf_counter_ns()
                u = time.thread_time_ns()
                values[key] = reader(frame)
                row[key] = (time.thread_time_ns() - u) / 1e6
                row[key + "_wall"] = (time.perf_counter_ns() - t) / 1e6
            row["labels"] = len(values["original"])
            row["hit"] = bool(last and cache.values is last)
            row["different"] = values["original"] != values["cached"]
            if row["different"]:
                differences.append(file.name)
            timings.append(row)
        cache.clear()
    print(folder.name, measure(timings), flush=True)
    return {
        "images_sha256": digest.hexdigest(),
        "all": measure(timings),
        "cold": measure([t for t in timings if t["first"]]),
        "after_click": measure([t for t in timings if not t["first"]]),
        "different": differences,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("input", nargs="+", type=Path)
    args = cli.parse_args()
    model = Choice()
    results = {}
    for root in args.input:
        if (root / "result.json").is_file():
            results[root.name] = compare(root, model)
        else:
            for folder in sorted(root.glob("*/result.json")):
                results[root.name + "/" + folder.parent.name] = compare(
                    folder.parent, model
                )
        args.out.write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    if any(r["different"] for r in results.values()):
        raise SystemExit("Проверка не пройдена.")


if __name__ == "__main__":
    main()
