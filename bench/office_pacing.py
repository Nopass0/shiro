"""Проверка темпа на одинаковых маршрутах клиента со снимками и файлами."""

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

from bench.office_envelope_verify import verify


def sample(folder):
    route = verify(folder)
    edge = route["browser"]
    report = json.loads((folder / "Проверка.json").read_bytes())
    n = sum(edge["actions"].values())
    rapid = report["rapid"]
    if type(rapid) is not bool or report["delay_ms"] != (50 if rapid else 320):
        raise ValueError("Не подтверждена длительность паузы")
    if not (0 <= report["repeat_captures"] <= edge["frames"]) or (
        not rapid and report["repeat_captures"]
    ):
        raise ValueError("Неверные данные о повторных снимках")
    if not route["client"]["guided"] or n + 1 != edge["frames"]:
        raise ValueError("Нужен полный учебный сценарий с правкой")
    totals = {}
    for key, expected in [
        ("capture", n + 1),
        ("elapsed", n + 1),
        ("gate", n),
        ("dispatch", n),
    ]:
        readings = report[key + "_ms"]
        if len(readings) != expected or any(
            type(t) not in (float, int) or not math.isfinite(t) or t < 0
            for t in readings
        ):
            raise ValueError("Неполные замеры " + key)
        totals[key] = round(sum(readings), 3)
    if sum(totals.values()) > edge["elapsed_ms"] + 1:
        raise ValueError("Нарушена последовательность времени")
    raw = (folder / "Кадры" / "actions.jsonl").read_bytes()
    info = {
        "seed": edge["seed"],
        "system": edge["system"],
        "browser": edge["browser"],
        "commands_sha256": hashlib.sha256(raw).hexdigest(),
        "actions": edge["actions"],
        "checks": edge["checks"],
        "corrected": edge["corrected"],
        "client_events": {
            k: v
            for k, v in route["client"].items()
            if k not in ["frames_sha256", "elapsed_ms"]
        },
        "source": route["source"],
        "products": route["products"],
    }
    return info, {
        "mode": "rapid" if rapid else "normal",
        "delay_ms": report["delay_ms"],
        "repeated": report["repeat_captures"],
        "browser_frames_sha256": edge["frames_sha256"],
        "sheet_frames_sha256": route["client"]["frames_sha256"],
        "phases_ms": totals,
        "browser_ms": edge["elapsed_ms"],
        "handoff_ms": edge["handoff_ms"],
        "client_ms": route["client"]["elapsed_ms"],
        "total_ms": route["elapsed_ms"],
    }


def compare(folders):
    shared = None
    rows = []
    for folder in folders:
        info, row = sample(folder)
        if shared is None:
            shared = info
        if shared != info:
            raise ValueError(
                "Различаются команды, маршрут или исходные и конечные данные"
            )
        rows.append(row)
    modes = ("normal", "rapid")
    count = {k: sum(r["mode"] == k for r in rows) for k in modes}
    if not count["normal"] or count["normal"] != count["rapid"]:
        raise ValueError("Нужны равные серии двух режимов")
    summary = {
        k: {
            label: round(statistics.mean(r[label] for r in rows if r["mode"] == k), 3)
            for label in ["browser_ms", "client_ms", "total_ms"]
        }
        for k in modes
    }
    return {"matched": shared, "runs": rows, "mean": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.folders)
    with args.out.open("x", encoding="utf8") as out:
        print(json.dumps(report, ensure_ascii=False, indent=2), file=out)
    print(report["mean"])


if __name__ == "__main__":
    main()
