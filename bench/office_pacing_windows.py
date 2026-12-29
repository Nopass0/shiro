"""Сверить обычную запись Windows с повторениями быстрых решений."""

import argparse
import hashlib
import itertools
import json
import statistics
from pathlib import Path

from bench.office_envelope_verify import verify
from bench.office_pacing import sample


def profile(folder, *, baseline=False):
    record = verify(folder)
    if record != json.loads((folder / "verified.json").read_bytes()):
        raise ValueError("Локальная проверка не совпала с проверкой Windows")
    proof = json.loads((folder / "Проверка.json").read_bytes())
    if (
        not record["client"]["guided"]
        or proof["system"] != "Windows"
        or proof["width"] != 1280
        or proof["height"] != 800
    ):
        raise ValueError("Нужна штатная запись клиента")
    browser = record["browser"]
    web = (folder / "Кадры" / "actions.jsonl").read_bytes()
    key = {
        "commands_sha256": hashlib.sha256(web).hexdigest(),
        "source": record["source"],
        "products": record["products"],
        "actions": browser["actions"],
        "seed": browser["seed"],
        "version": browser["browser"],
    }
    details = json.loads((folder / "route.json").read_bytes())["events"]
    scans = [
        e["ms"] for e in details if e["kind"] == "frame" and e["detail"]["capture"]
    ]
    if len(scans) != 4:
        raise ValueError("Нужны два чтения с подтверждениями")
    proposals = details[0]["detail"]["steps_ms"]
    row = {
        "mode": "normal" if baseline else "rapid",
        "delay_ms": proof["delay_ms"],
        "browser_ms": browser["elapsed_ms"],
        "handoff_ms": browser["handoff_ms"],
        "client_ms": record["client"]["elapsed_ms"],
        "total_ms": record["elapsed_ms"],
        "screen_decision_ms": round(sum(proof["elapsed_ms"]), 3),
        "median_decision_ms": statistics.median(proof["elapsed_ms"]),
        "median_step_gap_ms": statistics.median(
            [b - a for a, b in itertools.pairwise(proposals)]
        ),
        "time_between_sheet_captures_ms": [scans[1] - scans[0], scans[3] - scans[2]],
        "edge_frames_sha256": browser["frames_sha256"],
        "client_frames_sha256": record["client"]["frames_sha256"],
    }
    if baseline:
        if proof["delay_ms"] != 320 or proof.get("rapid"):
            raise ValueError("Ожидался обычный темп")
    else:
        _, extra = sample(folder)
        if extra["mode"] != "rapid":
            raise ValueError("Ожидался быстрый темп")
        row["phases_ms"] = extra["phases_ms"]
        row["repeat_captures"] = extra["repeated"]
    return key, row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("normal", type=Path)
    p.add_argument("rapid", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    opts = p.parse_args()
    common, base = profile(opts.normal, baseline=True)
    rows = [base]
    for directory in opts.rapid:
        key, row = profile(directory)
        if key != common:
            raise ValueError("Другой маршрут или результаты")
        rows.append(row)
    result = {"matched": common, "runs": rows}
    with opts.out.open("x", encoding="utf8") as out:
        print(json.dumps(result, ensure_ascii=False, indent=2), file=out)
    print([r["total_ms"] for r in rows])


if __name__ == "__main__":
    main()
