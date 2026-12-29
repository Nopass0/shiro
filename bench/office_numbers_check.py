"""Независимая проверка двух заданий клиента с пересчётом исходного CSV."""

import argparse
import csv
import hashlib
import io
import json
from decimal import Decimal
from pathlib import Path

from bench.office_counts_report import confirm


def audit(folder, prefix):
    raw = (folder / (prefix + "checked.json")).read_bytes()
    meta = json.loads(raw)
    source = csv.reader(io.StringIO(meta["source"]), delimiter=";", strict=True)
    names, *data, final = source
    names = names[1:]
    confirm(len(data) == 2 and len(names) == 5 and final[0] == "Итого")

    def number(v):
        return Decimal(v.replace(",", "."))

    total = [sum(number(row[j + 1]) for row in data) for j in range(len(names))]
    delta = [q - number(v) for q, v in zip(total, final[1:], strict=True)]
    if prefix == "":
        expected = "Итоги ₽ ровно -9, в письмо только расхождения"
        select = [j for j, q in enumerate(total) if q == -9]
    else:
        expected = "Итоги шт наименьшие 2, в письмо только расхождения"
        ordered = sorted(total)
        confirm(ordered[1] < ordered[2])
        select = [j for j, q in enumerate(total) if q <= ordered[1]]
    confirm(meta["question"] == expected)
    confirm(meta["selected"] == [j + 1 for j in select])
    confirm(sum(delta[j] != 0 for j in select) == meta["differences"] == 1)
    confirm(meta["captures"] == 2)
    frames = sorted(folder.glob(prefix + "кадр-*.png"))
    confirm(len(frames) == meta["captures"] + 1)
    if meta["transport"].startswith("Win32 "):
        confirm(meta["wm_printclient"] + meta["print_window"] == len(frames))
    return {
        "source_and_result_sha256": hashlib.sha256(raw).hexdigest(),
        "frames_sha256": [hashlib.sha256(p.read_bytes()).hexdigest() for p in frames],
        "transport": meta["transport"],
        "elapsed_ms": meta["elapsed_ms"],
        "question": meta["question"],
        "totals": {k: str(v) for k, v in zip(names, total, strict=True)},
        "selected": [names[j] for j in select],
        "differences": {names[j]: str(delta[j]) for j in select if delta[j]},
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    result = [audit(args.folder, prefix) for prefix in ("", "шт-")]
    args.out.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
