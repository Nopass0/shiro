"""Оценка проверяемых учебных заголовков. Эталон скрыт до возврата индексов."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import tempfile
from pathlib import Path

FORMAT = {"11", "12", "21", "22", "-"}


def execute(binary: Path, records, mode="full"):
    """Проба исполняет обработчик формы Rust, не собственную реализацию."""
    with tempfile.TemporaryDirectory() as root:
        data = Path(root) / "inputs.tsv"
        rows = []
        for left, right, _, query in records:
            if any("\t" in v or "\n" in v or "\r" in v for v in (left, right, query)):
                raise ValueError("Должно быть четыре однострочных поля")
            rows.append(f"{left}\t{right}\t?\t{query}")
        data.write_text("\n".join(rows) + "\n", encoding="utf8")
        result = subprocess.run(
            [
                str(binary.resolve(strict=True)),
                "named_pair_holdout",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ],
            env={
                **os.environ,
                "SHIRO_PAIR_INTENT_BENCH": str(data),
                "SHIRO_PAIR_INTENT_MODE": mode,
            },
            timeout=60,
            capture_output=True,
            check=True,
        )
    values = []
    for line in result.stdout.decode("utf8").splitlines():
        if "INTENT\t" in line:
            idx, answer, us, query = line.split("INTENT\t", 1)[1].split("\t")
            if int(idx) != len(values) + 1 or answer not in FORMAT:
                raise ValueError("Некорректная последовательность индексов")
            values.append({"answer": answer, "us": int(us), "query": json.loads(query)})
    if len(values) != len(records):
        raise ValueError("Не все запросы прошли через Rust")
    return values


def measure(binary, rows, mode="full"):
    if not rows or any(len(r) != 4 or r[2] not in FORMAT for r in rows):
        raise ValueError("Для каждой пары нужны заголовки, индекс или отказ и команда.")
    results = execute(binary, rows, mode)
    positive = correct = refused = wrong = 0
    details = []
    for idx, (row, result) in enumerate(zip(rows, results, strict=True), 1):
        gold = row[2]
        answer = result["answer"]
        positive += gold != "-"
        correct += answer == gold != "-"
        refused += gold == answer == "-"
        wrong += answer != "-" and answer != gold
        details.append({"id": idx, "target": gold, "answer": answer})
    duration = sorted(r["us"] for r in results)
    return {
        "cases": len(rows),
        "positive": positive,
        "matched": correct,
        "needed_refusal": len(rows) - positive,
        "refused_correctly": refused,
        "wrong_choice": wrong,
        "abstained_on_positive": sum(
            r["answer"] == "-" and r["target"] != "-" for r in details
        ),
        "median_us": statistics.median(duration),
        "max_us": duration[-1],
        "details": details,
    }


def report(binary, dataset, mode="full"):
    raw = dataset.read_bytes().replace(b"\r\n", b"\n")
    rows = [s.split("\t") for s in raw.decode("utf8").splitlines()]
    return {
        "dataset_sha256_lf": hashlib.sha256(raw).hexdigest(),
        **measure(binary, rows, mode),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("dataset", type=Path)
    p.add_argument(
        "--mode",
        choices=[
            "direct",
            "forms",
            "previous",
            "grammar",
            "dictionary",
            "strict",
            "suffix",
            "control",
            "ordered",
            "full",
        ],
        default="full",
    )
    args = p.parse_args()
    print(
        json.dumps(
            report(args.binary, args.dataset, args.mode), indent=2, ensure_ascii=False
        )
    )
