"""Один вызов клиента для всех запросов с удалёнными эталонами.

Протокол первого запуска содержит ответы по порядку. Поля и полные команды
в журнал не попадают. Для повторов указывают отдельный выходной файл.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from bench.office_intent_score import report


def sha(path: Path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(binary: Path, dataset: Path, expected: str, output: Path):
    if sha(dataset) != expected:
        raise ValueError("Набор не совпадает с предварительной контрольной суммой.")
    paths = [
        "src/deskwork/sheet/compare/intent.rs",
        "src/deskwork/sheet/compare/intent/phrasing.rs",
        "src/deskwork/sheet/compare/condition.rs",
        "src/deskwork/sheet/compare/memory.rs",
        "src/deskwork/sheet/compare/roles.rs",
        "src/deskwork/sheet/compare/word_order.rs",
        "src/deskwork/sheet/compare/declension.rs",
        "src/deskwork/sheet/compare/inflect.rs",
        "tests/deskwork/intent.rs",
        "bench/office_order_blind.py",
        "bench/office_intent_score.py",
        "models/office-fields.bin",
        "models/office-inflect.bin",
        "models/office-endings.bin",
        "models/office-declension.bin",
        "models/office-short-roots.bin",
        "models/office-order.bin",
    ]
    repo = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *paths], check=True)
    hashes = {p: sha(Path(p)) for p in paths}
    version = sha(binary)
    meta = {
        "commit": repo,
        "inputs": hashes,
        "binary": version,
        "mode": "full",
        "expected_sha256": expected,
    }
    with output.open("x", encoding="utf8") as target:
        result = report(binary, dataset, "full")
        if (
            sha(dataset) != expected
            or sha(binary) != version
            or any(sha(Path(p)) != h for p, h in hashes.items())
        ):
            raise RuntimeError("Вход изменился во время проверки.")
        target.write(
            json.dumps({**meta, **result}, ensure_ascii=False, indent=2) + "\n"
        )
    return {k: v for k, v in result.items() if k != "details"}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary", type=Path)
    p.add_argument("dataset", type=Path)
    p.add_argument("expected")
    p.add_argument("output", type=Path)
    print(record(**vars(p.parse_args())))
