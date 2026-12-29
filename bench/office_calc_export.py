"""Проверка официального конвертера Calc на отдельной синтетической книге."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import tempfile
from pathlib import Path

from bench.office_portable import CSV_FILTER, read
from bench.office_web.artifacts import workbook
from bench.office_web.verify import sheet_values


def export(program):
    executable = program / ("soffice.com" if os.name == "nt" else "soffice")
    if not executable.is_file():
        raise ValueError("Не найден штатный конвертер LibreOffice.")
    book = workbook("team", [("Линия", 14, 376, 17221), ("Вектор", 12, 403, 80127)])
    with tempfile.TemporaryDirectory(
        prefix="calc-export-", ignore_cleanup_errors=True
    ) as name:
        root = Path(name).resolve(strict=True)
        path = root / "input.xlsx"
        path.write_bytes(book)
        exe = executable.resolve(strict=True)
        subprocess.run(
            [
                str(exe),
                "-env:UserInstallation=" + (root / "profile").as_uri(),
                "--headless",
                "--nologo",
                "--nodefault",
                "--norestore",
                "--nofirststartwizard",
                "--convert-to",
                CSV_FILTER,
                "--outdir",
                str(root),
                str(path),
            ],
            cwd=root,
            timeout=120,
            capture_output=True,
            check=True,
        )
        values = read(root / "input.csv")
    actual = list(csv.reader(io.StringIO(values.decode("utf-8-sig"))))
    expected = [[str(x) for x in row] for row in sheet_values(book)]
    return {
        "scope": "Отдельная проверка конвертации XLSX в CSV без кликов и ввода.",
        "sha256": hashlib.sha256(values).hexdigest(),
        "cells": sum(map(len, actual)),
        "ok": actual == expected,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--program", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    try:
        status = export(args.program)
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        status = {"ok": False, "error": type(e).__name__}
    print(json.dumps(status, ensure_ascii=False), flush=True)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf8") as f:
        f.write(json.dumps(status, ensure_ascii=False, indent=2) + "\n")
    raise SystemExit(int(not status["ok"]))


if __name__ == "__main__":
    main()
