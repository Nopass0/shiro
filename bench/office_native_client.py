"""Кадры служебного прогона Windows. Модуль не входит в клиентский комплект."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from integrations.office.pair_check import analyze, disable_network
from integrations.office.pair_win import KINDS, check, regular
from integrations.office.statement import MAX_COMMAND

from .office_outbox import MARKER, column_data, generate, source_for

BASE = Path("staging/office-columns")
TRANSFER = os.getenv("SHIRO_PAIR_TRANSFER") == "1"
if TRANSFER:
    from . import office_pair_transfer as linked

    BASE = Path("staging") / linked.FOLDER


def local_program():
    check(
        os.name == "nt"
        and os.getenv("RUNNER_OS") == "Windows"
        and os.getenv("GITHUB_ACTIONS") == "true",
        "ci",
    )
    root = Path(os.environ["RUNNER_TEMP"]).resolve(strict=True)
    program = Path(os.environ["CALC_PROGRAM"]).resolve(strict=True)
    check(
        program == root / "shiro-libreoffice" / "unpacked" / "office" / "program",
        "installation",
    )
    check(
        regular(BASE.absolute(), directory=True)
        and (BASE / "fixture").read_bytes() == (linked.MARKER if TRANSFER else MARKER),
        "fixture",
    )
    return program


def run():
    program = local_program()
    if TRANSFER:
        seed = json.loads((BASE / "source.json").read_bytes())["seed"]
        check(type(seed) is int and 1_000_000 <= seed < 990_000_000, "seed")
        expected = generate(linked.summary(seed), linked.CHOSEN)
    else:
        seed = int((BASE / "seed.txt").read_text(encoding="ascii"))
        expected = generate(column_data(seed), source_for("columns")[1])
    sys.addaudithook(disable_network)
    raw = sys.stdin.buffer.read(MAX_COMMAND + 1)
    check(1 < len(raw) <= MAX_COMMAND and raw.endswith(b"\n"), "input")
    packet = json.loads(raw)
    # Кадры разрешены только для обеих побайтово совпавших синтетических сводок.
    check(packet == dict(zip(("summary", "report"), expected, strict=True)), "scope")
    scratch = Path(os.environ["SHIRO_PAIR_TEMP"])
    check(
        regular(scratch, directory=True) and scratch.name.startswith("Shiro-Office-"),
        "scratch",
    )
    evidence = BASE / "apps"
    interrupted = evidence.is_dir()
    if not interrupted:
        evidence.mkdir()
    check(regular(evidence.absolute(), directory=True), "evidence")
    readings = []
    start = time.perf_counter()

    def observer(name, frame, take, ready):
        if not ready:
            return
        if interrupted:
            # Сигнал драйверу о первом реально открытом окне. Ожидание
            # относится только к тесту прерывания. Рабочий модуль не ждёт.
            with (evidence / "interrupt.txt").open("x", encoding="ascii") as f:
                f.write(scratch.name)
            time.sleep(8)
            raise RuntimeError("Драйвер не прервал открытое окно")
        if not any(r["app"] == name for r in readings):
            readings.append(
                {
                    "app": name,
                    "shown_ms": round((time.perf_counter() - start) * 1000),
                    "take": take,
                }
            )

    def observe(name, frame, takes):
        check(name in KINDS and not interrupted, "capture")
        image = cv2.imencode(".png", frame)[1].tobytes()
        with (evidence / (name + ".png")).open("xb") as f:
            f.write(image)
        item = next(d for d in readings if d["app"] == name)
        item.update(takes=takes, sha256=hashlib.sha256(image).hexdigest())

    result = analyze(packet, scratch, program, evidence=observe, observe=observer)
    check(not interrupted, "interrupt")
    with (evidence / "captured.json").open("x", encoding="utf8") as f:
        json.dump(
            {
                "ms": round((time.perf_counter() - start) * 1000),
                "windows": readings,
                "result": result,
            },
            f,
            indent=2,
        )
    with (evidence / "finished.txt").open("x", encoding="ascii") as f:
        f.write(scratch.name)
    sys.stdout.buffer.write(json.dumps(result, separators=(",", ":")).encode("ascii"))


def verify_windows(folder, files):
    from integrations.office.pair_pixels import WindowTable, cents

    path = folder / "apps"
    capture = json.loads((path / "captured.json").read_bytes())
    reader = WindowTable()
    out = capture["result"]
    check(
        out["summary"] == files["summary"] and out["report"] == files["document"],
        "digest",
    )
    check([p["app"] for p in capture["windows"]] == list(KINDS), "order")
    check(0 < capture["ms"] <= 42000, "duration")
    expected = [
        [{"kind": "amount", "cents": cents(value)} for value in row[1:]]
        for row in files["totals"]
    ]
    for item in capture["windows"]:
        kind = item["app"]
        png = (path / (kind + ".png")).read_bytes()
        check(
            len(png) < (4 << 20) and hashlib.sha256(png).hexdigest() == item["sha256"],
            "capture",
        )
        check(
            0 < item["shown_ms"] <= capture["ms"]
            and 1 <= item["take"] < item["takes"] <= 512,
            "timing",
        )
        image = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
        check(reader.read(image, kind) == out[kind.lower()] == expected, "reading")
    return {"windows": capture["windows"], "elapsed_ms": capture["ms"], "removed": True}


if __name__ == "__main__":
    run()
