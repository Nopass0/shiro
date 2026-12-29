"""Зрительный выбор ячеек, ввод, исправление и проверка в Windows Calc."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
from pathlib import Path

import cv2

from bench.office_calc_eval import EARLIER, REGIMES, evaluate, generated, summary
from bench.office_calc_msi import DIGEST
from bench.office_calc_window import isolated
from shira.calc_view import NativeAgent, NativePlanner


def cases(suite):
    if suite == "native":
        return [
            *((seed, "transfer") for seed in EARLIER),
            *zip(random.Random(7271409).sample(range(2**30), 6), REGIMES, strict=True),
        ]
    if suite == "holdout":
        return list(
            zip(
                random.Random(17349187).sample(range(2**30), 24),
                REGIMES * 4,
                strict=True,
            )
        )
    raise ValueError("Неизвестный набор книг.")


def run(suite, folder):
    cv2.setNumThreads(1)
    folder.mkdir(exist_ok=False, parents=True)
    planner = NativePlanner()
    results = []
    ticks = []
    report = {
        "scope": "Windows Server 2025. Каждая учебная книга в отдельном окне LibreOffice Calc. У агента только список нужных колонок и снимок клиентской области. При исправлении реально подаются адресные события мыши, цифры, Enter и F3 для сохранения. Неизменённый файл проверяется без перезаписи. Время решения исключает получение кадра и ввод. Полное время включает запуск процесса Calc, снимки и сохранение, без независимого сравнения XML с эталоном.",
        "suite": suite,
        "platform": platform.platform(),
        "calc": "LibreOffice Calc 26.8.4 x86-64",
        "msi_sha256": DIGEST,
        "model_sha256": {
            name: hashlib.sha256(Path("models", name).read_bytes()).hexdigest()
            for name in ("calc_win.npz", "display.onnx")
        },
        "cases": results,
    }
    with isolated() as app:
        for i, (seed, mode) in enumerate(cases(suite)):
            print(f"Задание {i + 1}, {mode}, {seed}", flush=True)
            # 125 — заявленный zoomScale XML, не размер ячеек. Их размеры
            # и положение каждый раз заново извлекаются из пикселей.
            task = generated(app.root, seed, mode, app.zoom)
            target = folder / f"{i:03}"
            result, times = evaluate(app, planner, task, target, actor=NativeAgent)
            print(json.dumps(result, ensure_ascii=False), flush=True)
            results.append(result)
            ticks.extend(times[1:])
            report["summary"] = summary(results, ticks)
            (folder / "result.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
            )
    print(json.dumps(report["summary"], ensure_ascii=False), flush=True)
    return int(not all(row["ok"] for row in results))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", choices=("native", "holdout"), required=True)
    args = p.parse_args()
    raise SystemExit(run(args.suite, Path("staging/calc") / args.suite))


if __name__ == "__main__":
    main()
