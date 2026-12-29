"""Изолированная проверка режимов цикла событий LibreOfficeKit Windows."""

from __future__ import annotations

import json
import os
from pathlib import Path

import cv2

from bench.office_calc import imported, isolated, patch, snapshot
from bench.office_web.artifacts import workbook
from shira.calc_read import Grid, Unreadable


def probe(folder, program, headers):
    # Служебные входные события по видимой сетке, без модели.
    # Проверяют только транспорт до отладки распознавания.
    book = patch(workbook("team", [("Линия", 14, 376, 17221)]), {"B3": None})
    status = {
        "initialized": False,
        "loaded": False,
        "rendered": False,
        "saved": False,
        "typed": False,
    }
    try:
        with isolated(program, headers) as (app, version):
            status.update(initialized=True, version=version)
            app.generated(book, 12)
            status["loaded"] = True
            frame = app.frame()
            snapshot(folder, "before.png", frame)
            status["rendered"] = True
            try:
                grid = Grid.locate(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            except Unreadable:
                status["grid"] = False
            else:
                status["grid"] = True
                x, y, r, b = grid.rect(2, 1)
                app.click((x + r) // 2, (y + b) // 2)
                app.type(14)
                try:
                    after, _ = app.settled(frame, timeout=1.0)
                except TimeoutError:
                    after = app.frame()
                snapshot(folder, "after.png", after)
            saved = app.save()
            status["saved"] = True
            status["typed"] = imported(saved).get("B3") == 14
    except (ValueError, RuntimeError, TimeoutError, OSError) as err:
        status["error"] = type(err).__name__
        print(f"Ошибка проверки транспорта {err}", flush=True)
    return status


def main():
    if os.name != "nt" or os.environ.get("GITHUB_ACTIONS") != "true":
        raise RuntimeError("Только отдельная тестовая машина Windows.")
    root = Path("staging/calc/probe")
    root.mkdir(exist_ok=False, parents=True)
    results = {}
    os.environ["SHIRO_CALC_TRACE"] = "1"
    for mode in ("direct", "worker", "poll"):
        print(f"Проверка диспетчера {mode}", flush=True)
        os.environ["SHIRO_CALC_LOOP"] = mode
        report = probe(
            root / mode,
            Path(os.environ["CALC_PROGRAM"]),
            Path(os.environ["CALC_HEADERS"]),
        )
        results[mode] = report
        (root / "probe.json").write_text(
            json.dumps(results, indent=2) + "\n", encoding="utf8"
        )
        print(json.dumps(report, ensure_ascii=False), flush=True)
        if report["typed"]:
            break
    choice = max(
        results,
        key=lambda name: tuple(
            results[name][key] for key in ("typed", "saved", "rendered")
        ),
    )
    if not results[choice]["rendered"]:
        raise RuntimeError("Calc не вернул первый кадр.")
    print(f"Выбран режим {choice}.")
    with Path(os.environ["GITHUB_ENV"]).open("a", encoding="utf8") as output:
        output.write(f"SHIRO_CALC_LOOP={choice}\n")


if __name__ == "__main__":
    main()
