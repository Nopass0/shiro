"""Render a compact comparison from the unmodified Windows JVM artifact."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bench.motion_fresh_demo import FORE, GOLD, PALE, SEA, SKY, SOFT, Page, number


def graph(report):
    p = Page()
    p.txt(
        60,
        52,
        "ШИ́РО    /    УПРАВЛЕНИЕ ИГРОЙ    •    СРАВНЕНИЕ НА WINDOWS",
        19,
        SEA,
        True,
    )
    p.txt(1475, 52, "DRIFT   /   PACKED 3.1", 19, SOFT, True, "rm")
    p.txt(57, 115, "Время расчёта одного движения", 47, FORE, True, limit=1425)
    p.txt(
        59,
        176,
        "По 23 040 решений на вариант. Java 21, один поток модели. Входной кадр RGB 128 × 72 уже в памяти.",
        23,
        PALE,
        limit=1420,
    )
    p.box(60, 222, 855, 532)
    p.txt(90, 262, "Задержка модели без AVX, микросекунды", 26, FORE, True)
    for x, name, col in ((90, "Drift   v3", SKY), (342, "Packed   v3.1", SEA)):
        p.box(x, 305, 23, 12, col, 4)
        p.txt(x + 34, 311, name, 21, PALE)
    p.line(90, 347, 883, 347)
    jvm = report["results"]["scalar"]
    for row, index, label in (
        (0, 0, "Медиана"),
        (1, 1, "95-й процентиль"),
        (2, 3, "Максимум"),
    ):
        y = 416 + 125 * row
        if row:
            p.line(90, y - 62, 883, y - 62)
        p.txt(90, y, label, 21, FORE, True, limit=205)
        for k, (name, color) in enumerate((("drift", SKY), ("packed", SEA))):
            clock = jvm[name]["latency"]["p50_p95_p99_max_us"][index]
            w = round(clock * 480 / 880)
            line = y + ((k * 2) - 1) * 17
            p.box(309, line - 8, w, 16, color, 4)
            p.txt(325 + w, line, number(clock, 1), 20, FORE, True, limit=80)
    x = 969
    p.box(x - 27, 222, 532, 532)
    a = jvm["drift"]["means"]
    b = jvm["packed"]["means"]
    pct = 100 * (1 - b["calling_thread_cpu_us"] / a["calling_thread_cpu_us"])
    p.txt(x, 284, "На " + number(pct, 1) + "% меньше", 34, SEA, True)
    p.txt(x, 336, "процессорного времени в среднем.", 22, PALE, limit=482)
    p.txt(x, 391, "На такт выделяется около", 22, PALE)
    p.txt(
        x,
        428,
        f"{round(b['calling_thread_bytes'])} байт вместо {round(a['calling_thread_bytes'])}.",
        26,
        FORE,
        True,
    )
    p.line(x, 474, 1447, 474)
    p.txt(x, 524, "Совпало 3 200 из 3 200", 28, GOLD, True)
    p.txt(x, 574, "На проверочных кадрах совпали", 21, PALE)
    p.txt(x, 610, "все 244 признака, 50 выходов", 21, PALE)
    p.txt(x, 646, "и сами команды, в том числе", 21, PALE)
    p.txt(x, 682, "после показа игрока.", 21, PALE)
    p.line(60, 782, 1474, 782)
    p.txt(
        60,
        816,
        "Windows Server 2025 · Intel Xeon Platinum 8370C · Тестовые изображения. Время получения кадра измеряли отдельно.",
        20,
        SOFT,
        limit=1420,
    )
    return p.im


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = json.loads(Path("reports/motion-packed-windows.json").read_bytes())
    if (
        report["parity_frames_per_mode"] != 3200
        or report["timed_frames_per_process"] * report["pairs"] != 23040
    ):
        raise ValueError("Unexpected experiment")
    with args.out.open("xb") as f:
        graph(report).save(f, format="PNG")
