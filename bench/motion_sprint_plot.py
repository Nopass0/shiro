"""Make a Russian comparison page using only the held-out aggregate counts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bench.motion_drift_plot import group, header, pct
from bench.motion_fresh_demo import FORE, GOLD, PALE, ROSE, SEA, SOFT, number


def graph(report):
    data = report["rates"]["20"]
    effects = data["recording_effects"]
    if len(effects) != 10 or report["passed"] or report["criteria"]["5"]:
        raise ValueError("Unexpected Sprint experiment")
    p = header(
        "Когда стоит отпускать клавишу бега?",
        "SPRINT",
        f"10 новых записей. После 8 секунд показа проверили {group(report['query_ticks'])} решений при 20 кадрах в секунду.",
    )
    p.box(60, 221, 846, 535)
    p.txt(90, 265, "Совпадение всех семи клавиш", 27, FORE, True)
    old = data["totals"]["drift"]["scores"]["buttons_exact"]
    new = data["totals"]["sprint"]["scores"]["buttons_exact"]
    p.txt(90, 313, f"Drift   {pct(old)}", 22, PALE, True)
    p.txt(373, 313, f"Drift с фильтром   {pct(new)}", 22, SEA, True)
    p.line(90, 351, 877, 351)
    p.txt(90, 392, "Изменение числа точных решений по записям", 23, FORE, True)
    x0, y = 138, 594
    p.line(96, y, 874, y, SOFT)
    for i, effect in enumerate(effects):
        x = x0 + 76 * i
        delta = effect["net_key_exact"]
        c = ROSE if delta < 0 else SEA if delta > 0 else SOFT
        dy = round(delta * 0.575)
        if delta:
            p.box(x - 24, y - max(0, dy), 48, max(1, abs(dy)), c, 1)
        p.txt(
            x,
            y - dy + (23 if delta < 0 else -23),
            f"{delta:+d}" if delta else "0",
            20,
            c,
            True,
            "mm",
        )
        p.txt(x, 661, f"{i + 1:02}", 18, PALE, False, "mm")
    p.line(90, 692, 877, 692)
    p.txt(
        90,
        724,
        "На четырёх записях стало хуже. Две дали большую часть выигрыша.",
        20,
        PALE,
        limit=785,
    )
    x = 962
    p.box(x - 26, 221, 538, 535)
    p.txt(x, 265, "Что отменил фильтр", 26, FORE, True)
    for i, (label, name, color) in enumerate(
        [
            ("лишних ускорения", "corrected_false", SEA),
            ("нужных ускорений", "lost_true", ROSE),
        ]
    ):
        y = 335 + 69 * i
        p.txt(x, y, group(data["effect"][name]), 43, color, True)
        p.txt(x + 114, y, label, 23, PALE)
    p.line(x, 459, 1448, 459)
    p.txt(x, 507, "Почему оставили Drift", 26, GOLD, True)
    p.txt(x, 559, "При 5 кадрах в секунду показатель", 22, PALE)
    slow = report["rates"]["5"]["totals"]
    a, b = [number(slow[k]["scores"]["sprint_f1"]) for k in ("drift", "sprint")]
    p.txt(x, 595, f"F1 бега упал с {a} до {b}.", 22, PALE)
    p.txt(x, 665, "Выигрыш при 20 кадрах зависит", 22, PALE)
    p.txt(x, 701, "от манеры игры в каждой записи.", 22, PALE)
    return p.im


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    result = graph(json.loads(Path("reports/motion-sprint-held.json").read_bytes()))
    with args.file.open("xb") as f:
        result.save(f, format="PNG")
