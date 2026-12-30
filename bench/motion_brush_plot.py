"""Compare useful small corrections and false camera commands, no raw recordings."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bench import motion_brush as brush
from bench.motion_drift_plot import group, pct
from bench.motion_fresh_demo import (
    FORE,
    GOLD,
    PALE,
    ROSE,
    SEA,
    SKY,
    SOFT,
    STROKE,
    Page,
    number,
)


def graph(report):
    x = report["rates"]["cold"]["20"]
    base = x["base"]
    if len(report["rows"]) != 6 or base["ticks"] <= 0:
        raise ValueError("Wrong protocol")
    p = Page()
    p.txt(
        60, 52, "ШИ́РО    /    MINECRAFT JAVA     •     ТОЧНЫЕ ПОВОРОТЫ", 19, SEA, True
    )
    p.txt(1475, 52, "BRUSH    /    6 НОВЫХ ЗАПИСЕЙ", 19, SOFT, True, "rm")
    p.txt(
        58, 115, "Можно ли убрать дрожь, сохранив наводку?", 46, FORE, True, limit=1420
    )
    p.txt(
        59,
        177,
        f"{group(base['ticks'])} тактов при 20 Гц. Микрокоманды поворачивают камеру менее чем на 0,75° по каждой оси без нажатий.",
        22,
        PALE,
        limit=1420,
    )
    p.box(60, 222, 910, 535)
    p.txt(90, 268, "Какую долю микрокоманд убрал фильтр", 26, FORE, True, limit=841)
    p.txt(91, 315, "При покое движения", 19, SEA, True)
    p.txt(365, 315, "Полезные для наводки", 19, ROSE, True)
    p.txt(865, 315, "% команд", 17, SOFT, anchor="mm")
    for i, (k, label) in enumerate(
        [
            ("threshold", "Порог 0,12°"),
            ("fixed", "Порог 0,0015°"),
            ("limit_only", "Только лимиты"),
            ("brush", "Сеть + лимиты"),
        ]
    ):
        sy = 376 + 88 * i
        r = x["ratios"][k]
        p.txt(91, sy + 13, label, 21, SKY if i == 3 else FORE, True, limit=222)
        for j, (value, color) in enumerate(
            [(r["rest_fraction"], SEA), (r["helpful_omitted_fraction"], ROSE)]
        ):
            y = sy + 27 * j
            p.box(316, y - 6, 503, 12, STROKE, 5)
            p.box(316, y - 6, max(1, round(value * 503)), 12, color, 5)
            p.txt(932, y, pct(value), 18, color, True, "rm")
    p.line(90, 696, 941, 696)
    p.txt(
        91,
        725,
        "У полезной микрокоманды ошибка угла меньше, чем при остановке.",
        19,
        PALE,
        limit=840,
    )
    p.box(994, 222, 480, 535)
    p.txt(1022, 268, "Сеть и ограничения", 25, FORE, True, limit=421)
    e = x["effects"]["brush"]
    a = x["ratios"]["brush"]
    for i, (title, value, color) in enumerate(
        [
            (
                "Убрано в покое движения",
                f"{group(e['rest'])} из {group(base['rest_tiny'])}",
                SEA,
            ),
            (
                "Потеряно полезных",
                f"{group(e['helpful_fine'])} из {group(base['helpful_fine'])}",
                ROSE,
            ),
            (
                "Потеря угловой пользы",
                number(a["gain_lost_fraction"] * 100, 3) + "%",
                GOLD,
            ),
        ]
    ):
        y = 331 + 103 * i
        p.txt(1022, y, title, 20, PALE, limit=417)
        p.txt(1022, y + 41, value, 32, color, True, limit=417)
    p.line(1022, 620, 1447, 620)
    p.txt(1022, 656, "Обязательные проверки", 20, PALE)
    p.txt(
        1022,
        703,
        "Пройдены" if report["passed"] else "Есть провал",
        30,
        SEA if report["passed"] else ROSE,
        True,
    )
    p.line(60, 782, 1474, 782)
    p.txt(
        60,
        816,
        "Повтор записей VPT без показа. Покой движения допускает кнопки мыши. Угол сверяется до округления в игре.",
        20,
        SOFT,
        limit=1420,
    )
    return p.im


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("xb") as f:
        graph(json.loads(brush.HELD.read_bytes())).save(f, format="PNG")
