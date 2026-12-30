"""Draw two Russian report pages from public aggregate statistics alone."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from bench.motion_drift import HELD
from bench.motion_fresh_demo import (
    FORE,
    GOLD,
    PALE,
    ROSE,
    SEA,
    SKY,
    SOFT,
    Page,
    number,
)

RATES = ("20", "10", "5", "mixed")
NAMES = ("20 Гц", "10 Гц", "5 Гц", "Переменная")


def pct(v):
    return number(100 * v, 2) + "%"


def group(v):
    return f"{v:,}".replace(",", " ")


def header(title, code, subtitle):
    p = Page()
    p.txt(
        60,
        52,
        "ШИ́РО    /    ДВИЖЕНИЕ     •     MINECRAFT JAVA     /     VPT",
        19,
        SEA,
        True,
    )
    p.txt(1475, 52, f"DRIFT     /     {code}", 19, SOFT, True, "rm")
    p.txt(57, 115, title, 47, FORE, True, limit=1425)
    p.txt(59, 177, subtitle, 23, PALE, limit=1420)
    p.line(60, 782, 1474, 782)
    p.txt(
        60,
        816,
        "Повтор записей в JVM. Изображения не меняются в ответ на команды Ши́ро. Игру не запускали.",
        21,
        SOFT,
        limit=1420,
    )
    return p


def path_error(values):
    return sum(values["scores"]["drift_160_" + axis] for axis in ("pitch", "yaw"))


def camera(report):
    p = header(
        "Удаётся ли держать курс при повороте?",
        "01   /   02",
        "10 новых записей. Проверили 49 440 тактов при каждой частоте подачи изображений. Меньше градусов — лучше.",
    )
    rates = report["primary"]["rates"]
    p.box(60, 221, 894, 535)
    p.txt(89, 261, "Накопленная ошибка угла за 8 секунд", 26, FORE, True)
    for x, title, color in [
        (90, "Fresh v2", SKY),
        (299, "Замедление", GOLD),
        (562, "Drift v3", SEA),
    ]:
        p.box(x, 305, 23, 12, color, 4)
        p.txt(x + 34, 311, title, 21, PALE)
    for i, (rate, label) in enumerate(zip(RATES, NAMES, strict=True)):
        y = 383 + i * 99
        if i:
            p.line(89, y - 50, 920, y - 50)
        p.txt(89, y, label, 20, FORE, True, limit=168)
        for j, (version, color) in enumerate(
            zip(("fresh", "slower", "drift"), (SKY, GOLD, SEA), strict=True)
        ):
            value = path_error(rates[rate]["totals"][version])
            end = 270 + int(value / 115 * 548)
            dy = y + (j - 1) * 25
            p.box(270, dy - 6, end - 270, 12, color, 4)
            p.txt(end + 12, dy, number(value, 2) + "°", 19, color, True)
    x = 983
    p.box(x, 221, 493, 535)
    p.txt(x + 30, 260, "При подаче 20 кадров/с", 26, FORE, True, limit=432)
    ref = rates["20"]["totals"]["fresh"]
    new = rates["20"]["totals"]["drift"]
    delta = path_error(ref) - path_error(new)
    p.txt(x + 27, 340, number(delta, 2) + "°", 62, SEA, True)
    p.txt(x + 30, 394, "меньше, чем у Fresh v2", 21, PALE)
    p.line(x + 30, 428, 1442, 428)
    p.txt(x + 30, 465, "Полное совпадение действий", 22, FORE, True)
    p.txt(
        x + 30,
        510,
        "с " + pct(ref["scores"]["exact"]) + " до " + pct(new["scores"]["exact"]),
        31,
        SEA,
        True,
    )
    p.txt(x + 30, 551, "7 клавиш и 2 оси камеры", 21, PALE)
    p.line(x + 30, 584, 1442, 584)
    p.txt(x + 30, 622, "Где проще оказалось лучше", 22, GOLD, True)
    p.txt(
        x + 30,
        662,
        "Замедление дало " + pct(rates["20"]["totals"]["slower"]["scores"]["exact"]),
        21,
        PALE,
    )
    p.txt(x + 30, 695, "совпадений, но большую", 21, PALE)
    p.txt(x + 30, 727, "ошибку угла за 8 секунд.", 21, PALE)
    return p.im


def lesson(report):
    run = report["support"]
    p = header(
        "Что меняет один показ движения?",
        "02   /   02",
        f"{run['queries']} пар интервалов на тех же 10 записях. Проверено {group(run['ticks'])} последующих тактов при частоте 20 Гц.",
    )
    for x, w, color, a, b in [
        (60, 514, SKY, "1    /    Показ  •  8 с", "7 клавиш и картинка"),
        (591, 301, SOFT, "2    /    Пауза  •  1 с", "Сброс памяти кадра"),
        (
            909,
            567,
            SEA,
            "3    /    Проверка  •  8 с",
            "Новая картинка, без подсказки клавиш",
        ),
    ]:
        p.box(x, 220, w, 109)
        p.box(x, 220, w, 5, color, 2)
        p.txt(x + 23, 256, a, 23, color, True, limit=w - 46)
        p.txt(x + 23, 297, b, 21, PALE, limit=w - 46)
    p.box(60, 354, 923, 401)
    cold, warm = [
        run["rates"]["20"]["totals"][key] for key in ("cold_drift", "adapted_drift")
    ]
    p.txt(88, 395, "Совпадение с игроком", 26, FORE, True)
    for x, label, color in [(677, "Без показа", SKY), (918, "С показом", SEA)]:
        p.txt(x, 395, label, 22, color, True, "rm")
    for i, (key, label) in enumerate(
        [
            ("buttons_exact", "Семь клавиш вместе"),
            ("exact", "Клавиши и камера"),
            ("active_exact", "Все действия при движении"),
            ("idle_false", "Лишнее действие в покое"),
        ]
    ):
        y = 475 + i * 76
        p.line(87, y - 39, 949, y - 39)
        p.txt(88, y, label, 22, FORE, limit=395)
        for x, data, color in [(677, cold, SKY), (918, warm, SEA)]:
            p.txt(x, y, pct(data["scores"][key]), 26, color, True, "rm")
    x = 1010
    p.box(x, 354, 466, 401)
    p.txt(x + 24, 395, "Что удалось исправить", 24, FORE, True, limit=423)
    p.txt(
        x + 23,
        463,
        "+" + str(warm["counts"]["exact"] - cold["counts"]["exact"]),
        53,
        SEA,
        True,
    )
    p.txt(x + 24, 527, "точных совпадений с игроком", 21, PALE)
    p.txt(x + 24, 560, "с учётом новых ошибок", 21, PALE)
    p.line(x + 24, 596, 1448, 596)
    p.txt(x + 24, 633, "Ограничение", 22, ROSE, True)
    p.txt(x + 24, 674, "Вперёд, прыжок и поворот", 21, PALE)
    p.txt(
        x + 24,
        711,
        f"совпали {warm['counts']['triple_match']} раз из {warm['counts']['triple_true']} у игрока.",
        21,
        PALE,
        limit=422,
    )
    return p.im


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    report = json.loads(HELD.read_bytes())
    if report["source_ticks"] != 50325 or not report["passed"]:
        raise ValueError("Unexpected experiment")
    args.folder.mkdir(exist_ok=True, parents=True)
    for name, draw in (("514-motion-drift", camera), ("515-motion-teach", lesson)):
        image = draw(report)
        with (args.folder / (name + ".png")).open("xb") as f:
            image.save(f, format="PNG")


if __name__ == "__main__":
    main()
