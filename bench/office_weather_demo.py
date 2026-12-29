"""Собрать наглядную проверку на тех же наблюдениях и отчёте по вариантам."""

import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path

from PIL import Image, ImageDraw

from bench.office_calendar_policy import agreement
from bench.office_mail_demo import (
    AMBER,
    HEIGHT,
    LILAC,
    MINT,
    MUTE,
    NIGHT,
    WHITE,
    WIDTH,
    put,
)
from bench.office_pair_weather import BOTH, NY, PARK, SEA, checked, station


def main(folder, output):
    report = json.loads(Path("reports/office-pair-weather.json").read_bytes())
    totals = {
        stage: sum(
            report[group]["totals"][stage].get("wrong", 0) for group in (NY, SEA)
        )
        for stage in ("periods", "adjusted")
    }
    raw = checked(folder / BOTH, BOTH).decode().splitlines()
    left = {
        r["date"]: Decimal(r["precipitation"])
        for r in csv.DictReader(raw)
        if r["location"] == "New York"
    }
    right = station(checked(folder / PARK, PARK))
    ref = station(checked(folder / NY, NY))
    keys = sorted(left)
    first = [left[k] for k in keys]
    second = [right[k]["PRCP"] for k in keys]
    if first != [ref[k]["PRCP"] for k in keys]:
        raise ValueError("Другая версия рядов")
    n = len(keys)
    common = sum(x == y for x, y in zip(first, second, strict=True))
    zero = sum(x == y == 0 for x, y in zip(first, second, strict=True))
    kappa = agreement(first, second)
    if (n, common, zero, totals["periods"], totals["adjusted"]) != (
        1461,
        956,
        924,
        30,
        0,
    ):
        raise ValueError("Отчёт не соответствует примеру")
    im = Image.new("RGB", (WIDTH, HEIGHT), NIGHT)
    d = ImageDraw.Draw(im)
    put(d, (52, 45), "SHIRO    /    ЛАБОРАТОРИЯ    /    СВЕРКА ТАБЛИЦ", 20, MINT, True)
    put(d, (52, 102), "Когда совпавшие числа вводят в заблуждение", 44, WHITE, True)
    put(
        d,
        (52, 182),
        "Осадки в аэропорту имени Кеннеди и Центральном парке Нью-Йорка    ·    2012–2015 годы",
        25,
        MUTE,
    )
    d.rounded_rectangle((52, 266, 991, 745), 18, fill="#192338")
    put(d, (85, 302), "Что получилось за 1 461 день", 30, WHITE, True)
    put(
        d,
        (85, 369),
        "Из 956 совпадений в 924 случаях оба значения равны нулю.",
        22,
        MUTE,
    )
    for i, (label, metric, color) in enumerate(
        [
            ("Доля равных значений", common / n, AMBER),
            ("С поправкой на частоту значений", kappa, MINT),
        ]
    ):
        y = 454 + 128 * i
        put(d, (85, y), label, 23, WHITE, True)
        put(d, (865, y), f"{metric:.3f}".replace(".", ","), 24, color, True)
        d.rounded_rectangle((85, y + 42, 946, y + 70), 6, fill="#2A3852")
        d.rounded_rectangle(
            (85, y + 42, 85 + round(861 * metric), y + 70), 6, fill=color
        )
    x = 85 + round(861 * 0.60)
    for dy in (454, 582):
        d.line((x, dy + 35, x, dy + 77), fill=WHITE, width=3)
    put(d, (x - 65, 687), "Порог 0,60", 20, WHITE, True)
    d.rounded_rectangle((1021, 266, 1548, 745), 18, fill="#192338")
    put(d, (1057, 302), "200 проверок", 30, WHITE, True)
    put(d, (1057, 371), "Два города и пять станций.", 23, MUTE)
    put(d, (1057, 412), "В 170 случаях нужен отказ.", 23, MUTE)
    put(d, (1057, 488), "Лишних подсказок", 23, WHITE, True)
    put(d, (1057, 542), "30", 48, AMBER, True)
    put(d, (1162, 552), "До поправки", 27, WHITE)
    put(d, (1057, 632), "0", 48, MINT, True)
    put(d, (1162, 642), "После поправки", 27, WHITE)
    put(
        d,
        (52, 791),
        "В обоих вариантах найдены все 30 нужных пар. Это опыт на открытых данных, вне текущей сборки клиента.",
        22,
        LILAC,
    )
    put(
        d,
        (52, 855),
        "Источники    ·    NOAA GHCN Daily    /    Vega Datasets    ·    Поправка на случайные совпадения по каппе Коэна",
        18,
        MUTE,
    )
    with output.open("xb") as f:
        im.save(f, "PNG")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    cmd = cli.parse_args()
    main(cmd.folder, cmd.output)
