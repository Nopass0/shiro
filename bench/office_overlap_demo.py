"""Изобразить измерения полного подбора столбцов без генерации новых данных."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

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

NAMES = {
    "random": "Случайные числа",
    "copies": "Повторы кода",
    "none": "Разные коды",
    "dates": "Повторы дат",
}


def count(n):
    return f"{n:,}".replace(",", " ")


def plot(report, output):
    data = json.loads(report.read_bytes())
    cases = [t for t in data["timings"] if (t["rows"], t["columns"]) == (2300, 40)]
    if [t["shape"] for t in cases] != list(NAMES):
        raise ValueError("Требуются все четыре контрольных замера")
    tests = data["checked_pairs"]
    integrated = "index_entries" in data
    if integrated:
        vectors = data["vectors"]
        before, after = "baseline", "current"
        repeats = len(cases[0]["cpu_ms"]["current"])
    else:
        vectors = data["matching_key_vectors"] + data["matching_value_vectors"]
        before, after = "suggest", "selective"
        repeats = data["repeats"]
    im = Image.new("RGB", (WIDTH, HEIGHT), NIGHT)
    d = ImageDraw.Draw(im)
    put(
        d,
        (55, 45),
        "SHIRO     /     ПРОВЕРКА КЛИЕНТА     /     ПОДБОР ПОЛЕЙ"
        if integrated
        else "SHIRO     /     ЛАБОРАТОРИЯ     /     ПОДБОР ПОЛЕЙ",
        20,
        MINT,
        True,
    )
    put(d, (55, 92), "Сколько времени занимает выбор столбцов", 47, WHITE, True)
    put(
        d,
        (55, 170),
        "Две таблицы по 2 300 строк и 40 столбцов. Меняется содержимое 38 дополнительных столбцов.",
        26,
        MUTE,
    )
    for x, text, color in [
        (410, "Версия 0426c04" if integrated else "Текущий алгоритм", LILAC),
        (
            730,
            "Новый алгоритм с лимитом памяти"
            if integrated
            else "Упаковка счётчиков и выборочное чтение",
            MINT,
        ),
    ]:
        d.rounded_rectangle((x, 242, x + 27, 254), 5, color)
        put(d, (x + 44, 236), text, 21, color, True)
    put(d, (55, 236), "ДОПОЛНИТЕЛЬНЫЕ ПОЛЯ", 18, MUTE, True)
    put(d, (1370, 236), "УСКОРЕНИЕ", 18, MUTE, True)
    longest = max(max(t["median_cpu_ms"][k] for k in (before, after)) for t in cases)
    for idx, t in enumerate(cases):
        y = 292 + idx * 100
        d.line((55, y - 15, 1545, y - 15), fill="#26334a", width=2)
        put(d, (55, y + 15), NAMES[t["shape"]], 26, WHITE, True)
        for j, (kind, color) in enumerate(((before, LILAC), (after, MINT))):
            ms = t["median_cpu_ms"][kind]
            x2 = 410 + round(790 * ms / longest)
            yr = y + 6 + 30 * j
            d.rounded_rectangle((410, yr, x2, yr + 16), 4, color)
            put(d, (x2 + 16, yr - 2), count(round(ms)) + " мс", 20, color, True)
        ratio = t["factor" if integrated else "selective_factor"]
        put(
            d,
            (1370, y + 10),
            f"× {ratio:.2f}".replace(".", ","),
            35,
            MINT if ratio > 1 else AMBER,
            True,
        )
    d.rounded_rectangle((55, 693, 1545, 770), 16, "#172538")
    put(
        d,
        (82, 717),
        f"Совпали все значения признаков ({count(vectors)} наборов) и решения на {count(tests)} парах таблиц.",
        27,
        WHITE,
        True,
    )
    put(
        d,
        (55, 806),
        f"Linux  •  одно ядро AMD EPYC 9V74  •  медиана из {repeats} замеров времени CPU  •  синтетические таблицы",
        20,
        MUTE,
    )
    put(
        d,
        (55, 845),
        "Профили, пересечения, обе сети и проверка результата. Чтение файлов, запуск Python и отрисовка не включены."
        if integrated
        else "Время чтения файлов, запуска Python и отрисовки не включено. Оптимизация проверена отдельно от сборки.",
        20,
        MUTE,
    )
    with output.open("xb") as f:
        im.save(f, format="PNG", optimize=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.report, args.output)
