"""Plot empirical completion counts, plus 50 logged policy decisions."""

import argparse
import csv
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def make(report, log, out, fonts):
    ink, dim, mint, amber = "#eef4ff", "#b6c4d9", "#58e1bf", "#ffc67f"
    img = Image.new("RGB", (1440, 1000), "#0b1220")
    d = ImageDraw.Draw(img)

    def title(x, y, value, size, fill=ink, bold=False, anchor="lm"):
        f = fonts / ("OpenSans-Bold.ttf" if bold else "OpenSans-Regular.ttf")
        d.text(
            (x, y),
            value,
            font=ImageFont.truetype(str(f), size),
            fill=fill,
            anchor=anchor,
        )

    def card(box):
        d.rounded_rectangle(box, radius=18, fill="#152238")

    data = json.loads(report.read_text(encoding="utf-8"))
    modes = data["modes"]
    n = data["trials"]
    title(48, 57, "Ши́ро  /  Как часто нужен новый кадр?", 42, ink, True)
    title(
        48,
        111,
        f"3D-слалом    •    {n // 2} новых трасс    •    Два стартовых цвета    •    Смена цели после каждых ворот",
        23,
        dim,
    )
    for col in range(2):
        x = 43 + 685 * col
        card((x, 161, x + 664, 609))
        title(
            x + 25,
            205,
            ["Без задержки ввода", "Ввод запаздывает на 100 мс"][col],
            28,
            ink,
            True,
        )
        title(x + 25, 257, "Получение изображения", 19, dim)
        title(x + 635, 257, f"Финишей из {n}", 19, dim, anchor="rm")
        for row, (mode, label, colour) in enumerate(
            [
                ("repeat1", "Каждый такт", dim),
                ("repeat2", "Повтор кадра", dim),
                ("full2", "Сеть, 1 из 2", mint),
                ("repeat3", "Повтор кадра", dim),
                ("full3", "Сеть, 1 из 3", mint),
                ("full6", "Сеть по запросу", amber),
            ]
        ):
            r = modes[mode + str(col * 2)]
            y = 302 + row * 51
            title(x + 25, y, label, 20, colour, row == 5)
            title(
                x + 303,
                y,
                ("{:.1f} Гц".format(r["rgb_hz"])).replace(".", ","),
                18,
                dim,
                anchor="rm",
            )
            d.rounded_rectangle(
                (x + 323, y - 7, x + 556, y + 7), radius=7, fill="#253957"
            )
            d.rounded_rectangle(
                (x + 323, y - 7, x + 323 + 233 * r["completed"] / n, y + 7),
                radius=7,
                fill=colour,
            )
            title(x + 635, y, str(r["completed"]), 23, colour, True, "rm")
    card((43, 635, 1392, 946))
    with log.open(encoding="utf-8") as f:
        rd = csv.DictReader(f)
        rows = [next(rd) for _ in range(50)]
    assert rows[-1]["tick"] == "49"
    title(68, 675, "Первые 2,5 секунды заезда", 27, ink, True)
    title(
        1365,
        675,
        "Трасса "
        + rows[0]["seed"]
        + "    /    Ввод через 100 мс    /    Один такт 50 мс",
        19,
        dim,
        anchor="rm",
    )
    labels = ["Новый кадр", "Решение", "Бег вперёд", "Поворот", "Прыжок"]
    for j, label in enumerate(labels):
        y = 731 + j * 38
        title(69, y, label, 19, dim)
        for i, r in enumerate(rows):
            x = 261 + i * 22
            bits = int(r["mask"])
            active = [
                int(r["fresh"]),
                1,
                bits & 1,
                abs(float(r["yaw"])) >= 0.75,
                bits & 16,
            ][j]
            d.rounded_rectangle(
                (x, y - 10, x + 17, y + 10),
                radius=3,
                fill=(
                    [amber, mint, "#83acf7", "#c2a6ff", "#ff909e"][j]
                    if active
                    else "#263852"
                ),
            )
    title(
        49,
        972,
        "Собственный симулятор. 20 решений в секунду игрового времени. Поворот от 0,75° за такт. Внизу показан исполненный ввод.",
        18,
        dim,
    )
    img.save(out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--report", type=Path, default=Path("reports/cadence.json"))
    ap.add_argument(
        "--fonts", type=Path, default=Path("/usr/share/fonts/truetype/open-sans")
    )
    a = ap.parse_args()
    make(a.report, a.log, a.out, a.fonts)
