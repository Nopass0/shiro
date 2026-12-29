"""Evidence card from paired VPT estimates, UI-delay tests and JVM replay."""

import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def draw(dest):
    def load(name):
        return json.loads(Path("reports", name + ".json").read_text("utf-8"))

    test = load("motion_coach_test")
    live = load("race_abba")["totals"]
    jvm = load("motion_coach_jvm")
    cold = test["unaltered"]
    warm = test["demonstrated"]
    other = test["unrelated"]
    ink = "#102c38"
    soft = "#405c65"
    paper = "#eff3f2"
    green = "#007565"
    gold = "#bc511e"
    white = "#ffffff"
    im = Image.new("RGB", (1560, 1120), paper)
    pen = ImageDraw.Draw(im)

    def t(x, y, text, size=22, fill=ink, bold=False, anchor="lt"):
        font = ImageFont.truetype(
            "assets/fonts/NotoSans-" + ("Bold" if bold else "Regular") + ".ttf", size
        )
        if not (
            0 <= pen.textbbox((x, y), text, font=font, anchor=anchor)[0]
            and pen.textbbox((x, y), text, font=font, anchor=anchor)[2] <= 1558
        ):
            raise ValueError(text)
        pen.text((x, y), text, font=font, anchor=anchor, fill=fill)

    def num(v, n=3):
        return f"{v:.{n}f}".replace(".", ",")

    def val(d, k):
        return d[k][0] if type(d[k]) == list else d[k]

    pen.rectangle((0, 0, 1560, 202), fill=ink)
    t(
        52,
        32,
        "SHIRO    /    01       ПОДРАЖАНИЕ ДВИЖЕНИЯМ     •     02       ОТКЛИК",
        21,
        "#92e9d0",
        True,
    )
    t(52, 78, "Что даёт показ длиной в восемь секунд", 51, white, True)
    t(
        52,
        154,
        "32 записи VPT    /    444 пары отрезков    /    71 040 проверочных кадров    /    20 тактов в секунду",
        24,
        "#d2e4e4",
    )
    pen.rounded_rectangle((42, 228, 1518, 685), 18, fill=white)
    t(71, 257, "01    Движения в записях Minecraft", 30, ink, True)
    t(71, 313, "Пример игрока", 21, soft)
    t(515, 313, "Пауза", 21, soft)
    t(712, 313, "Модель видит только новые кадры", 21, soft)
    for start, end, text, color in (
        (71, 484, "8 с   •   кадры + клавиши", green),
        (515, 678, "1 с", soft),
        (712, 1485, "8 с   •   предсказываем клавиши и поворот взгляда", ink),
    ):
        pen.rounded_rectangle((start, 347, end, 397), 8, fill=color)
        t((start + end) // 2, 372, text, 21, white, True, "mm")
    t(71, 432, "F1  ·  выше лучше", 21, soft, True)
    for x, txt in [
        (790, "Без показа"),
        (1050, "Другой эпизод"),
        (1290, "Свой показ"),
        (1482, "Разница*"),
    ]:
        t(x, 432, txt, 21, soft, True, "rt")
    for i, (name, k) in enumerate(
        [
            ("Клавиши, среднее по семи", "keys_f1"),
            ("Прыжок", "jump"),
            ("Вперёд + прыжок + поворот", "triple"),
            ("Начало движения в точный такт", "onset_f1"),
        ]
    ):
        y = 476 + i * 43
        t(71, y, name, 23)
        for x, r in [(790, cold), (1050, other), (1290, warm)]:
            t(x, y, num(val(r, k)), 24, green if r is warm else ink, r is warm, "rt")
        delta = val(warm, k) - val(cold, k)
        t(
            1482,
            y,
            ("+" if delta >= 0 else "") + num(delta),
            24,
            green if delta >= 0 else gold,
            True,
            "rt",
        )
    t(
        71,
        653,
        "* Изменение по сравнению с той же сетью без показа. Значения округлены отдельно.",
        17,
        soft,
    )
    pen.rounded_rectangle((42, 708, 1004, 1043), 18, fill=white)
    t(71, 740, "02    Паузы между решениями на трассе", 28, ink, True)
    t(71, 792, "16 заездов, три задержки окна по 215 мс в каждом", 21, soft)
    for i, (kind, txt, col) in enumerate(
        [("serial", "В потоке окна", soft), ("parallel", "Отдельно", green)]
    ):
        r = live[kind]
        y = 847 + i * 62
        t(71, y, txt, 22, col, True)
        end = 290 + int(r["spacing_ms"]["p99"] * 2)
        pen.rounded_rectangle((290, y - 3, end, y + 24), 6, fill=col)
        t(end + 15, y, num(r["spacing_ms"]["p99"], 1) + " мс", 21, col, True)
    t(
        71,
        966,
        "99-й процентиль. Цель 50 мс. При перегрузке остаются пропуски.",
        19,
        ink,
    )
    t(
        71,
        1003,
        "Опозданий аудио больше 8 мс стало 322 вместо 202 на 13 040 вызовов.",
        18,
        gold,
    )
    pen.rounded_rectangle((1024, 708, 1518, 1043), 18, fill=ink)
    t(1054, 746, "Java 21    /    Quiet", 25, "#a8efdb", True)
    t(
        1054,
        799,
        num(jvm["ns_p50_p95_p99_max"]["with_update"][0] / 1e6) + " мс",
        49,
        white,
        True,
    )
    t(1054, 874, "Медиана решения с обучением", 21, white)
    t(1054, 912, "Одно ядро, AVX выключен.", 21, "#b4d3d2")
    t(1054, 951, "2 720 из 2 720 масок клавиш", 21, "#b4d3d2")
    t(1054, 984, "совпали с расчётом Python.", 21, "#b4d3d2")
    t(
        52,
        1076,
        "Проверка на общей облачной машине. Отдельный опыт на трассе использует сцену Ши́ро. Запуска самой игры не было.",
        20,
        soft,
    )
    im.save(dest)


if __name__ == "__main__":
    draw(sys.argv[1])
