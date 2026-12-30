"""Visualize an actual menu search. The menu is synthetic and labelled as such."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw

from bench.lesson_movie import ACCENT, BG, FG, HI, PANEL, SOFT, WARN, font
from bench.point_speech_data import HOME
from bench.point_speech_screens import menu


def comparison(out):
    before, after = [
        json.loads((HOME / d / "screens.json").read_text())["dev"]["metrics"]
        for d in ("devscreens", "devglyph")
    ]
    demo = json.loads((HOME / "devglyph/dev-inspect.json").read_text())
    case = next(r for r in demo if r["id"] == 53 and r["group"] == "present")
    assert case["index"] == case["target"] >= 0 and case["direct"] == -1
    image, _ = menu(case["names"], case["id"])
    image = Image.fromarray(image[:, :, ::-1])
    m = Image.new("RGB", (1500, 850), BG)
    p = ImageDraw.Draw(m)

    def write(x, y, t, size=21, color=FG, bold=False):
        p.text((x, y), t, font=font(size, bold), fill=color)

    write(
        42,
        30,
        "ШИ́РО   /   ГОЛОСОВОЙ ПОИСК     ·     ПРОМЕЖУТОЧНАЯ ПРОВЕРКА",
        18,
        HI,
        True,
    )
    write(1110, 30, "PIPER  +  T-ONE  +  OCR", 18, SOFT, True)
    write(40, 83, f"«{case['said'].rstrip('.')}»", 48, FG, True)
    write(
        44,
        160,
        f"Распознано «{case['heard']}».  Сеть сопоставила звук с надписью из окна.",
        24,
        ACCENT,
    )
    x0, y0 = 42, 232
    m.paste(image, (x0, y0))
    l, t, r, b = case["bbox"]
    mark = (x0 + 944 * l - 7, y0 + 480 * t - 6, x0 + 944 * r + 7, y0 + 480 * b + 6)
    p.rounded_rectangle(mark, radius=6, outline=HI, width=4)
    p.rounded_rectangle((1016, 232, 1456, 712), radius=16, fill=PANEL)
    write(1042, 260, "Правильные подсказки", 24, FG, True)
    series = [
        ("Буквальный поиск", before["literal_ocr"]["all"], ACCENT),
        ("С учётом звука", before["learned_ocr"]["all"], WARN),
        ("С учётом алфавита", after["learned_ocr"]["all"], HI),
    ]
    for j, (label, stats, color) in enumerate(series):
        y = 325 + j * 93
        write(1042, y, label, 19, SOFT)
        write(1326, y, f"{stats['hit']} / 240", 19, color, True)
        p.rounded_rectangle((1042, y + 39, 1429, y + 51), radius=6, fill="#34475C")
        p.rounded_rectangle(
            (1042, y + 39, 1042 + round(387 * stats["hit"] / 240), y + 51),
            radius=6,
            fill=color,
        )
    write(1042, 611, "1 ложная подсказка", 22, WARN, True)
    write(1042, 651, "на 407 контрольных случаях", 19, SOFT)
    write(
        43,
        751,
        "В других примерах OCR прочитал «k реестру» с латинской k. Теперь в русских словах учитываем похожие буквы.",
        21,
    )
    write(
        43,
        797,
        "Отрисованное меню. Подсветка построена по ответу сети. Проверка не включает нажатие кнопок.",
        19,
        SOFT,
    )
    m.save(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    comparison(parser.parse_args().out)
