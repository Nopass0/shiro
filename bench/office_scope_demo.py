"""Монтаж новых форм из проверенных кадров Win32. Все точки из журнала."""

import argparse
import json
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from bench.office_choices_summary import inspect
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

FPS = 15
SHOW = (
    (
        "05-09-0.png",
        "Единицы и сброс",
        "Клик по «Сальдо» сброшен стендом. Ши́ро находит его повторно в другой строке.",
    ),
    (
        "04-03-0.png",
        "Пять пунктов",
        "После перестановки точку первого клика заняла «Почта». Она тоже нужна.",
    ),
    (
        "04-13-0.png",
        "Две одинаковые подписи",
        "Два пункта «Отдел». Выбор неоднозначен, ни одной отметки нет.",
    ),
    (
        "03-05-0.png",
        "Пропуск при чтении",
        "На этом кадре OCR прочёл «Выво3» с цифрой. Ши́ро остановилась, ничего не отметив.",
    ),
)


def lines(draw, x, y, s, w, n=23, color=WHITE):
    from PIL import ImageFont

    from bench.office_mail_demo import FACE

    face = ImageFont.truetype(str(FACE / "NotoSans-Regular.ttf"), n)
    part = ""
    for word in s.split():
        trial = (part + " " + word).strip()
        if draw.textlength(trial, font=face) > w:
            put(draw, (x, y), part, n, color)
            part = word
            y += n + 10
        else:
            part = trial
    if part:
        put(draw, (x, y), part, n, color)
    return y + n


def frame(folder, row, n, number):
    _, title, note = SHOW[number]
    step = row["steps"][n]
    source = Image.open(folder / step["frame"]).convert("RGB")
    image = Image.new("RGB", (WIDTH, HEIGHT), NIGHT)
    d = ImageDraw.Draw(image)
    put(
        d,
        (40, 34),
        "SHIRO     /     WINDOWS SERVER 2025     /     WIN32",
        20,
        MINT,
        True,
    )
    put(d, (40, 93), title, 40, WHITE, True)
    put(d, (1212, 43), f"ПРИМЕР   {number + 1}   ИЗ   {len(SHOW)}", 18, MUTE, True)
    d.line((40, 162, 1560, 162), fill="#334664", width=2)
    scale = min(980 / source.width, 650 / source.height)
    w, h = round(scale * source.width), round(scale * source.height)
    left, top = 30 + (980 - w) // 2, 185 + (650 - h) // 2
    image.paste(source.resize((w, h), Image.Resampling.LANCZOS), (left, top))
    put(d, (1050, 196), "ПРОСЬБА", 16, MUTE, True)
    end = lines(d, 1050, 231, "«" + row["command"] + "»", 500, 25)
    if end > 385:
        raise ValueError("Запрос слишком длинный")
    d.line((1050, 410, 1552, 410), fill="#334664", width=2)
    if step["state"] == "click":
        word = "Щелчок   ·   " + row["pressed"][n]
        color = AMBER
        point = (
            round(left + step["x"] * w / source.width),
            round(top + step["y"] * h / source.height),
        )
    elif step["state"] == "done":
        word = "Все отметки проверены"
        point = None
        color = MINT
    else:
        word = "Без нажатий" if row["ok"] else "Не удалось прочесть"
        color = LILAC if row["ok"] else AMBER
        point = None
    put(d, (1050, 437), word, 29, color, True)
    if row["wanted"] and row["ok"]:
        progress = f"Уже отмечено {step['checked']} из {len(row['wanted'])}"
    else:
        progress = "Правильный отказ" if row["ok"] else "Одно из трёх неудачных заданий"
    put(d, (1050, 490), progress, 21, MUTE)
    if n == 0 and len(row["steps"]) > 1:
        note = "Стенд переставит пункты после первого щелчка. Каждый раз Ши́ро получит новый снимок."
    end = lines(d, 1050, 550, note, 490, 22)
    if end > 720:
        raise ValueError(note)
    timing = f"{step['ms']:.1f}".replace(".", ",")
    put(d, (1050, 740), f"От кадра до решения    {timing} мс", 21, MINT, True)
    put(d, (1050, 783), f"{row['style'][0]}    /    {row['style'][1]} пикс.", 18, MUTE)
    put(
        d,
        (39, 853),
        "Учебное окно. Монтаж снимков в замедленном темпе. Круг показывает точку нажатия.",
        18,
        MUTE,
    )
    return image, point


def mark(image, point, r):
    x, y = point
    result = image.copy()
    d = ImageDraw.Draw(result)
    d.ellipse((x - r, y - r, x + r, y + r), outline=NIGHT, width=6)
    d.ellipse((x - r + 1, y - r + 1, x + r - 1, y + r - 1), outline=AMBER, width=4)
    d.ellipse((x - 3, y - 3, x + 3, y + 3), fill=AMBER)
    return result


def ending(data):
    frame = Image.new("RGB", (WIDTH, HEIGHT), NIGHT)
    d = ImageDraw.Draw(frame)
    put(
        d,
        (95, 76),
        "SHIRO     /     СЕРИЯ ИЗ 16 НОВЫХ ПРОСЬБ     /     WINDOWS SERVER 2025",
        23,
        MINT,
        True,
    )
    s = data["summary"]
    put(d, (95, 181), f"{s['exact']} из {s['total']} заданий", 68, WHITE, True)
    put(
        d,
        (95, 301),
        "Каждая просьба проверена в шести вариантах окна с девятью флажками.",
        30,
        MUTE,
    )
    d.line((95, 395, 1505, 395), fill="#334664", width=2)
    for y, value, label, color in (
        (
            444,
            f"{s['positive_exact']} из {s['positive']}",
            "выполнено с выбором пунктов",
            MINT,
        ),
        (
            525,
            f"{data['negative_exact']} из {data['negative']}",
            "обоснованных отказов",
            MINT,
        ),
        (606, str(s["inputs"]), "щелчков, все по нужным пунктам", WHITE),
        (687, "3", "пропуска из-за неверно прочитанных букв", AMBER),
    ):
        put(d, (95, y), value, 38, color, True)
        put(d, (447, y + 6), label, 30, WHITE)
    put(
        d,
        (96, 822),
        "Медиана решения по одному кадру — 28,1 мс. Измерение исключает ввод и перерисовку.",
        22,
        MUTE,
    )
    return frame


def save(folder, prefix):
    checked = inspect(folder)
    counts = checked["summary"]
    if (
        checked["set"],
        checked["renderer"],
        counts["exact"],
        counts["wrong"],
        counts["inputs"],
    ) != ("scope", "Windows", 93, 0, 300):
        raise ValueError("Неверная серия Win32")
    rows = json.loads((folder / "result.json").read_bytes())["scenarios"]
    config = [
        "ffmpeg",
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        f"{WIDTH}x{HEIGHT}",
        "-framerate",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-threads",
        "1",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(prefix) + ".mp4",
    ]
    with subprocess.Popen(config, stdin=subprocess.PIPE) as proc:
        try:
            for number, (key, *_) in enumerate(SHOW):
                row = next(x for x in rows if x["steps"][0]["frame"] == key)
                for n, _ in enumerate(row["steps"]):
                    panel, point = frame(folder, row, n, number)
                    length = (
                        (47 if n == 0 else 31 if n == 1 else 20)
                        if point
                        else (65 if n == 0 else 35)
                    )
                    if (number, n) in [(0, 1), (0, 5), (1, 3), (2, 0), (3, 0)]:
                        output = mark(panel, point, 22) if point else panel
                        output.save(str(prefix) + f"-{number + 1}-{n}.png")
                    raw = panel.tobytes()
                    for j in range(length):
                        data = raw
                        if point and j >= length - 11:
                            data = mark(
                                panel, point, 14 + 2 * (j + 11 - length)
                            ).tobytes()
                        proc.stdin.write(data)
            last = ending(checked)
            last.save(str(prefix) + "-summary.png")
            data = last.tobytes()
            for _ in range(90):
                proc.stdin.write(data)
        finally:
            proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError("Не удалось записать MP4")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("prefix", type=Path)
    args = p.parse_args()
    save(args.folder, args.prefix)
