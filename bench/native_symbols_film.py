"""View actual Win32 before/after frames. Labels and timer are added separately."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from bench.native_symbols_data import QUESTIONS, items

W, H = 1280, 720
FPS = 20
BOLD = "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"
REG = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"
DARK = "#111b2e"
MUTED = "#a8b8cf"
OK = "#75e7c6"
MISS = "#ffac88"
GOLD = "#f0cd79"
LIGHT = "#eef5ff"
SELECTION = (8, 64, 237, 107, 50, 262, 268)


@lru_cache(maxsize=32)
def font(n, strong=False):
    return ImageFont.truetype(BOLD if strong else REG, n)


def load(root, offset=0):
    trace = json.loads((root / "trace.json").read_bytes())
    if len(trace) != 270:
        raise ValueError("Not the 270-question trace")
    for i, r in enumerate(trace):
        p, slot = divmod(i, 9)
        p += offset
        cells, commands, size = items(p)
        label = commands[slot]
        n = cells.count(label)
        if (r["id"], r["page"], r["slot"], r["request"], r["targets"], r["size"]) != (
            i,
            p,
            slot,
            QUESTIONS[label],
            n,
            size,
        ):
            raise ValueError("Wrong request")
        picked = cells[r["index"]] if r["index"] is not None else None
        if r["point"] is None:
            state = "skip" if n == 1 else "pass"
        else:
            state = (
                "absent"
                if n == 0
                else "twin"
                if n == 2
                else "hit"
                if picked == label
                else "wrong"
            )
        if (r["pressed"], r["status"]) != (picked, state):
            raise ValueError("Test result cannot be verified")
        with Image.open(root / f"{p:03d}.png") as src:
            if r["point"] is not None:
                with Image.open(root / f"{i:04d}-after.png") as target:
                    import numpy as np
                    from PIL import ImageChops

                    changes = int(
                        np.any(
                            np.asarray(ImageChops.difference(src, target)) > 0, axis=2
                        ).sum()
                    )
                    if changes != r["pixels_changed"] or changes == 0:
                        raise ValueError("Frame delta mismatch")
    return trace


def fmt(v):
    return f"{v:.1f}".replace(".", ",") + " мс"


def screen(root, row, k, step):
    img = Image.new("RGB", (W, H), DARK)
    d = ImageDraw.Draw(img)
    c = OK if row["status"] in ("hit", "pass") else MISS if row["point"] else GOLD

    def txt(x, y, s, tint=LIGHT, size=20, strong=False):
        d.text((x, y), s, font=font(size, strong), fill=tint, anchor="lt")

    def line(x, y, x2):
        d.line((x, y, x2, y), fill="#34445b", width=1)

    txt(40, 31, "ШИРО    /    ЗРЕНИЕ", OK, 17, True)
    txt(
        281,
        31,
        "Windows Server 2025     •     Панель Win32     •     30 кнопок",
        MUTED,
        17,
    )
    txt(1159, 31, f"{k + 1:02d} / {len(SELECTION):02d}", LIGHT, 17, True)
    txt(39, 83, "«" + row["request"] + "»", LIGHT, 39, True)
    txt(
        40,
        149,
        "Команда "
        + str(row["id"] + 1)
        + " из 270     ·     Системные значки "
        + str(row["size"])
        + " пкс",
        MUTED,
        19,
    )
    final = step == 2
    click = row["point"]
    use_after = final and click
    src = root / (
        f"{row['id']:04d}-after.png" if use_after else f"{row['page']:03d}.png"
    )
    with Image.open(src) as im:
        x0 = 40
        y0 = 210 + (348 - im.height) // 2
        d.rounded_rectangle(
            (x0 - 7, y0 - 7, x0 + im.width + 6, y0 + im.height + 6), 9, fill="white"
        )
        img.paste(im, (x0, y0))
    if click and step == 1:
        x, y = click
        x += x0
        y += y0
        d.ellipse((x - 25, y - 25, x + 25, y + 25), outline="#006b73", width=4)
        d.ellipse(
            (x - 6, y - 6, x + 6, y + 6), outline="white", fill="#006b73", width=2
        )

    left = 927
    txt(left, 215, "1   Распознавание", OK, 20, True)
    txt(left, 254, fmt(row["model_ms"]) if step else "Анализ кадра", LIGHT, 25, True)
    line(left, 302, 1231)
    txt(left, 326, "2   Команда мыши", OK if step else MUTED, 20, True)
    txt(
        left,
        364,
        (
            "x  " + str(click[0]) + "       y  " + str(click[1])
            if click
            else "Нет нажатия"
        )
        if step
        else "…",
        LIGHT,
        24,
        True,
    )
    line(left, 411, 1231)
    txt(left, 435, "3   Новый кадр", OK if final else MUTED, 20, True)
    txt(
        left,
        473,
        (fmt(row["action_ms"]) if click else "Без ввода") if final else "…",
        LIGHT,
        24,
        True,
    )
    txt(left, 515, "Время от исходного кадра", MUTED, 17)
    if final:
        a, b = {
            "hit": ("Верный выбор", "Кнопка изменила состояние после нажатия."),
            "pass": ("Два варианта", "На панели две лупы. Широ пропустила запрос."),
            "skip": ("Пропуск", "Стрелка вверх есть. Широ не выбрала точку."),
            "absent": ("Ошибка", "Замка нет. Широ нажала на принтер."),
        }[row["status"]]
    elif not step:
        a, b = "До решения", "Модель получает только изображение и текст запроса."
    else:
        a, b = (
            ("Выбор точки", "Маркер показывает координаты, которые вернула модель.")
            if click
            else ("Нет точки", "У модели недостаточно оснований для выбора.")
        )
    txt(41, 602, a, c if final else LIGHT, 26, True)
    txt(293, 606, b, LIGHT, 21)
    line(40, 652, 1234)
    txt(
        40,
        675,
        "Разбор по кадрам с паузами    •    Маркер добавлен при просмотре    •    Все нажатия внутри тестового окна",
        MUTED,
        17,
    )
    return img


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    trace = load(a.root)
    if not (
        trace[107]["targets"] == 2
        and trace[107]["label"] == "search"
        and trace[50]["label"] == "up"
        and trace[262]["pressed"] == "print"
    ):
        raise ValueError("Different scenario")
    args = [
        shutil.which("ffmpeg") or "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-vcodec",
        "libx264",
        "-threads",
        "1",
        "-crf",
        "16",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(a.out),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
        for k, i in enumerate(SELECTION):
            for step, n in enumerate((20, 14, 34)):
                img = screen(a.root, trace[i], k, step)
                if (i, step) in ((64, 1), (64, 2), (262, 2), (107, 2)):
                    img.save(a.out.with_name(a.out.stem + f"-{i}-{step}.png"))
                frame = img.tobytes()
                for _ in range(n):
                    encoder.stdin.write(frame)
        encoder.stdin.close()
        if encoder.wait():
            raise RuntimeError("Encoding failed")


if __name__ == "__main__":
    main()
