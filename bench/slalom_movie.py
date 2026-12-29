"""Render the actual 20 Hz observation/action logs of the local 3D task."""

import argparse
import csv
import subprocess
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FG = "#ebf0f8"
SUB = "#a7b5c9"
BG = "#101523"
MINT = "#56efc9"
AMBER = "#ffc064"
PANEL = "#1a2334"


@lru_cache(maxsize=32)
def font(size, bold=False):
    return ImageFont.truetype(
        str(
            ROOT
            / "assets/fonts"
            / ("NotoSans-Bold.ttf" if bold else "NotoSans-Regular.ttf")
        ),
        size,
    )


def episodes(base):
    with base.with_suffix(".episodes.csv").open() as f:
        meta = list(csv.DictReader(f))
    images = np.memmap(base.with_suffix(".rgb"), dtype="uint8", mode="r")
    images = images.reshape((-1, 216, 384, 3))
    with base.with_suffix(".csv").open() as f:
        data = list(csv.DictReader(f))
    if len(data) != len(images) or len(images) != sum(int(v["ticks"]) for v in meta):
        raise ValueError("Frame count mismatch")
    for index, rows in groupby(enumerate(data), lambda rec: int(rec[1]["index"])):
        yield meta[index], [(images[i], r) for i, r in rows]


def hud(meta, rows, t, label):
    pixels, row = rows[t]
    img = Image.new("RGB", (1280, 720), BG)
    d = ImageDraw.Draw(img)
    color, target = ((MINT, "Бирюзовые"), (AMBER, "Янтарные"))[int(meta["goal"])]

    def put(x, y, string, size=20, tone=FG, bold=False, align="lm"):
        d.text((x, y), str(string), font=font(size, bold), fill=tone, anchor=align)

    def block(box, bg=PANEL, radius=12):
        d.rounded_rectangle(box, radius, fill=bg)

    put(27, 42, "SHIRO", 30, color, True)
    put(168, 42, "Слалом   /   " + label, 25, FG, True)
    put(985, 43, "Трасса  " + meta["seed"], 18, SUB, False, "rm")
    put(1132, 43, f"{(t + 1) / 20:05.2f} с", 26, FG, True, "mm")
    img.paste(
        Image.fromarray(pixels).resize((960, 540), Image.Resampling.NEAREST), (26, 82)
    )
    block((1006, 82, 1254, 622))
    put(1130, 109, "ЦЕЛЬ", 15, SUB, True, "mm")
    put(1130, 145, target, 26, color, True, "mm")
    mask = int(row["mask"])
    for bit, letter, x, y, width in [
        (0, "W", 1130, 212, 62),
        (2, "A", 1060, 275, 62),
        (1, "S", 1130, 275, 62),
        (3, "D", 1200, 275, 62),
        (4, "Пробел", 1095, 338, 132),
        (5, "Бег", 1200, 338, 62),
    ]:
        on = bool(mask & (1 << bit))
        block(
            (x - width // 2, y - 27, x + width // 2, y + 27),
            color if on else "#2a354c",
            9,
        )
        put(x, y - 1, letter, 21, BG if on else SUB, True, "mm")
    put(1130, 398, "МЫШЬ", 15, SUB, True, "mm")
    x, y = 1130, 491
    d.line((x - 95, y, x + 95, y), "#50627b", 1)
    d.line((x, y - 63, x, y + 63), "#50627b", 1)

    def mouse(r):
        return x + int(np.clip(float(r["yaw"]) * 9, -92, 92)), y + int(
            np.clip(float(r["pitch"]) * 9, -60, 60)
        )

    points = [mouse(r) for _, r in rows[max(0, t - 6) : t + 1]]
    if len(points) > 1:
        d.line(points, fill="#758bad", width=3)
    a, b = points[-1]
    d.line((x, y, a, b), color, 4)
    d.ellipse((a - 6, b - 6, a + 6, b + 6), color)
    put(
        1130,
        584,
        f"X {float(row['yaw']):+.1f}°    Y {float(row['pitch']):+.1f}°",
        19,
        FG,
        True,
        "mm",
    )
    done = int(rows[t + 1][1]["done"] if t + 1 < len(rows) else meta["gates"])
    put(27, 666, f"Ворота   {done} / 6", 22, FG, True)
    for i in range(6):
        block(
            (205 + i * 41, 661, 237 + i * 41, 674), color if done > i else "#384765", 4
        )
    jump = sum(
        int(r["mask"]) & 16 and (j == 0 or not int(rows[j - 1][1]["mask"]) & 16)
        for j, (_, r) in enumerate(rows[: t + 1])
    )
    put(504, 666, f"Прыжки   {jump}", 22, FG, True)
    put(740, 666, f"Сносы   {row['knocks']}", 22, FG, True)
    put(1130, 666, "20 тактов/с  •  1×", 19, SUB, True, "mm")
    return img


def render(args):
    dest = args.output
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-s",
        "1280x720",
        "-r",
        "20",
        "-pix_fmt",
        "rgb24",
        "-i",
        "-",
        "-threads",
        "1",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "18",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        for i, (meta, rows) in enumerate(episodes(args.record)):
            saved = False
            for t, (_, row) in enumerate(rows):
                img = hud(meta, rows, t, args.label)
                if (
                    not saved
                    and int(row["mask"]) & 17 == 17
                    and abs(float(row["yaw"])) >= 0.75
                ):
                    img.save(dest.with_name(f"{dest.stem}-{i}.png"))
                    saved = True
                process.stdin.write(img.tobytes())
            if not saved:
                img.save(dest.with_name(f"{dest.stem}-{i}.png"))
        process.stdin.close()
        if process.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("record", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--label", default="После дообучения")
    render(parser.parse_args())
