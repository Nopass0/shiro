"""Render verified RGB and control traces, with no source gameplay footage."""

from __future__ import annotations

import argparse
import csv
import subprocess
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bench.prism.score import check_tick, key

W, H = 1472, 894
DARK = "#101826"
PANEL = "#1B2637"
LINE = "#34465C"
TEXT = "#F4F9FF"
MUTED = "#B0C4DA"
TEAL = "#39E1C1"
AMBER = "#FFBA67"
RED = "#FF7E7D"
GREEN = "#B8EB70"
FONTS = Path("/usr/share/fonts/truetype/dejavu")


@lru_cache(64)
def font(size, style):
    family = {
        "normal": "DejaVuSans",
        "heavy": "DejaVuSans-Bold",
        "mono": "DejaVuSansMono",
    }
    return ImageFont.truetype(str(FONTS / (family[style] + ".ttf")), size)


def txt(d, x, y, s, size, fill=TEXT, style="normal", anchor="lm", limit=None):
    f = font(size, style)
    if limit is not None:
        width = d.textlength(s, font=f)
        if width > limit:
            raise ValueError(f"{s} uses {width} > {limit}")
    d.text((x, y), s, fill, font=f, anchor=anchor)


def rr(d, x, y, w, h, c, r=12):
    d.rounded_rectangle((x, y, x + w - 1, y + h - 1), radius=r, fill=c)


def rows(path):
    with path.open(encoding="ascii") as f:
        yield from csv.DictReader(f)


@dataclass
class Track:
    case: tuple
    result: dict
    log: list
    level: dict
    frames: list

    @classmethod
    def load(cls, path, proof):
        (result,) = rows(path / "runs.csv")
        case = key(result)
        log = list(rows(path / "trace.csv"))
        (wire,) = rows(path / "audit.csv")
        (level,) = rows(path / "level.csv")
        n = check_tick(case, result, wire, log)
        for name, src in (("audit", [wire]), ("runs", [result]), ("trace", log)):
            other = [r for r in rows(proof / f"{name}.csv") if key(r) == case]
            if src != other:
                raise ValueError(f"{name} differs from sealed run {case}")
        rgb = np.fromfile(path / "view.rgb", dtype=np.uint8).reshape(n, 72, 128, 3)
        for i, row in enumerate(log):
            if not int(row["scheduled"]) and (
                not i or not np.array_equal(rgb[i - 1], rgb[i])
            ):
                raise ValueError("Frame changed in a gap")
        frames = [
            Image.fromarray(v).resize((672, 378), Image.Resampling.NEAREST) for v in rgb
        ]
        return cls(case, result, log, {k: float(v) for k, v in level.items()}, frames)


def strip(d, x, y, track, i, accent):
    left = x + 3
    width = 665
    for q in [0, 1, 2, 3]:
        z = 0 if q == 0 else track.level[f"z{q}"]
        a = left + round(width * z / track.level["finish"])
        if q:
            d.rectangle((a, y - 5, a + 5, y + 14), fill=LINE)
            txt(d, a + 3, y + 27, str(q), 14, MUTED, style="mono", anchor="mm")
    rr(d, left, y, 666, 9, LINE, 4)
    pos = left + int(
        np.clip(float(track.log[i]["z"]) / track.level["finish"], 0, 1) * width
    )
    if pos > left:
        rr(d, left, y, pos - left, 9, accent, 4)
    for q in [1, 2, 3]:
        a = left + round(width * track.level[f"z{q}"] / track.level["finish"])
        rr(
            d,
            a - 2,
            y - 4,
            7,
            17,
            (GREEN if q <= int(track.log[i]["gates"]) else MUTED),
            3,
        )
    d.ellipse((pos - 7, y - 3, pos + 7, y + 11), fill=TEXT)


def panel(im, d, x, track, t, accent, title):
    n = len(track.log)
    i = min(t, n - 1)
    time = track.log[i]
    active = int(time["active"]) and t < n
    key = int(time["keys"]) if active else 0
    yaw = float(time["dy"]) if active else 0
    rr(d, x, 132, 704, 624, PANEL, 17)
    txt(d, x + 16, 163, title, 24, accent, "heavy", limit=466)
    frozen = t >= n
    done = int(track.result["finish"]) and t >= n - 1
    if done:
        msg = "ФИНИШ"
        color = GREEN
    elif not active:
        msg = "ОСТАНОВКА"
        color = RED
    elif int(time["collision"]):
        msg = "ПРЕПЯТСТВИЕ"
        color = AMBER
    elif not int(time["ground"]):
        msg = "В ВОЗДУХЕ"
        color = TEAL
    else:
        msg = "НА ЗЕМЛЕ"
        color = MUTED
    txt(d, x + 686, 163, msg, 18, color, "heavy", "rm")
    im.paste(track.frames[i], (x + 16, 191))
    status = (
        "завершено"
        if frozen
        else "новый кадр"
        if int(time["scheduled"])
        else "повтор кадра"
    )
    rr(d, x + 26, 201, 160, 30, DARK, 7)
    txt(
        d,
        x + 106,
        216,
        status,
        16,
        MUTED if frozen or not int(time["scheduled"]) else TEXT,
        "heavy",
        "mm",
    )
    kx = x + 16
    for name, bit, width in [
        ("W", 1, 44),
        ("A", 4, 44),
        ("S", 2, 44),
        ("D", 8, 44),
        ("Прыжок", 16, 105),
        ("Бег", 32, 62),
        ("Shift", 64, 72),
    ]:
        rr(d, kx, 584, width, 46, accent if key & bit else LINE, 8)
        txt(
            d,
            kx + width // 2,
            606,
            name,
            18,
            DARK if key & bit else MUTED,
            "heavy",
            "mm",
        )
        kx += width + 5
    turn = f"{yaw:+05.1f}°" if abs(yaw) > 0.04 else "0.0°"
    txt(d, x + 687, 602, turn, 29, accent if abs(yaw) >= 0.75 else MUTED, "mono", "rm")
    txt(d, x + 687, 630, "поворот", 15, MUTED, anchor="rm")
    txt(d, x + 17, 663, f"Ворота   {time['gates']} / 3", 19, TEXT, "heavy", limit=200)
    txt(d, x + 230, 663, f"Прыжки   {time['leaps']}", 19, TEXT, limit=203)
    txt(d, x + 687, 663, f"Высота   {float(time['y']):.2f} бл.", 19, TEXT, anchor="rm")
    strip(d, x + 16, 695, track, i, accent)


def scene(a, b, t, title, note):
    im = Image.new("RGB", (W, H), DARK)
    d = ImageDraw.Draw(im)
    txt(d, 29, 34, "SHIRO     /     ДВИЖЕНИЕ ПО RGB", 20, TEAL, "heavy")
    txt(
        d,
        1442,
        34,
        f"КАРТА  {a.case[0]}    /    {'С ХОДУ' if a.case[1] else 'С МЕСТА'}",
        19,
        MUTED,
        "mono",
        "rm",
    )
    txt(d, 27, 88, title, 36, TEXT, "heavy", limit=1180)
    txt(d, 1442, 88, f"{(t + 1) / 20:.2f} с", 35, TEXT, "mono", "rm")
    panel(im, d, 22, a, t, AMBER, "01    Коррекция темпа")
    panel(im, d, 746, b, t, TEAL, "02    Темп и обученное руление")
    txt(d, 28, 793, note, 23, TEXT, "heavy", limit=1410)
    txt(
        d,
        28,
        847,
        "Учебная 3D-сцена Ши́ро   ·   Физика Prismarine   ·   20 шагов/с   ·   Модельное время   ·   Кадр перед действием",
        19,
        MUTED,
        limit=1412,
    )
    return im


def caption(a, b, t, stop):
    if stop:
        if t < 56:
            return (
                "Контроль остановки   /   20 кадров в секунду",
                "Через 2,8 с перестаём обновлять картинку. Счётчик физики продолжает идти.",
            )
        if t < 59:
            return (
                "Картинка замерла",
                "На повторном кадре контроллер отпускает клавиши. Движение по инерции ещё возможно.",
            )
        return (
            "Защита отключила управление",
            "Картинка вернулась. Для нового запуска понадобится явное разрешение."
            if t >= 66
            else "Клавиши отпущены. Команды мыши заблокированы.",
        )
    title = "Одна трасса   /   5 свежих кадров в секунду"
    if t >= max(len(a.log), len(b.log)) - 1:

        def result(c):
            finish = int(c.result["finish"])
            return (
                f"финиш за {finish / 20:.2f} с"
                if finish
                else f"пройдено ворот  {c.result['gates']} из 3"
            )

        return title, "Слева — " + result(a) + ".  Справа — " + result(b) + "."
    if int(b.log[min(t, len(b.log) - 1)]["mixed_leaps"]) > 0:
        return (
            title,
            "Подсвечены фактические команды этого шага. На повторе кадра новые команды не выдаются.",
        )
    return (
        title,
        "Нужно войти в три узких проёма с порогом. На каждую попытку отведено восемь секунд.",
    )


def load_pair(left, right, proof):
    a, b = Track.load(left, proof), Track.load(right, proof)
    if (
        a.case[:3] != b.case[:3]
        or a.case[3] != "pace"
        or b.case[3] != "learn"
        or a.level != b.level
    ):
        raise ValueError("Pairs must share start, stream and layout")
    return a, b


def write(proof, dest, pairs):
    dest.mkdir(parents=True, exist_ok=True)
    name = dest / "670-prism-motion.mp4"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        "20",
        "-i",
        "-",
        "-an",
        "-threads",
        "1",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "16",
        "-movflags",
        "+faststart",
        str(name),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        count = 0
        for j, (left, right) in enumerate(pairs):
            a, b = load_pair(left, right, proof)
            stop = b.case[2] == "frozen"
            frame_indices = [
                t
                for t, r in enumerate(b.log)
                if int(r["mixed_leaps"])
                > (int(b.log[t - 1]["mixed_leaps"]) if t else 0)
            ]
            event = (
                69
                if stop
                else min(
                    frame_indices,
                    key=lambda t: abs(int(b.log[t]["gates"]) - 1),
                    default=0,
                )
            )
            for t in range(max(len(a.log), len(b.log))):
                title, note = caption(a, b, t, stop)
                im = scene(a, b, t, title, note)
                if t == event or t == max(len(a.log), len(b.log)) - 1:
                    im.save(
                        dest
                        / f"{671 + 2 * j + int(t != event)}-prism-{('stop' if stop else 'motion')}.png"
                    )
                rgba = im.tobytes()
                if t == event:
                    print(b.case, "keyframe_at", count / 20, "tick", t + 1, flush=True)
                proc.stdin.write(rgba)
                count += 1
            for k in range(23):
                proc.stdin.write(rgba)
                count += 1
        proc.stdin.close()
    if proc.returncode:
        raise RuntimeError("Video encoding failed")
    print(name, count, "frames", count / 20, "seconds")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("proof", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--pair", action="append", type=Path, nargs=2, required=True)
    a = p.parse_args()
    write(a.proof, a.output, a.pair)
