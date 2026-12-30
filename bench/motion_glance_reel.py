"""Replay selected synthetic RGB clips, checking every decision against the sealed Java loop."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bench import motion_glance as run

RGB = (72, 128, 3)
EACH = run.RECORD.itemsize
TICKS = run.stream.WINDOW
OPTIONS = (1, 2, 12)
REPLAY = """
    public static void main(String[] args)throws Exception {
        var out=new DataOutputStream(new BufferedOutputStream(System.out));
        for(String arg:args) {
            String[] bits=arg.split("-");
            int seed=Integer.parseInt(bits[0]),mode=Integer.parseInt(bits[1]);
            for(boolean check:new boolean[]{false,true}) {
                var a=new ByteArrayOutputStream();
                GlanceLoop.tick(new Studio(seed,true),new Studio(seed+1_000_000,true),
                    new Glance(Anchor.load(),check),mode,0,new DataOutputStream(a));
                out.write(a.toByteArray());
                tick(new Studio(seed,true),new Studio(seed+1_000_000,true),
                    new Glance(Anchor.load(),check),mode,0,out);
            }
        }
        out.flush();
    }
}
"""


def build(tmp: Path, jar: Path) -> str:
    # Continue rendering after the controller stops for the audience only.
    # Step(), camera updates, observations and scores are unchanged.
    source = (run.SRC / "GlanceLoop.java").read_text(encoding="utf8")
    source = source.split("    public static void main(")[0]
    for before, after in (
        ("class GlanceLoop", "class Shot"),
        ("if(eligible&&enabled) {", "if(eligible) {"),
        ("            time+=STEP;", "            out.write(photo);time+=STEP;"),
    ):
        if source.count(before) != 1:
            raise ValueError("Unexpected loop")
        source = source.replace(before, after)
    java = tmp / "Shot.java"
    java.write_text(source + REPLAY, encoding="utf8")
    result = run.compile_at(tmp, jar)
    run.minecraft.compile_sources([java], tmp, [jar, tmp])
    return result


def paired(context, choices):
    raw = subprocess.check_output(
        run.studio.java(context, "Shot") + [f"{seed}-{mode}" for seed, mode in choices]
    )
    size = int(np.prod(RGB))
    a = np.frombuffer(raw, np.uint8).reshape(len(choices), 2, TICKS * (size + 2 * EACH))
    orig = a[:, :, : TICKS * EACH].reshape(len(choices), 2, TICKS, EACH)
    src = a[:, :, TICKS * EACH :].reshape(len(choices), 2, TICKS, size + EACH)
    # Exclude only wall clock nanoseconds. Every other byte must match.
    if not np.array_equal(orig[:, :, :, :-4], src[:, :, :, : EACH - 4]):
        raise ValueError("Recorder changed the decisions")
    states = orig.copy().view(run.RECORD)[..., 0]
    pictures = src[:, :, :, EACH:].reshape(len(choices), 2, TICKS, *RGB)
    return states, pictures


BG = "#10182c"
CARD = "#1a2742"
TEXT = "#f1f4ff"
SOFT = "#a3b8d7"
GREEN = "#6de7c7"
GOLD = "#ffbc72"
PINK = "#ff879c"
TITLES = {
    1: (
        "Помеха перекрыла деталь",
        "В центре кадра на 50 мс появляется другой фрагмент фасада.",
    ),
    2: (
        "Деталь ушла за край экрана",
        "Обзор разворачивается на 85°. Через 50 мс прежняя деталь снова в кадре.",
    ),
    12: (
        "Точная копия на другом фасаде",
        "Поменялась вся сцена. В неё вставлена копия 27 × 27 пикселей с другой яркостью.",
    ),
}
WIDTH, HEIGHT = 1280, 720


def guide(draw, x, y, w, color):
    for a in (-1, 1):
        for b in (-1, 1):
            p = x + a * w
            q = y + b * w
            d = w // 3
            z = [(p - a * d, q), (p, q), (p, q - b * d)]
            draw.line(z, fill=BG, width=6)
            draw.line(z, fill=color, width=3)


def view(idx, seed, mode, step, pair, photos, fonts):
    frame = Image.new("RGB", (WIDTH, HEIGHT), BG)
    draw = ImageDraw.Draw(frame)

    def write(x, y, s, sz=20, color=TEXT, b=False, right=False):
        draw.text(
            (x, y), s, fill=color, font=fonts[(sz, b)], anchor="ra" if right else "la"
        )

    title, note = TITLES[mode]
    write(32, 19, "ШИ́РО   /   ИССЛЕДОВАНИЕ ДВИЖЕНИЯ", 17, GREEN, True)
    write(
        1248,
        19,
        "СВОЙ 3D-СТЕНД    •    20 Гц    •    ¼ СКОРОСТИ С ПАУЗАМИ",
        17,
        SOFT,
        True,
        True,
    )
    write(32, 50, f"{idx:02}   {title}", 34, TEXT, True)
    write(32, 99, note, 21, SOFT)
    for side, heading in enumerate(("Стоп при первой потере", "Проверка окружения")):
        left = 32 + 620 * side
        color = GREEN if side else SOFT
        draw.rounded_rectangle((left, 148, left + 596, 598), radius=14, fill=CARD)
        write(left + 16, 160, heading, 23, color, True)
        x0 = left + 10
        y0 = 202
        pic = Image.fromarray(photos[side, step]).resize(
            (576, 324), Image.Resampling.NEAREST
        )
        frame.paste(pic, (x0, y0))
        x = x0 + 290
        y = y0 + 164
        q = pair[side, step]
        issue = bool(q["flags"] & 32)
        valid = bool(q["flags"] & 2)
        moves = bool(q["flags"] & 1)
        if issue:
            draw.rectangle((x0, y0, x0 + 575, y0 + 323), outline=GOLD, width=4)
        for w, c in ((5, BG), (2, TEXT)):
            draw.line([(x - 9, y), (x + 9, y)], fill=c, width=w)
            draw.line([(x, y - 9), (x, y + 9)], fill=c, width=w)
        if valid:
            cx = round(x + 4.5 * q["x"])
            cy = round(y + 4.5 * q["y"])
            guide(draw, cx, cy, 39, PINK if issue else GREEN)
        if issue and moves:
            label, shade = "Ложный поворот", PINK
        elif q["state"] == 4:
            label, shade = "Деталь снова найдена", GREEN
        elif q["state"] == 2:
            label, shade = "Пропуск без поворота", GOLD
        elif valid:
            label, shade = ("Поворот" if moves else "В центре"), GREEN
        else:
            label, shade = "Остановлено", SOFT
        write(left + 16, 546, label, 20, shade, True)
        if not issue:
            v = str(f"{q['after']:.2f}").replace(".", ",")
            write(left + 580, 546, f"Ошибка {v} пкс", 20, TEXT, False, True)
        else:
            write(left + 580, 546, "Цели нет", 20, GOLD, False, True)
    for i in range(TICKS):
        x = 32 + 44 * i
        c = GREEN if i <= step else CARD
        if i == 6 or (i > 6 and mode == 12):
            c = GOLD if i <= step else "#544334"
        draw.rounded_rectangle((x, 632, x + 37, 640), 4, fill=c)
    write(1248, 619, f"{step * 50} мс    /    Карта {seed}", 20, TEXT, True, True)
    write(
        32,
        667,
        "Крест — центр. Рамка — найденная деталь. Ошибка измерена после поворота в кадре 128 × 72.",
        20,
        SOFT,
    )
    return frame


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--jar", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--fonts", type=Path, default=Path("/usr/share/fonts/truetype/dejavu")
    )
    args = p.parse_args()
    dest = args.output
    dest.mkdir(exist_ok=True, parents=True)
    fonts = {
        (s, b): ImageFont.truetype(
            str(args.fonts / ("DejaVuSans-Bold.ttf" if b else "DejaVuSans.ttf")), s
        )
        for s in (17, 20, 21, 23, 34)
        for b in (False, True)
    }
    # Deterministic examples include one rejection after the target returns.
    choices = [
        (run.FIRST, 2),
        (run.FIRST + 2, 1),
        (run.FIRST + 1, 2),
        (run.FIRST + 3, 12),
    ]
    with TemporaryDirectory() as tmp:
        result = paired(build(Path(tmp), args.jar), choices)
    states, pictures = result
    if (
        list(states[:, 1, 7]["state"]) != [4, 4, 3, 3]
        or not states[-1, 0, 6]["flags"] & 1
    ):
        raise RuntimeError("Replay no longer reproduces the comparison")
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-filter_threads",
        "1",
        "-threads",
        "1",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        "5",
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "17",
        "-preset",
        "fast",
        "-movflags",
        "+faststart",
        "-y",
        str(dest / "522-glance.mp4"),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for i, (seed, mode) in enumerate(choices):
            for t in range(TICKS):
                pic = view(i + 1, seed, mode, t, states[i], pictures[i], fonts)
                if i == 0 and t == 7:
                    pic.save(dest / "523-return.png")
                if i == 3 and t == 7:
                    pic.save(dest / "524-copy.png")
                if i == 2 and t == 11:
                    pic.save(dest / "525-miss.png")
                for _ in range(4 if t in [0, 6, 7, 16] else 1):
                    process.stdin.write(pic.tobytes())
        process.stdin.close()
        if process.wait():
            raise RuntimeError("Encoding error")


if __name__ == "__main__":
    main()
