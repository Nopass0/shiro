"""Side-by-side playback of two recorded slalom policies at 20 Hz."""

import argparse
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

from .slalom_movie import AMBER, BG, FG, MINT, PANEL, SUB, episodes, font


def compose(pair, tick):
    img = Image.new("RGB", (1400, 720), BG)
    draw = ImageDraw.Draw(img)

    def text(x, y, line, size, color=FG, bold=False, anchor="lm"):
        draw.text((x, y), line, fill=color, font=font(size, bold), anchor=anchor)

    text(30, 39, "SHIRO", 27, MINT, True)
    text(165, 39, "Слалом     /     задержка управления 100 мс", 26, FG, True)
    text(
        1370,
        39,
        f"Трасса {pair[0][0]['seed']}      {min(max(len(x[1]) for x in pair), tick + 1) / 20:.2f} с",
        20,
        SUB,
        False,
        "rm",
    )
    for i, (episode, trace) in enumerate(pair):
        dx = 30 + 680 * i
        j = min(len(trace) - 1, tick)
        a, r = trace[j]
        ended = tick >= len(trace)
        tint = ("#98baff", MINT)[i]
        draw.rounded_rectangle((dx, 80, dx + 660, 639), radius=18, fill=PANEL)
        text(
            dx + 16, 113, ("Базовая сеть", "Сеть с памятью очереди")[i], 24, tint, True
        )
        done = int(episode["gates"] if ended else r["done"])
        text(dx + 641, 113, f"Ворота   {done} / 6", 19, FG, True, "rm")
        img.paste(
            Image.fromarray(a).resize((640, 360), Image.Resampling.NEAREST),
            (dx + 10, 145),
        )
        if ended:
            win = episode["status"] == "Complete"
            draw.rounded_rectangle((dx + 124, 286, dx + 536, 364), 10, fill=BG)
            text(
                dx + 330,
                325,
                ("Финиш" if win else "Сход с трассы") + f"    {len(trace) / 20:.2f} с",
                26,
                MINT if win else "#ffa38f",
                True,
                "mm",
            )
        active = 0 if ended else int(r["mask"])
        for bit, (label, x, w) in enumerate(
            [
                ("W", 15, 52),
                ("S", 74, 52),
                ("A", 133, 52),
                ("D", 192, 52),
                ("Пробел", 251, 116),
                ("Бег", 374, 71),
            ]
        ):
            lit = active & (1 << bit)
            draw.rounded_rectangle(
                (dx + x, 531, dx + x + w, 577), 8, fill=tint if lit else "#293651"
            )
            text(dx + x + w / 2, 553, label, 18, BG if lit else SUB, True, "mm")
        if not ended:
            text(
                dx + 640,
                554,
                f"X {float(r['yaw']):+.1f}°   Y {float(r['pitch']):+.1f}°",
                17,
                FG,
                True,
                "rm",
            )
        else:
            text(dx + 640, 554, "Ввод остановлен", 17, SUB, False, "rm")
        text(dx + 15, 606, "Поворот", 17, SUB, True)
        draw.line((dx + 110, 606, dx + 635, 606), fill="#445574", width=1)
        recent = [
            (dx + 635 - (j - n) * 5, 606 - int(float(trace[n][1]["yaw"]) * 1.5))
            for n in range(max(0, j - 105), j + 1)
        ]
        if len(recent) > 1:
            draw.line(recent, fill=tint, width=3)
    text(
        30,
        677,
        ("Бирюзовые ворота", "Янтарные ворота")[int(pair[0][0]["goal"])],
        20,
        MINT if pair[0][0]["goal"] == "0" else AMBER,
        True,
    )
    text(700, 677, "Исполненные команды     •     20 тактов/с", 19, FG, False, "mm")
    text(1370, 677, "Запись симулятора   /   1×", 18, SUB, False, "rm")
    return img


def main():
    p = argparse.ArgumentParser()
    for a in ["before", "after", "dest"]:
        p.add_argument(a, type=Path)
    p.add_argument("--episode", type=int, default=1)
    args = p.parse_args()
    pair = [list(episodes(base))[args.episode] for base in [args.before, args.after]]
    for k in ["seed", "goal", "hard", "scale"]:
        if pair[0][0][k] != pair[1][0][k]:
            raise ValueError("Different courses")
    if not (pair[0][1][0][0] == pair[1][1][0][0]).all():
        raise ValueError("Different initial views")
    for _, rows in pair:
        if any(float(row[k]) for _, row in rows[:2] for k in ("mask", "yaw", "pitch")):
            raise ValueError("Expect a two-tick delay")
    n = max(len(x[1]) for x in pair)
    snaps = {len(pair[0][1]) + 6: "split", n + 2: "end"}
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-s",
        "1400x720",
        "-r",
        "20",
        "-pix_fmt",
        "rgb24",
        "-i",
        "-",
        "-an",
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
        "-crf",
        "19",
        "-threads",
        "1",
        "-preset",
        "fast",
        "-movflags",
        "+faststart",
        str(args.dest),
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        for i in range(n + 28):
            out = compose(pair, i)
            if i in snaps:
                out.save(args.dest.with_name(args.dest.stem + "-" + snaps[i] + ".png"))
            proc.stdin.write(out.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg")


if __name__ == "__main__":
    main()
