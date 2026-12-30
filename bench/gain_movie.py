"""Pair two real RGB/controller replays. No interpolation or simulator API."""

from __future__ import annotations

import argparse
import subprocess
import tempfile
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from bench.gain_report import ROOT, keys, stream, validate

W, H = 1344, 838
BG, FG = "#0B1320", "#F6F9FF"
MUTED, GRID, PANEL = "#A7B7CF", "#364761", "#142238"
MINT, GOLD, RED = "#69ECC6", "#FFCC7D", "#FF8B91"
DEAD = {"Edge": "Сход с трассы", "WrongGate": "Промах", "Timeout": "Время вышло"}
SIZES = (384, 216)
VERIFY = (
    "tick",
    "fresh",
    "mask",
    "yaw",
    "pitch",
    "done",
    "jumps",
    "state",
    "goal",
    "scale",
    "estimate",
    "faults",
    "actual_yaw",
)


@lru_cache(maxsize=30)
def font(size, bold):
    name = "NotoSans-Bold.ttf" if bold else "NotoSans-Regular.ttf"
    return ImageFont.truetype(str(ROOT / "assets/fonts" / name), size)


def run(test, binary, key, work):
    wanted = {(*key, 0), (*key, 1)}
    recorded = {}
    for k, g in groupby(stream(test), keys):
        if k in wanted:
            recorded[k] = list(g)
        if len(recorded) == 2:
            break
    if set(recorded) != wanted:
        raise ValueError("Both replays must be present in the verified CSV")
    answer = []
    for adapted in (0, 1):
        first, init, delay, mult = key
        log = work / f"{adapted}.csv"
        frames = work / f"{adapted}.rgb"
        with frames.open("xb") as out:
            subprocess.run(
                [
                    str(binary.resolve()),
                    str(first),
                    "1",
                    str(log),
                    str(init),
                    str(delay),
                    str(mult),
                    str(adapted),
                ],
                stdout=out,
                check=True,
                timeout=90,
            )
        rows = list(stream(log))
        validate(rows)
        for a, b in zip(rows, recorded[(*key, adapted)], strict=True):
            if any(a[k] != b[k] for k in VERIFY):
                raise ValueError("A replay diverged from the original telemetry")
        if frames.stat().st_size != len(rows) * 384 * 216 * 3:
            raise ValueError("Wrong RGB frame count")
        # The mapping's lifetime ends before removing the private directory.
        answer.append(
            (
                np.memmap(frames, dtype="u1", mode="r", shape=(len(rows), 216, 384, 3)),
                rows,
            )
        )
    return answer


def draw(pair, tick):
    scene = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(scene)

    def label(x, y, s, n=18, color=FG, bold=False, anchor="lm"):
        d.text((x, y), s, font=font(n, bold), fill=color, anchor=anchor)

    source = pair[0][1][0]
    speed = source["relative"]
    shift = source["shift"]
    active = tick >= shift
    label(31, 38, "ШИ́РО", 27, MINT, True)
    label(154, 38, "Слалом   /   Смена чувствительности мыши", 27, FG, True)
    label(
        W - 32,
        38,
        f"Трасса {source['seed']}    ·    Ввод +{source['delay'] * 50} мс    ·    1×",
        17,
        MUTED,
        False,
        "rm",
    )
    d.line((32, 76, W - 32, 76), GRID, width=1)
    label(32, 104, "По обеим осям, к исходной настройке", 17, MUTED)
    label(
        W // 2,
        104,
        (
            "Чувствительность изменилась"
            if active
            else "Смена на следующем такте"
            if tick + 1 == shift
            else "Смена чувствительности через "
            + f"{(shift - tick - 1) * 0.05:.2f} с".replace(".", ",")
        ),
        20,
        GOLD if active else FG,
        True,
        "mm",
    )
    label(
        W - 31,
        104,
        f"×{(speed if active else 1.0):.1f}    ·    {(tick + 1) * 0.05:05.2f} с".replace(
            ".", ","
        ),
        22,
        GOLD if active else FG,
        True,
        "rm",
    )
    end = max(len(rows) for _, rows in pair)
    for side, (frames, rows) in enumerate(pair):
        x = 32 + side * 652
        i = min(tick, len(rows) - 1)
        row = rows[i]
        stop = row["state"] != "Running"
        hazard = row["state"] in DEAD
        color = (RED if hazard else MINT) if stop else (MINT if side else FG)
        d.rounded_rectangle((x, 137, x + 628, 734), 17, fill=PANEL)
        name = "С поправкой по RGB" if side else "Исходная сеть"
        label(x + 16, 165, name, 22, color, True)
        label(x + 610, 165, f"Ворота   {row['done']}/6", 19, FG, True, "rm")
        frame = Image.fromarray(frames[i]).resize((600, 338), Image.Resampling.NEAREST)
        scene.paste(frame, (x + 14, 195))
        if stop:
            d.rounded_rectangle(
                (x + 97, 333, x + 529, 397), 12, fill=BG, outline=color, width=2
            )
            badge = DEAD.get(
                row["state"], "Финиш" if not row["faults"] else "Финиш с касанием"
            )
            label(
                x + 313,
                364,
                f"{badge}   ·   {(i + 1) * 0.05:.2f} с".replace(".", ","),
                24,
                color,
                True,
                "mm",
            )
        target = MINT if not row["goal"] else GOLD
        if not stop:
            d.rounded_rectangle((x + 24, 205, x + 159, 237), 8, fill=BG)
            d.ellipse((x + 35, 214, x + 47, 226), fill=target)
            label(
                x + 54, 221, "Бирюза" if not row["goal"] else "Янтарь", 15, target, True
            )
        for offset, bit, s, width in [
            (15, 0, "W", 46),
            (67, 2, "A", 46),
            (119, 3, "D", 46),
            (171, 5, "Бег", 63),
            (240, 4, "Прыжок", 112),
        ]:
            on = not stop and row["mask"] & (1 << bit)
            d.rounded_rectangle(
                (x + offset, 548, x + offset + width, 584),
                7,
                fill=color if on else GRID,
            )
            label(x + offset + width // 2, 565, s, 16, BG if on else MUTED, True, "mm")
        info = (
            "Остановлено"
            if stop
            else f"X {row['yaw']:+.1f}°    Y {row['pitch']:+.1f}°".replace(".", ",")
        )
        label(x + 610, 566, info, 18, color, True, "rm")
        label(x + 15, 614, "Поворот за такт", 15, MUTED, True)
        label(
            x + 610,
            614,
            (
                f"На трассе   ×{row['scale']:.2f}"
                if not side
                else f"Оценка по RGB   ×{row['estimate']:.2f}"
            ).replace(".", ","),
            15,
            MUTED,
            False,
            "rm",
        )
        level = 670

        def phase(j, x=x):
            return x + 16 + int(594 * j / end)

        d.line((x + 16, level, x + 610, level), GRID, width=1)
        if active:
            d.line((phase(shift), 636, phase(shift), 705), GOLD, width=2)
        points = [
            (phase(j), level - round(np.clip(r["actual_yaw"] * 1.4, -35, 35)))
            for j, r in enumerate(rows[: i + 1])
        ]
        if len(points) > 1:
            d.line(points, color, width=2)
        px, py = points[-1]
        d.ellipse((px - 3, py - 3, px + 3, py + 3), fill=color)
        label(
            x + 17,
            716,
            f"Прыжков   {row['jumps']}     ·     Касаний   {row['faults']}",
            15,
            MUTED,
        )
        status = (
            "Последний кадр" if stop else "Новый кадр" if row["fresh"] else "По памяти"
        )
        label(x + 611, 716, status, 15, MUTED, False, "rm")
    d.rounded_rectangle((32, 761, W - 32, 768), 4, fill=GRID)
    dx = 32 + round((W - 64) * (tick + 1) / end)
    d.rounded_rectangle((32, 761, dx, 768), 4, fill=MINT)
    marker = 32 + int((W - 64) * shift / end)
    d.line((marker, 752, marker, 778), GOLD, width=3)
    label(
        32,
        799,
        "20 решений/с в симуляторе   ·   Показаны только полученные кадры",
        17,
        MUTED,
    )
    label(W - 32, 799, "После ворот цвет цели меняется", 17, MUTED, False, "rm")
    return scene


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("binary", type=Path)
    ap.add_argument("csv", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("seed", type=int)
    ap.add_argument("init", type=int, choices=(0, 1))
    ap.add_argument("relative", type=float, choices=(0.5, 2.0))
    ap.add_argument("--delay", type=int, choices=(0, 2), default=2)
    ap.add_argument("--still", type=int)
    args = ap.parse_args()
    if args.output.exists():
        ap.error("Use a new output file")
    with tempfile.TemporaryDirectory() as tmp:
        pair = run(
            args.csv,
            args.binary,
            (args.seed, args.init, args.delay, args.relative),
            Path(tmp),
        )
        size = max(len(rows) for _, rows in pair)
        try:
            if args.still is not None:
                if not 0 <= args.still < size:
                    ap.error("Frame index")
                draw(pair, args.still).save(args.output)
                return
            cmd = [
                "ffmpeg",
                "-n",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{W}x{H}",
                "-r",
                "20",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-threads",
                "1",
                "-preset",
                "veryfast",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                "-an",
                str(args.output),
            ]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
                assert encoder.stdin
                with encoder.stdin:
                    for i in range(size):
                        encoder.stdin.write(draw(pair, i).tobytes())
                if encoder.wait(timeout=60):
                    raise RuntimeError("Movie encoding failed")
        finally:
            pair.clear()


if __name__ == "__main__":
    main()
